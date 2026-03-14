# Planning & Architecture Document
# TSSCI: Tree Structure Skeleton Color Image Generation from Video

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        src/main.py (CLI)                        │
│  argparse → subcommand dispatch → orchestrate pipeline stages   │
└───────────────────┬─────────────────────────────────────────────┘
                    │
        ┌───────────┼────────────┬────────────────────┐
        ▼           ▼            ▼                    ▼
┌──────────────┐ ┌──────────┐ ┌───────────────┐ ┌──────────────┐
│pose_estimator│ │ video_   │ │tssci_generator│ │tssci_player  │
│.py           │ │annotator │ │.py            │ │.py           │
│              │ │.py       │ │               │ │              │
│MediaPipe →   │ │Draw skl  │ │body_graph.py  │ │Decode PNG →  │
│(frames,      │ │Write MP4 │ │DFS ordering   │ │skeleton anim │
│ landmarks)   │ │          │ │Normalize→PNG  │ │Write MP4     │
└──────────────┘ └──────────┘ └───────────────┘ └──────────────┘
                                      ▲
                               ┌──────────────┐
                               │body_graph.py │
                               │Tree def +    │
                               │DFS sequence  │
                               └──────────────┘
```

### Data Flow

```
Video File (MP4)
    │
    ▼  pose_estimator.py
List[frame: ndarray(H,W,3)]          # raw BGR frames
List[landmarks: ndarray(33,3)]       # (x,y,vis) per frame, normalized [0,1]
    │
    ├──► video_annotator.py
    │        └─► outputs/annotated_video.mp4
    │
    ▼  tssci_generator.py
ndarray(N, 34, 3)    # append virtual MidHip → 34 joints
    │
    ▼  body_graph.py DFS_SEQUENCE
ndarray(N, DFS_LEN, 3)   # reindex by DFS column order
    │
    ▼  address_zero_val
ndarray(N, DFS_LEN, 3)   # missing keypoints filled from neighbor
    │
    ▼  normalize_tssci
ndarray(N, DFS_LEN, 3)   # X,Y min-max normalized [0,1]
    │
    ▼  × 255 → uint8
PIL Image (N, DFS_LEN, 3) → outputs/tssci_image.png
    │
    ▼  tssci_player.py
ndarray(N, DFS_LEN, 3)   # load + re-normalize to [0,1]
    │
    ▼  inverse DFS map
List[ndarray(33,3)]       # reconstruct per-frame landmarks
    │
    ▼  draw_skeleton_on_canvas
List[frame: ndarray(H,W,3)]  → outputs/replay_video.mp4
```

---

## 2. Module Responsibilities

### `src/body_graph.py` (Core Algorithm)
The most algorithmically important file. Defines:

```python
# Tree as adjacency list (parent → children), virtual root = 33
MEDIAPIPE_TREE = {
    33: [23, 24, 11, 12, 0],   # MidHip → hips, shoulders, nose
    23: [25],                   # Left Hip → Left Knee
    25: [27],                   # Left Knee → Left Ankle
    27: [29],                   # Left Ankle → Left Heel
    29: [31],                   # Left Heel → Left Foot Index
    24: [26],                   # Right Hip → Right Knee
    26: [28],
    28: [30],
    30: [32],
    11: [13],                   # Left Shoulder → Left Elbow
    13: [15],
    15: [17, 19, 21],           # Left Wrist → Pinky, Index, Thumb
    12: [14],
    14: [16],
    16: [18, 20, 22],
    0:  [1, 4, 9],              # Nose → eye chains, mouth
    1:  [2],
    2:  [3],
    3:  [7],
    4:  [5],
    5:  [6],
    6:  [8],
    9:  [10],
    # Leaves: 31,32,17,19,21,18,20,22,7,8,10 → empty children
}
```

**DFS traversal rule:**
- Pre-order traversal: emit current node, then recurse into children
- When a node has N children, the parent appears once for each "return" between children (i.e., N-1 extra times)
- This matches the reference OpenPose behavior where branch nodes are duplicated

### `src/pose_estimator.py`
- Uses `mp.solutions.pose.Pose(static_image_mode=False)` for video mode
- Processes frames sequentially (MediaPipe video mode uses temporal smoothing)
- Returns raw BGR frames AND landmarks; caller decides what to do with each

### `src/video_annotator.py`
- Uses `mp.solutions.drawing_utils.draw_landmarks` with `mp.solutions.pose.POSE_CONNECTIONS`
- Converts normalized (x,y) → pixel using frame width/height
- `cv2.VideoWriter` with `cv2.VideoWriter_fourcc(*'mp4v')` for MP4 output

### `src/tssci_generator.py`
- Pure numpy operations after Numba-jitted inner loops
- Saves PNG with `PIL.Image.fromarray` (lossless)

### `src/tssci_player.py`
- Reconstructs 33-landmark arrays from TSSCI image rows
- Draws on blank white canvas (not original video) to show decoded representation
- Uses same MediaPipe `POSE_CONNECTIONS` for anatomically correct skeleton

### `src/main.py`
- `argparse` with positional subcommand OR `--mode` flag
- Progress printed to stdout
- Error handling: if input file not found, print helpful message

---

## 3. Numba Compilation Strategy

Per CLAUDE.md, inner loops must be compiled. Two functions benefit:

| Function | Location | Benefit |
|---|---|---|
| `address_zero_val` | `tssci_generator.py` | O(N × DFS_LEN) loop over frames |
| Landmark packaging | `pose_estimator.py` | O(N × 33) loop packaging MP results |

```python
from numba import jit

@jit(nopython=True)
def _fill_zeros_numba(arr):
    """arr shape: (N, D, 3). Fill zero columns from left neighbor."""
    N, D, C = arr.shape
    for i in range(N):
        for j in range(1, D):
            if arr[i, j, 0] == 0.0 and arr[i, j, 1] == 0.0:
                arr[i, j] = arr[i, j-1]
    return arr
```

**Note:** Numba JIT compiles on first call (warm-up). For production use, cache with `@jit(cache=True)`.

---

## 4. File Size Budget (≤150 lines each)

| File | Estimated Lines | Key Content |
|------|----------------|-------------|
| `body_graph.py` | ~80 | Tree dict, DFS function, exported constants |
| `pose_estimator.py` | ~90 | open_video, extract_landmarks, Numba helper |
| `video_annotator.py` | ~70 | draw_landmarks_on_frame, write_annotated_video |
| `tssci_generator.py` | ~110 | append_midhip, apply_dfs, fill_zeros (Numba), normalize, generate |
| `tssci_player.py` | ~120 | load, inverse_map, reconstruct, draw_canvas, write_replay |
| `main.py` | ~100 | argparse, subcommand wiring, progress output |

---

## 5. Design Decisions & Trade-offs

| Decision | Choice | Alternative | Reason |
|---|---|---|---|
| Pose library | MediaPipe | OpenPose | Easier install, no GPU required, per assignment |
| Tree root | Virtual MidHip (avg 23+24) | Pelvis from SMPL | Symmetric root avoids left/right bias |
| DFS children order | Left-first (anatomical) | Arbitrary | Keeps left/right sides in adjacent columns |
| Missing keypoint fill | Copy left neighbor | Interpolate | Matches reference; simpler |
| Image format | PNG (lossless) | JPEG | No quality loss for exact reconstruction |
| Normalization scope | Per-video min-max | Per-frame | Preserves relative motion across frames |
| Compilation | Numba `@jit` | Cython | Easier to write, similar performance for numpy-compatible code |
| Canvas for replay | White 512×512 | Original video background | Shows pure decoded skeleton without input dependency |

---

## 6. Task Tracking

Tasks are tracked in `docs/TASKS.md`. During implementation:
- Mark `[ ]` → `[x]` as each task is completed
- Group commits by phase (Phase 0, Phase 1, etc.)
- All output files go to `outputs/` directory

---

## 7. Implementation Order

```
Phase 0 (Setup) → Phase 3 (body_graph, no deps) → Phase 1 (pose_estimator)
→ Phase 2 (video_annotator, depends on Phase 1) → Phase 4 (tssci_generator, depends on Phase 3)
→ Phase 5 (tssci_player, depends on Phase 3+4) → Phase 6 (main.py, depends on all)
→ Phase 7 (README)
```

Phase 3 (body_graph) is implemented first because it has no external dependencies and its `DFS_SEQUENCE` output is needed by both the generator and player.
