# TSSCI — Tree Structure Skeleton Color Image

Implementation of the TSSCI method from **Segal et al., 2023** (Ben Gurion University / Czech Technical University), adapted for **MediaPipe Pose** (33 landmarks).

---

## Demo

<table>
<tr>
<td align="center"><b>Input video — MediaPipe skeleton overlay</b></td>
<td align="center"><b>Decoded replay from TSSCI image alone</b></td>
</tr>
<tr>
<td><img src="docs/images/annotated.gif" alt="MediaPipe skeleton overlay on jumping jacks video"/></td>
<td><img src="docs/images/replay.gif" alt="Skeleton animation decoded from TSSCI image"/></td>
</tr>
</table>

The right animation is decoded **from the TSSCI image only** — the original video is not used.

### The TSSCI image (1356 frames × 67 joints, upscaled ×6)

![TSSCI encoding — each row is one video frame, each column is a skeleton joint in DFS order](docs/images/tssci_image_preview.png)

Each row = one video frame. Each column = one skeleton joint position (in DFS traversal order). Colors encode X (red), Y (green), and visibility (blue).

### Side-by-side still frames

<table>
<tr>
<td align="center"><b>MediaPipe skeleton on input frame</b></td>
<td align="center"><b>Decoded skeleton from TSSCI</b></td>
</tr>
<tr>
<td><img src="docs/images/annotated_frame.png" alt="Annotated input frame"/></td>
<td><img src="docs/images/replay_frame.png" alt="Decoded skeleton replay frame"/></td>
</tr>
</table>

### Detection quality (1356 frames)

![Per-joint mean MediaPipe visibility across all 1356 frames](docs/images/detection_stats.png)

All major joints (shoulders, elbows, wrists, hips, knees, ankles) above 0.5. Green bars = >0.7 visibility.

---

## What is TSSCI?

### The Problem with Temporal Models

Classifying exercise videos traditionally requires temporal models:
- **RNNs / LSTMs** — process frames sequentially, hard to parallelize, long sequences cause vanishing gradients
- **3D CNNs** — extend 2D convolution across time, extremely memory-heavy (a 32-frame clip at 224×224 needs ~600 MB)
- **Optical flow** — expensive to compute, sensitive to camera motion

These approaches treat the video as a *stream of images*. TSSCI takes a different perspective: **treat the video as a single image**.

### The Core Idea

A pose-estimated video is already compact — each frame is just 33 (x, y, visibility) triplets. Concatenate all frames vertically:

```
Video (1356 frames × 33 joints × 3 values)
        │
        ▼  DFS tree traversal reorders joints → 67 columns
Image  (1356 rows × 67 cols × 3 channels)
        │
        rows     = time (one row per video frame)
        cols     = skeleton joints in DFS traversal order
        channels = [X position, Y position, visibility]
```

This "super object" image can be classified by a **standard 2D CNN** — no temporal modelling required. The entire exercise sequence fits in a single image of fixed width (67 px) and variable height (one row per frame).

### Mathematical Shape

| Axis | Size | Meaning |
|------|------|---------|
| rows | N (e.g. 1356) | one row per video frame |
| cols | 67 | skeleton joints in DFS order |
| channels | 3 | R = X position, G = Y position, B = visibility |

The 67 columns come from 34 skeleton nodes (33 MediaPipe joints + 1 virtual MidHip). The DFS traversal rule *re-emits* each branch node after every child subtree, producing 67 slots for 34 unique joints.

---

## How the Encoding Works

### Step-by-step

1. **Extract landmarks** — MediaPipe Pose detects 33 keypoints per frame: (x, y, visibility) normalized to [0,1]
2. **Append virtual MidHip** — joint 33 = average of L_Hip (23) and R_Hip (24), making 34 total nodes
3. **Apply DFS ordering** — reorder 34 joints into 67 columns using the tree traversal rule
4. **Fill missing values** (`address_zero_val`) — when a landmark is undetected (x=0, y=0), copy the left neighbor's value
5. **Normalize** — min-max normalize X and Y globally across all frames, excluding zero entries
6. **Encode to PNG** — multiply by 255, cast to uint8, save as 3-channel PNG via PIL

### Channel Semantics

| Channel | Value | Encoding |
|---------|-------|----------|
| R (0) | X position | 0 = leftmost position seen, 255 = rightmost |
| G (1) | Y position | 0 = topmost, 255 = bottommost |
| B (2) | Visibility | 0 = never detected, 255 = fully confident |

### Why DFS?

Pre-order DFS traversal ensures **anatomically adjacent joints stay near each other in column space**. Left leg joints occupy adjacent columns, right leg follows, then arms, then face. This spatial locality matters for 2D convolutions — a 3×3 kernel naturally captures correlations between neighboring joints in the kinematic chain.

---

## The Skeleton Tree & DFS Column Layout

### Tree Structure

```
Virtual MidHip (33)  ◄── tree root (avg of joints 23 & 24)
├── L_Hip (23) → L_Knee (25) → L_Ankle (27) → L_Heel (29) → L_Foot_Index (31)
├── R_Hip (24) → R_Knee (26) → R_Ankle (28) → R_Heel (30) → R_Foot_Index (32)
├── L_Shoulder (11) → L_Elbow (13) → L_Wrist (15) → {L_Pinky(17), L_Index(19), L_Thumb(21)}
├── R_Shoulder (12) → R_Elbow (14) → R_Wrist (16) → {R_Pinky(18), R_Index(20), R_Thumb(22)}
└── Nose (0)
    ├── L_Eye_Inner (1) → L_Eye (2) → L_Eye_Outer (3) → L_Ear (7)
    ├── R_Eye_Inner (4) → R_Eye (5) → R_Eye_Outer (6) → R_Ear (8)
    └── Mouth_L (9) → Mouth_R (10)
```

### DFS Traversal Rule

**Pre-order DFS:** emit each node on first visit, then re-emit it after returning from each child subtree. This produces **67 column slots** from 34 nodes.

Example — `L_Wrist (15)` with three children (Pinky, Index, Thumb):
```
[…, 15, 17, 15, 19, 15, 21, 15, …]
     ^       ^       ^       ^
   first   back    back   back after
   visit   from    from   last child
           Pinky   Index
```

Re-emission ensures a 2D conv kernel always has Wrist as a neighbor to each finger, matching the kinematic chain.

### Column-to-Body-Region Map

| Columns | Body Region | Key joints |
|---------|-------------|------------|
| 0–9 | Left leg | MidHip, L_Hip, L_Knee, L_Ankle, L_Heel, L_Foot_Index |
| 10–19 | Right leg | R_Hip, R_Knee, R_Ankle, R_Heel, R_Foot_Index |
| 20–35 | Left arm | L_Shoulder, L_Elbow, L_Wrist, L_Pinky, L_Index, L_Thumb |
| 36–51 | Right arm | R_Shoulder, R_Elbow, R_Wrist, R_Pinky, R_Index, R_Thumb |
| 52–66 | Face + root | Nose, eyes, ears, mouth; MidHip (re-emitted) |

---

## Installation

```bash
uv sync          # installs mediapipe, opencv, numpy, pillow, numba
```

**Requirements:** Python ≥ 3.10, `uv` package manager.

The MediaPipe pose model (`pose_landmarker_full.task`, ~9 MB) is downloaded automatically on first run.

---

## Usage

```bash
# Full pipeline: extract → generate TSSCI → decode and replay
uv run python src/main.py all --input sample_video.mp4 --output outputs/

# Run stages individually:
uv run python src/main.py extract  --input video.mp4  --output outputs/
uv run python src/main.py generate --input outputs/   --output outputs/
uv run python src/main.py play     --input outputs/   --output outputs/ [--fps 30]
```

The included `sample_video.mp4` is a 45-second jumping jacks demonstration (CC BY-SA 4.0, Taco Fleur / Cavemantraining via Wikimedia Commons).

---

## Pipeline Architecture

```
Video → extract_landmarks → (N, 33, 3)       [MediaPipe Pose, VIDEO mode]
              │                                shape: frames × 33 joints × (x,y,vis)
              ├──► annotated_video.mp4         [cv2 draw, POSE_CONNECTIONS]
              │
              ▼
         append_midhip → (N, 34, 3)           [joint 33 = avg(23, 24)]
              │
         apply_dfs_ordering → (N, 67, 3)      [numpy advanced indexing via DFS_SEQUENCE]
              │
         address_zero_val → fill missing       [Numba @jit, O(N×67) scan]
              │
         normalize_tssci → [0, 1]             [min-max per channel, exclude zeros]
              │
         × 255 → uint8 PNG ──► tssci_image.png   [PIL, 3-channel, shape (N, 67)]
              │
              ▼  (decode path)
         load PNG → float32 / 255.0
              │
         inverse DFS map → (N, 33, 3)         [avg over repeated DFS columns per joint]
              │
         draw_skeleton_on_canvas (512×512)  ──► replay_video.mp4
```

**Data shape at each stage:**

| Stage | Shape | Notes |
|-------|-------|-------|
| Raw landmarks | `(1356, 33, 3)` | 30 fps × 45 s |
| After MidHip | `(1356, 34, 3)` | +1 virtual joint |
| After DFS | `(1356, 67, 3)` | 67 cols = 34 nodes × DFS rule |
| TSSCI PNG | `(1356, 67)` px | 3 channels, uint8 |
| Decoded | `(1356, 33, 3)` | averaged over repeated cols |

---

## Normalization Strategy

### `address_zero_val` — fill missing detections

Undetected landmarks produce (0, 0, 0). Left as-is, these create black vertical stripes interpreted by a CNN as "zero position" — a spurious signal. Fix: scan left-to-right; copy left neighbor whenever a zero entry is found.

```
Before:  [0.3, 0.4, 0.0, 0.0, 0.7]
After:   [0.3, 0.4, 0.4, 0.4, 0.7]
                     ↑    ↑ filled from left neighbor
```

### `normalize_tssci` — global min-max

X and Y are normalized globally across all frames, excluding zero entries from the min/max. This uses the full [0, 255] dynamic range, making the image visually interpretable and maximally informative for downstream CNNs.

---

## Performance

Inner loops compiled with **Numba `@jit(nopython=True, cache=True)`**:
- `_fill_zeros_inplace` in `tssci_generator.py` — O(N × 67) scan
- `_pack_landmarks` in `pose_estimator.py` — per-frame landmark packing

`cache=True` persists compiled bytecode between runs, eliminating JIT warm-up on subsequent invocations.

---

## File Structure

```
tssci/
├── docs/
│   ├── images/              Visualizations embedded in this README
│   ├── PRD.md               Educational product requirements
│   ├── TASKS.md             Implementation task list
│   └── PLANNING.md          Architecture & design decisions
├── models/
│   └── pose_landmarker_full.task   Downloaded on first run
├── outputs/
│   ├── annotated_video.mp4
│   ├── tssci_image.png
│   ├── replay_video.mp4
│   └── landmarks.npy
├── src/
│   ├── body_graph.py        DFS tree definition + column sequence (67 cols)
│   ├── pose_estimator.py    MediaPipe landmark extraction
│   ├── video_annotator.py   Skeleton overlay video writer
│   ├── tssci_generator.py   TSSCI image generation
│   ├── tssci_player.py      TSSCI → skeleton animation
│   └── main.py              CLI entry point
├── sample_video.mp4         Included demo video (jumping jacks, CC BY-SA 4.0)
├── sample_video_source.txt  Video attribution and license
└── pyproject.toml
```

---

## Reference

Segal, Y., et al. (2023). *TSSCI: Tree Structure Skeleton Color Image for Human Action Recognition*. Ben Gurion University of the Negev / Czech Technical University.

Original OpenPose-based reference: [yoramse/TSSCI](https://github.com/yoramse/TSSCI)

Sample video: *Jumping jacks and burpees* by Taco Fleur (Cavemantraining), [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jumping_jacks_and_burpees.webm), CC BY-SA 4.0.
