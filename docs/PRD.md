# Product Requirements Document (PRD)
# TSSCI: Tree Structure Skeleton Color Image Generation from Video

## 1. Overview

### 1.1 Purpose
This project implements the **TSSCI (Tree Structure Skeleton Color Image)** method, originally proposed by Segal et al. (2023) at Ben Gurion University / Czech Technical University. The core innovation is encoding an **entire human movement video as a single 2D RGB image**, enabling efficient deep learning-based exercise classification and scoring without temporal modeling.

### 1.2 Educational Objectives
- Understand how human pose estimation works (MediaPipe pipeline)
- Learn how tree-structured data representations enable compact encodings
- Explore Depth-First Search (DFS) traversal for skeleton graph ordering
- Understand the "super object" concept: converting temporal data to spatial image data
- See how normalization affects downstream machine learning performance

### 1.3 Problem Statement
Traditional video analysis for exercise classification requires:
- Temporal models (RNNs, LSTMs, Transformers) — high complexity
- 3D CNNs — extremely compute-intensive
- Optical flow — expensive to compute

**TSSCI solves this** by converting a variable-length video into a fixed-size 2D image, allowing standard 2D CNNs to classify entire exercises as single images.

---

## 2. Background & Theory

### 2.1 Human Pose Estimation with MediaPipe
MediaPipe Pose (BlazePose) detects **33 body landmarks** per frame:
- Each landmark has `(x, y, z, visibility)` values
- `x`, `y` are normalized to [0, 1] relative to image dimensions
- `visibility` ∈ [0, 1] indicates detection confidence
- We use `(x, y, visibility)` as the 3 channels in our TSSCI image

```
MediaPipe 33 Landmarks:
 0: Nose
 1: Left Eye Inner     2: Left Eye      3: Left Eye Outer
 4: Right Eye Inner    5: Right Eye     6: Right Eye Outer
 7: Left Ear           8: Right Ear
 9: Mouth Left        10: Mouth Right
11: Left Shoulder     12: Right Shoulder
13: Left Elbow        14: Right Elbow
15: Left Wrist        16: Right Wrist
17: Left Pinky        18: Right Pinky
19: Left Index        20: Right Index
21: Left Thumb        22: Right Thumb
23: Left Hip          24: Right Hip
25: Left Knee         26: Right Knee
27: Left Ankle        28: Right Ankle
29: Left Heel         30: Right Heel
31: Left Foot Index   32: Right Foot Index
```

**Virtual Landmark 33: MidHip** — computed as the average of Left Hip (23) and Right Hip (24). This serves as the symmetric root of our body tree.

### 2.2 Skeleton as a Tree (Graph Structure)
A human skeleton can be modeled as a **tree** (spanning tree of the pose graph):
- **Root**: Virtual MidHip (center of body mass)
- **Branches**: Left/Right body sides, face landmarks
- **Leaves**: Fingertips, toe tips, ears

The tree structure is defined by parent-child relationships between joints (see Section 4 for the full tree).

### 2.3 Depth-First Search (DFS) Traversal
DFS traversal of the skeleton tree produces a **linear ordering** of joint indices. When a node has multiple children, it appears multiple times in the DFS column list (once to "enter" each child's subtree, once to "return" after each).

This ordering is the key algorithmic contribution:
- **Preserves anatomical relationships**: nearby joints in the DFS sequence are anatomically connected
- **Deterministic**: always produces the same column ordering
- **Invertible**: can reconstruct the original 33 landmarks from the DFS sequence

### 2.4 TSSCI Image Encoding
Given a video with `N` frames and a DFS sequence of length `D`:

```
TSSCI Image shape: (N_frames, D, 3)
  - Rows    = frames (time axis)
  - Columns = DFS-ordered joints (spatial/structural axis)
  - Channels = (X, Y, visibility) of each joint
```

The image is then normalized and saved as a uint8 PNG. Each pixel encodes one joint's position/visibility at one frame.

**Visual interpretation:**
- Horizontal gradient across rows → movement over time
- Column structure → body part layout (follows anatomy)
- RGB channels → X position (Red), Y position (Green), Visibility (Blue)

---

## 3. System Requirements

### 3.1 Functional Requirements

| ID | Requirement |
|----|-------------|
| FR-01 | Accept an input video file (MP4, AVI, MOV) |
| FR-02 | Extract 33 MediaPipe landmarks per frame |
| FR-03 | Produce annotated video with skeleton overlay |
| FR-04 | Generate TSSCI image from landmark sequence |
| FR-05 | Save TSSCI image as lossless PNG |
| FR-06 | Decode TSSCI image back to skeleton animation |
| FR-07 | Provide CLI with `extract`, `generate`, `play`, `all` subcommands |

### 3.2 Non-Functional Requirements

| ID | Requirement |
|----|-------------|
| NFR-01 | All source files ≤ 150 lines |
| NFR-02 | Code runs under `uv` virtual environment |
| NFR-03 | Inner loops compiled with Numba `@jit` for performance |
| NFR-04 | All outputs saved to files for inspection |
| NFR-05 | Extensive inline comments for educational purposes |

---

## 4. Skeleton Tree Definition

### 4.1 MediaPipe Spanning Tree (Virtual Root = 33/MidHip)

```
Virtual MidHip (33) [TREE ROOT]
├── Left Hip (23)
│   └── Left Knee (25)
│       └── Left Ankle (27)
│           ├── Left Heel (29)
│           │   └── Left Foot Index (31)
│           └── [back to Left Ankle branch end]
├── Right Hip (24)
│   └── Right Knee (26)
│       └── Right Ankle (28)
│           ├── Right Heel (30)
│           │   └── Right Foot Index (32)
│           └── [back to Right Ankle branch end]
├── Left Shoulder (11)
│   └── Left Elbow (13)
│       └── Left Wrist (15)
│           ├── Left Pinky (17)
│           ├── Left Index (19)
│           └── Left Thumb (21)
├── Right Shoulder (12)
│   └── Right Elbow (14)
│       └── Right Wrist (16)
│           ├── Right Pinky (18)
│           ├── Right Index (20)
│           └── Right Thumb (22)
└── Nose (0)
    ├── Left Eye Inner (1)
    │   └── Left Eye (2)
    │       └── Left Eye Outer (3)
    │           └── Left Ear (7)
    ├── Right Eye Inner (4)
    │   └── Right Eye (5)
    │       └── Right Eye Outer (6)
    │           └── Right Ear (8)
    └── Mouth Left (9)
        └── Mouth Right (10)
```

### 4.2 DFS Column Sequence
DFS traversal (pre-order, left-to-right children) produces ~65 columns for MediaPipe's 34 nodes (33 + virtual MidHip). Branch nodes are repeated as the DFS "returns" after visiting each child subtree.

---

## 5. Processing Pipeline

```
[Input Video]
      │
      ▼
[Step 1: Pose Estimation]          src/pose_estimator.py
  - MediaPipe processes each frame
  - Extracts (x, y, visibility) for 33 landmarks
  - Returns List[ndarray(33,3)]
      │
      ├──────────────────────────────────────────────────────────────►
      │                                                              │
      ▼                                                              ▼
[Step 2: Video Annotation]        src/video_annotator.py    [Step 3: TSSCI Generation]   src/tssci_generator.py
  - Draw landmarks on frames                                  - Append virtual MidHip (33)
  - Draw skeleton connections                                 - Apply DFS column ordering
  - Write annotated MP4                                       - Fill missing keypoints (addressZeroVal)
                                                              - Normalize X/Y (normalizeTSSI)
                                                              - Scale to uint8, save PNG
                                                                      │
                                                                      ▼
                                                           [Step 4: TSSCI Player]    src/tssci_player.py
                                                             - Load TSSCI PNG
                                                             - Reverse DFS mapping
                                                             - Reconstruct 33 landmarks
                                                             - Animate skeleton
                                                             - Write replay MP4
```

---

## 6. Output Artifacts

| File | Description |
|------|-------------|
| `outputs/annotated_video.mp4` | Original video with skeleton overlay drawn by MediaPipe |
| `outputs/tssci_image.png` | TSSCI encoding: `(N_frames × DFS_cols × 3)` uint8 PNG |
| `outputs/replay_video.mp4` | Skeleton animation reconstructed from TSSCI image |

---

## 7. Normalization & Missing Data Strategy

### 7.1 Missing Keypoints (`addressZeroVal`)
When a landmark is not detected (x=0, y=0, visibility=0), copy the values from the **left neighbor** in the DFS sequence. This prevents zero-columns from disrupting spatial gradients in the image.

### 7.2 Min-Max Normalization (`normalizeTSSI`)
For X and Y channels:
```
For each keypoint position p across all frames:
  if p != 0:
    p_normalized = (p - min_nonzero) / (max_nonzero - min_nonzero)
```
Zero values (missing keypoints) are left as 0 (black). Visibility is kept as-is (already in [0,1]).

---

## 8. Visualization & Analysis Outputs

The README will include:
- Side-by-side: original frame | annotated frame
- TSSCI image visualization with labeled axes (frames vs. DFS joints)
- Comparison: original video skeleton | TSSCI-decoded skeleton
- DFS tree diagram showing the column ordering
- Per-column statistics: mean X/Y/visibility across the dataset

---

## 9. Dependencies

```toml
[project]
dependencies = [
    "mediapipe>=0.10",
    "opencv-python>=4.8",
    "numpy>=1.24",
    "pillow>=10.0",
    "numba>=0.58",
]
```

---

## 10. Success Criteria

1. `outputs/annotated_video.mp4` shows correct skeleton overlay
2. `outputs/tssci_image.png` has shape `(N_frames, ~65, 3)` (exact width = DFS sequence length)
3. `outputs/replay_video.mp4` skeleton matches original video motion
4. All source files are ≤ 150 lines
5. Code runs without errors: `uv run python src/main.py all --input sample.mp4 --output outputs/`
6. TSSCI image is visually interpretable (colorful, not all-black)
