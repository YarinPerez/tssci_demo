# Implementation Tasks
# TSSCI: Tree Structure Skeleton Color Image Generation from Video

## Status Legend
- [ ] Not started
- [x] Complete

---

## Phase 0: Project Setup

- [x] T-00: Initialize `pyproject.toml` with `uv` and all dependencies
- [x] T-01: Create `src/__init__.py`
- [x] T-02: Create `outputs/` directory placeholder (`.gitkeep`)

---

## Phase 1: Pose Estimation (`src/pose_estimator.py`)

- [x] T-10: Implement `open_video(path)` — open video with cv2, return capture + metadata (fps, width, height, frame_count)
- [x] T-11: Implement `extract_landmarks(video_path)` — run MediaPipe Pose on every frame, return `(frames: List[ndarray(H,W,3)], landmarks: List[ndarray(33,3)])`
  - Each landmark array is `(x, y, visibility)` normalized to [0,1]
  - Frames with no detection → landmark row of zeros
- [x] T-12: Add Numba `@jit` compilation to the landmark-packaging inner loop
- [x] T-13: Validate output shape: assert `len(frames) == len(landmarks)` and `landmarks[i].shape == (33, 3)`

**Note:** MediaPipe 0.10+ dropped the legacy `solutions` API. Uses new `mp.tasks.vision.PoseLandmarker` (VIDEO running mode). Model auto-downloaded to `models/`.

---

## Phase 2: Video Annotator (`src/video_annotator.py`)

- [x] T-20: Implement `draw_skeleton_on_frame(frame, landmarks_33x3)` — convert normalized (x,y) to pixel coords, draw with cv2
- [x] T-21: Implement `write_annotated_video(frames, landmarks_list, output_path, fps)` — iterate frames, annotate each, write with `cv2.VideoWriter`
- [x] T-22: Uses `mp4v` codec; connections from `PoseLandmarksConnections.POSE_LANDMARKS`

---

## Phase 3: Body Graph / DFS (`src/body_graph.py`)

- [x] T-30: Define `MEDIAPIPE_TREE: dict[int, list[int]]` — adjacency list rooted at virtual node 33 (MidHip)
- [x] T-31: Implement `dfs_column_sequence(tree, root)` — recursive DFS returning column index list (branch nodes repeated after each child)
- [x] T-32: Export `DFS_SEQUENCE: list[int]` — computed at module load time
- [x] T-33: Export `DFS_LEN: int = 67` — length of DFS sequence
- [x] T-34: Comments explain the re-emit-after-child rule with examples

---

## Phase 4: TSSCI Generator (`src/tssci_generator.py`)

- [x] T-40: Implement `append_midhip` — add virtual node 33 = avg(23, 24) → shape `(N, 34, 3)`
- [x] T-41: Implement `apply_dfs_ordering` — reindex via DFS_SEQUENCE using numpy advanced indexing
- [x] T-42: Implement `_fill_zeros_inplace` (Numba) — fill zero columns from left neighbor
- [x] T-43: Implement `normalize_tssci` — min-max normalize X/Y ignoring zeros; visibility unchanged
- [x] T-44: Implement `generate_tssci` — orchestrate pipeline, save PNG with PIL
- [x] T-45: Numba `@jit(nopython=True, cache=True)` on `_fill_zeros_inplace`

---

## Phase 5: TSSCI Player (`src/tssci_player.py`)

- [x] T-50: Implement `load_tssci` — load PNG, normalize to [0,1] float
- [x] T-51: Implement `build_inverse_dfs_map` — joint_idx → [column positions]
- [x] T-52: Implement `reconstruct_landmarks` — average over repeated DFS columns per joint
- [x] T-53: Implement `draw_skeleton_on_canvas` — blank white 512×512 canvas with cv2
- [x] T-54: Implement `write_replay_video` — decode row-by-row, write MP4

---

## Phase 6: CLI Entry Point (`src/main.py`)

- [x] T-60: `argparse` with subcommands: `all`, `extract`, `generate`, `play`
- [x] T-61: Wire `extract` → `pose_estimator` + `video_annotator`
- [x] T-62: Wire `generate` → `tssci_generator`
- [x] T-63: Wire `play` → `tssci_player`
- [x] T-64: Wire `all` → extract → generate → play in sequence (in-memory)
- [x] T-65: Progress messages and output paths printed on completion

---

## Phase 7: Documentation & README

- [x] T-70: `README.md` with concept, installation, usage, DFS diagram, pipeline diagram
- [x] T-71: All outputs saved to `outputs/` directory

---

## Verification Checklist

- [x] V-01: `uv run python src/main.py all --input sample.mp4 --output outputs/` runs without errors
- [x] V-02: `outputs/annotated_video.mp4` written (skeleton visible on real video input)
- [x] V-03: `outputs/tssci_image.png` shape = `(N_frames, 67, 3)` ✓
- [x] V-04: `outputs/replay_video.mp4` skeleton animation written ✓
- [x] V-05: All `src/*.py` files ≤ 150 lines ✓
- [x] V-06: All imports succeed ✓
