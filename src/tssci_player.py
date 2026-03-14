"""
Decode a TSSCI image back to a skeleton animation video.

Inverse of tssci_generator — reconstructs per-frame landmark arrays from
the TSSCI PNG and renders them as a skeleton animation on a blank canvas.

Reconstruction:
  - Build inverse DFS map: joint_idx → [column positions in DFS_SEQUENCE]
  - For each image row (frame), average tssci[row, cols, :] over all DFS
    columns belonging to each joint (branch nodes appear in multiple cols)
  - Convert averaged (x, y, visibility) back to a (33, 3) array

Note: Because normalization in generation is not invertible without storing
the original min/max values, the reconstructed positions are in a normalized
coordinate space. The skeleton shape (proportions, motion) is preserved;
only the absolute scale within [0,1] matches the TSSCI encoding.
"""

import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from body_graph import DFS_SEQUENCE, DFS_LEN

_conns = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
POSE_CONNECTIONS = [(c.start, c.end) for c in _conns]

# Canvas settings for skeleton replay video
CANVAS_W, CANVAS_H = 512, 512
CANVAS_BG = (255, 255, 255)   # white background (BGR)
JOINT_COLOR = (0, 180, 0)
BONE_COLOR = (200, 80, 0)
JOINT_RADIUS = 5
BONE_THICKNESS = 2
VISIBILITY_THRESHOLD = 0.15   # lower threshold for decoded landmarks


def load_tssci(image_path: str) -> np.ndarray:
    """
    Load a TSSCI PNG and convert to float32 in [0, 1].

    Args:
        image_path: Path to the TSSCI .png file

    Returns:
        Float32 array of shape (N_frames, DFS_LEN, 3)
    """
    img = np.array(Image.open(image_path)).astype(np.float32) / 255.0
    if img.shape[1] != DFS_LEN:
        raise ValueError(f"Expected {DFS_LEN} DFS columns, got {img.shape[1]}")
    return img


def build_inverse_dfs_map() -> dict[int, list[int]]:
    """
    Map each joint index (0–33) to its DFS column positions.

    Since DFS_SEQUENCE may list the same joint multiple times (branch
    nodes), each joint maps to a list of column indices. Averaging over
    these columns during reconstruction recovers the best estimate of that
    joint's (x, y, visibility) from the encoded TSSCI image.

    Returns:
        Dict: joint_idx → sorted list of column indices
    """
    inv: dict[int, list[int]] = {}
    for col, joint in enumerate(DFS_SEQUENCE):
        inv.setdefault(joint, []).append(col)
    return inv


def reconstruct_landmarks(tssci_row: np.ndarray,
                          inv_map: dict[int, list[int]]) -> np.ndarray:
    """
    Recover 33-landmark array from one TSSCI image row.

    For each of the 33 MediaPipe joints, collect all DFS columns where
    that joint appears and average them. The virtual MidHip (index 33)
    is skipped — it is not part of the standard MediaPipe output.

    Args:
        tssci_row: Shape (DFS_LEN, 3) — one frame's encoded values
        inv_map:   Output of build_inverse_dfs_map()

    Returns:
        Shape (33, 3) landmark array (x, y, visibility)
    """
    landmarks = np.zeros((33, 3), dtype=np.float32)
    for joint_idx, cols in inv_map.items():
        if joint_idx >= 33:
            continue  # skip virtual MidHip
        landmarks[joint_idx] = tssci_row[cols, :].mean(axis=0)
    return landmarks


def draw_skeleton_on_canvas(landmarks_33x3: np.ndarray) -> np.ndarray:
    """
    Render a skeleton on a blank white canvas.

    Args:
        landmarks_33x3: Shape (33, 3) with (x, y, visibility) in [0, 1]

    Returns:
        BGR canvas array of shape (CANVAS_H, CANVAS_W, 3)
    """
    canvas = np.full((CANVAS_H, CANVAS_W, 3), CANVAS_BG, dtype=np.uint8)

    # Bones first so joints render on top
    for a, b in POSE_CONNECTIONS:
        if (landmarks_33x3[a, 2] > VISIBILITY_THRESHOLD and
                landmarks_33x3[b, 2] > VISIBILITY_THRESHOLD):
            pa = (int(landmarks_33x3[a, 0] * CANVAS_W),
                  int(landmarks_33x3[a, 1] * CANVAS_H))
            pb = (int(landmarks_33x3[b, 0] * CANVAS_W),
                  int(landmarks_33x3[b, 1] * CANVAS_H))
            cv2.line(canvas, pa, pb, BONE_COLOR, BONE_THICKNESS)

    for i in range(33):
        x, y, vis = landmarks_33x3[i]
        if vis > VISIBILITY_THRESHOLD:
            cv2.circle(canvas, (int(x * CANVAS_W), int(y * CANVAS_H)),
                       JOINT_RADIUS, JOINT_COLOR, -1)

    return canvas


def write_replay_video(tssci_path: str, output_path: str,
                       fps: float = 30.0) -> None:
    """
    Decode TSSCI image row-by-row and write skeleton animation to MP4.

    Args:
        tssci_path:  Path to the TSSCI .png file
        output_path: Destination .mp4 path
        fps:         Frame rate for the output video
    """
    tssci = load_tssci(tssci_path)        # (N, DFS_LEN, 3)
    inv_map = build_inverse_dfs_map()
    n_frames = tssci.shape[0]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (CANVAS_W, CANVAS_H))

    for i in range(n_frames):
        lm = reconstruct_landmarks(tssci[i], inv_map)
        canvas = draw_skeleton_on_canvas(lm)
        writer.write(canvas)

    writer.release()
    print(f"  Replay video → {output_path}  ({n_frames} frames @ {fps:.1f} fps)")
