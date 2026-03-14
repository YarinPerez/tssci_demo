"""
Draw MediaPipe skeleton overlay onto video frames and write to MP4.

Uses cv2 drawing primitives with mp.solutions.pose.POSE_CONNECTIONS —
MediaPipe's official list of joint pairs defining the skeleton topology.
Landmarks are stored as normalized [0, 1] coordinates and converted to
pixel positions using the frame dimensions.
"""

import cv2
import numpy as np
import mediapipe as mp

# PoseLandmarksConnections.POSE_LANDMARKS is a list of Connection objects
# with .start and .end integer attributes — same topology as legacy API
_conns = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
POSE_CONNECTIONS = [(c.start, c.end) for c in _conns]

# Visual style constants
JOINT_COLOR = (0, 220, 0)       # bright green for keypoints
BONE_COLOR = (255, 100, 30)     # orange-blue for skeleton bones
JOINT_RADIUS = 4
BONE_THICKNESS = 2
VISIBILITY_THRESHOLD = 0.3      # landmarks below this are not drawn


def draw_skeleton_on_frame(frame: np.ndarray,
                           landmarks_33x3: np.ndarray) -> np.ndarray:
    """
    Draw skeleton overlay on a single frame using cv2 primitives.

    We draw bones before joints so joints appear on top. Landmarks with
    low visibility (MediaPipe confidence < threshold) are skipped to avoid
    drawing spurious points outside the image or on occluded body parts.

    Args:
        frame: BGR image array (H, W, 3)
        landmarks_33x3: Shape (33, 3) with (x, y, visibility),
                        coordinates normalized to [0, 1]

    Returns:
        Annotated copy of the frame
    """
    annotated = frame.copy()
    h, w = frame.shape[:2]

    # Pass 1: draw bones
    for start_idx, end_idx in POSE_CONNECTIONS:
        vis_a = landmarks_33x3[start_idx, 2]
        vis_b = landmarks_33x3[end_idx, 2]
        if vis_a > VISIBILITY_THRESHOLD and vis_b > VISIBILITY_THRESHOLD:
            pa = (int(landmarks_33x3[start_idx, 0] * w),
                  int(landmarks_33x3[start_idx, 1] * h))
            pb = (int(landmarks_33x3[end_idx, 0] * w),
                  int(landmarks_33x3[end_idx, 1] * h))
            cv2.line(annotated, pa, pb, BONE_COLOR, BONE_THICKNESS)

    # Pass 2: draw joints on top of bones
    for idx in range(33):
        x, y, vis = landmarks_33x3[idx]
        if vis > VISIBILITY_THRESHOLD:
            px, py = int(x * w), int(y * h)
            cv2.circle(annotated, (px, py), JOINT_RADIUS, JOINT_COLOR, -1)

    return annotated


def write_annotated_video(frames: list,
                          landmarks_array: np.ndarray,
                          output_path: str,
                          fps: float) -> None:
    """
    Annotate all frames with skeleton overlay and write to an MP4 file.

    Args:
        frames:          List of N BGR frames, each (H, W, 3)
        landmarks_array: Shape (N, 33, 3) — per-frame landmark arrays
        output_path:     Destination .mp4 path
        fps:             Frame rate for the output video
    """
    if not frames:
        raise ValueError("No frames to annotate")

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for i, frame in enumerate(frames):
        annotated = draw_skeleton_on_frame(frame, landmarks_array[i])
        writer.write(annotated)

    writer.release()
    print(f"  Annotated video → {output_path}  ({len(frames)} frames @ {fps:.1f} fps)")
