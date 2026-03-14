"""
MediaPipe Pose estimation: extract 33 body landmarks per video frame.

Uses the MediaPipe Tasks API (mediapipe >= 0.10) with PoseLandmarker.
The model file is downloaded automatically on first use to models/.

MediaPipe outputs 33 landmarks with (x, y, z, visibility):
  - x, y: normalized [0, 1] relative to image dimensions
  - z: depth (not used in 2D TSSCI encoding)
  - visibility: detection confidence in [0, 1]

We store (x, y, visibility) as 3 channels per landmark → (33, 3) per frame.
"""

import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from numba import jit
from pathlib import Path

# Model bundle for MediaPipe Tasks API (downloaded once to models/)
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
_MODEL_PATH = Path(__file__).parent.parent / "models" / "pose_landmarker_full.task"

VisionTask = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions


def ensure_model() -> str:
    """Download pose model if not already cached. Returns path string."""
    _MODEL_PATH.parent.mkdir(exist_ok=True)
    if not _MODEL_PATH.exists():
        print(f"  Downloading pose model → {_MODEL_PATH} …")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("  Download complete.")
    return str(_MODEL_PATH)


@jit(nopython=True, cache=True)
def _pack_landmarks(xs: np.ndarray, ys: np.ndarray,
                    vs: np.ndarray, out: np.ndarray) -> None:
    """
    Numba-compiled: write (x, y, visibility) into a pre-allocated row.

    Compiled loops avoid Python overhead when processing large video batches.
    cache=True persists compiled bytecode so subsequent runs skip warm-up.

    Args:
        xs, ys, vs: 1-D float32 arrays of length 33
        out:        Output array (33, 3) — modified in-place
    """
    for i in range(xs.shape[0]):
        out[i, 0] = xs[i]
        out[i, 1] = ys[i]
        out[i, 2] = vs[i]


def open_video(path: str) -> tuple:
    """
    Open a video file and return capture + metadata.

    Returns:
        (cap, fps, width, height, frame_count)
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, width, height, frame_count


def extract_landmarks(video_path: str) -> tuple[list, float, np.ndarray]:
    """
    Run MediaPipe PoseLandmarker on every frame and collect landmarks.

    Operates in VIDEO running mode which applies temporal smoothing across
    frames, producing smoother trajectories suited for TSSCI encoding.

    Args:
        video_path: Path to the input video file

    Returns:
        frames:    List of N BGR frames, each ndarray (H, W, 3)
        fps:       Video frame rate (float)
        landmarks: ndarray (N, 33, 3) — (x, y, visibility) per joint.
                   Frames with no detection are all-zero rows.
    """
    model_path = ensure_model()
    cap, fps, width, height, frame_count = open_video(video_path)
    frames: list[np.ndarray] = []
    landmarks_list: list[np.ndarray] = []

    xs = np.zeros(33, dtype=np.float32)
    ys = np.zeros(33, dtype=np.float32)
    vs = np.zeros(33, dtype=np.float32)

    options = VisionTask.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionTask.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_idx = 0
    with VisionTask.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame.copy())

            # MediaPipe Tasks API requires RGB input wrapped in mp.Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(frame_idx * 1000 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            row = np.zeros((33, 3), dtype=np.float32)
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]  # first (only) person
                for i, lm in enumerate(lms):
                    xs[i], ys[i], vs[i] = lm.x, lm.y, lm.visibility
                _pack_landmarks(xs, ys, vs, row)  # Numba-compiled

            landmarks_list.append(row)
            frame_idx += 1

    cap.release()
    landmarks_array = np.stack(landmarks_list, axis=0)  # (N, 33, 3)
    print(f"  Extracted {len(frames)} frames, landmarks: {landmarks_array.shape}")
    return frames, fps, landmarks_array
