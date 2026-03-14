"""
Build the TSSCI (Tree Structure Skeleton Color Image) from landmark arrays.

Pipeline (matches Segal et al., 2023 reference implementation):
  1. Append virtual MidHip (avg of L_Hip + R_Hip) as landmark index 33
  2. Reindex all 34 landmarks by the DFS column sequence from body_graph
  3. addressZeroVal — fill zero (undetected) columns from left neighbor
  4. normalizeTSSI  — min-max normalize X and Y ignoring zeros
  5. Scale × 255 → uint8 PNG

Result shape: (N_frames, DFS_LEN, 3)
  rows     = time (one row per video frame)
  columns  = skeleton joints in DFS traversal order
  channels = [X position, Y position, visibility]
"""

import numpy as np
from PIL import Image
from numba import jit

# body_graph is a sibling module — resolved via sys.path set in main.py
from body_graph import DFS_SEQUENCE, DFS_LEN


@jit(nopython=True, cache=True)
def _fill_zeros_inplace(arr: np.ndarray) -> np.ndarray:
    """
    Numba-compiled: replace zero columns with the left neighbor's values.

    A 'zero column' means the keypoint was not detected by MediaPipe
    (x=0, y=0, vis=0). Copying from the left preserves spatial continuity
    in the TSSCI image and avoids dark vertical stripes that would confuse
    a downstream CNN. This is the compiled equivalent of the reference
    function `addressZeroVal`.

    Scan order: left-to-right within each frame row so that fills
    propagate correctly through consecutive missing columns.

    Args:
        arr: Float32 array (N, D, 3), modified in-place

    Returns:
        arr with zero columns replaced
    """
    N, D, C = arr.shape
    for i in range(N):
        for j in range(1, D):
            if arr[i, j, 0] == 0.0 and arr[i, j, 1] == 0.0:
                for c in range(C):
                    arr[i, j, c] = arr[i, j - 1, c]
    return arr


def append_midhip(landmarks: np.ndarray) -> np.ndarray:
    """
    Append a virtual MidHip landmark (index 33) to every frame.

    MidHip = (L_Hip + R_Hip) / 2. It serves as the symmetric root of the
    body spanning tree and sits near the center of mass, providing a stable
    anchor for the DFS traversal.

    Args:
        landmarks: Shape (N, 33, 3)

    Returns:
        Shape (N, 34, 3) with MidHip appended as the 34th column
    """
    mid = (landmarks[:, 23:24, :] + landmarks[:, 24:25, :]) / 2.0
    return np.concatenate([landmarks, mid], axis=1)  # (N, 34, 3)


def apply_dfs_ordering(landmarks_34: np.ndarray) -> np.ndarray:
    """
    Reindex landmark columns using the pre-computed DFS sequence.

    Each output column j corresponds to DFS_SEQUENCE[j] — the joint
    visited at step j of the DFS traversal. Branch nodes appear in
    multiple columns; their values are identical at this stage (averaging
    happens only during reconstruction in tssci_player).

    Args:
        landmarks_34: Shape (N, 34, 3)

    Returns:
        Shape (N, DFS_LEN, 3) reindexed via advanced numpy indexing
    """
    idx = np.array(DFS_SEQUENCE, dtype=np.int32)
    return landmarks_34[:, idx, :]  # numpy advanced indexing


def normalize_tssci(tssci: np.ndarray) -> np.ndarray:
    """
    Min-max normalize X (ch 0) and Y (ch 1) channels across all frames.

    Zero values indicate missing keypoints and are excluded from the
    min/max computation so they don't compress the range. After
    normalization zero entries remain 0 (rendered black in the image).
    Visibility (ch 2) is already in [0, 1] — left unchanged.

    Args:
        tssci: Shape (N, DFS_LEN, 3), float32

    Returns:
        Normalized array, same shape, values in [0, 1]
    """
    out = tssci.copy()
    for ch in range(2):  # X and Y only
        ch_data = out[:, :, ch]
        mask = ch_data != 0.0
        vals = ch_data[mask]
        if len(vals) > 0:
            vmin, vmax = vals.min(), vals.max()
            if vmax > vmin:
                ch_data[mask] = (ch_data[mask] - vmin) / (vmax - vmin)
    return out


def generate_tssci(landmarks: np.ndarray, output_path: str) -> np.ndarray:
    """
    Full TSSCI generation pipeline: (N, 33, 3) landmarks → PNG image.

    Args:
        landmarks:   Shape (N, 33, 3), float32, values normalized [0, 1]
        output_path: Where to save the PNG (lossless, no quality loss)

    Returns:
        uint8 TSSCI image array (N, DFS_LEN, 3) — also saved to disk
    """
    lm34 = append_midhip(landmarks)                          # (N, 34, 3)
    tssci = apply_dfs_ordering(lm34).astype(np.float32)     # (N, DFS_LEN, 3)
    tssci = _fill_zeros_inplace(tssci)                       # in-place fill
    tssci = normalize_tssci(tssci)                           # [0, 1]
    img = (tssci * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(output_path)
    print(f"  TSSCI image → {output_path}  shape: {img.shape}")
    print(f"  (rows=frames, cols=DFS joints [{DFS_LEN}], ch=X,Y,visibility)")
    return img
