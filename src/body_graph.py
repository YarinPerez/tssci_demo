"""
Defines the MediaPipe skeleton as a spanning tree and computes the DFS
column ordering for TSSCI image construction.

Background:
  TSSCI encodes a video as a 2D image where columns correspond to skeleton
  joints visited in DFS order. Branch nodes (with multiple children) appear
  more than once — once initially, then once after returning from each child
  subtree. This mirrors Segal et al. (2023) which uses a 49-col sequence
  for 25 OpenPose keypoints. Here we use 34 MediaPipe nodes (33 + MidHip).

DFS rule: emit node when first visiting; re-emit after returning from each
child. For a chain A→B→C: dfs = [A, B, C, B, A] — A and B each appear
twice because each has one child (one "return"). A leaf appears once.
"""

# MediaPipe landmark index names (0–32) + virtual MidHip (33)
LANDMARK_NAMES: dict[int, str] = {
    0: "Nose", 1: "L_Eye_Inner", 2: "L_Eye", 3: "L_Eye_Outer",
    4: "R_Eye_Inner", 5: "R_Eye", 6: "R_Eye_Outer",
    7: "L_Ear", 8: "R_Ear", 9: "Mouth_L", 10: "Mouth_R",
    11: "L_Shoulder", 12: "R_Shoulder", 13: "L_Elbow", 14: "R_Elbow",
    15: "L_Wrist", 16: "R_Wrist", 17: "L_Pinky", 18: "R_Pinky",
    19: "L_Index", 20: "R_Index", 21: "L_Thumb", 22: "R_Thumb",
    23: "L_Hip", 24: "R_Hip", 25: "L_Knee", 26: "R_Knee",
    27: "L_Ankle", 28: "R_Ankle", 29: "L_Heel", 30: "R_Heel",
    31: "L_Foot_Index", 32: "R_Foot_Index", 33: "Mid_Hip",
}

# Spanning tree as adjacency list: parent → [children] (left-first ordering)
# Root: virtual MidHip (33) = average of L_Hip (23) and R_Hip (24)
MEDIAPIPE_TREE: dict[int, list[int]] = {
    # Root fans to both hips, both shoulders, and nose
    33: [23, 24, 11, 12, 0],
    # ── Left leg (single chain) ─────────────────────────
    23: [25],   # L_Hip    → L_Knee
    25: [27],   # L_Knee   → L_Ankle
    27: [29],   # L_Ankle  → L_Heel
    29: [31],   # L_Heel   → L_Foot_Index  (leaf)
    31: [],
    # ── Right leg (single chain) ────────────────────────
    24: [26],
    26: [28],
    28: [30],
    30: [32],
    32: [],
    # ── Left arm (wrist fans to 3 finger tips) ──────────
    11: [13],   # L_Shoulder → L_Elbow
    13: [15],   # L_Elbow    → L_Wrist
    15: [17, 19, 21],  # L_Wrist → Pinky, Index, Thumb
    17: [], 19: [], 21: [],
    # ── Right arm ───────────────────────────────────────
    12: [14],
    14: [16],
    16: [18, 20, 22],
    18: [], 20: [], 22: [],
    # ── Face: Nose fans to L-eye chain, R-eye chain, mouth
    0:  [1, 4, 9],
    1:  [2],    2:  [3],    3:  [7],    7:  [],   # L eye chain → L ear
    4:  [5],    5:  [6],    6:  [8],    8:  [],   # R eye chain → R ear
    9:  [10],   10: [],                           # mouth L → R
}


def dfs_column_sequence(tree: dict[int, list[int]], root: int) -> list[int]:
    """
    Compute DFS traversal column sequence for TSSCI image construction.

    Algorithm (recursive, pre-order):
      1. Emit current node.
      2. For each child: recurse into subtree, then re-emit current node.
         This "re-emit after child" step is why branch nodes appear
         multiple times — once per child visited after the first.

    Example — Wrist (15) with children [Pinky(17), Index(19), Thumb(21)]:
      dfs(15) = [15, 17, 15, 19, 15, 21, 15]
                 ^        ^        ^        ^ re-emitted after each child

    Args:
        tree: Adjacency list mapping parent → [children]
        root: Starting node index

    Returns:
        List of joint indices (repeated for branch nodes)
    """
    sequence = [root]
    for child in tree.get(root, []):
        sequence.extend(dfs_column_sequence(tree, child))
        sequence.append(root)  # re-emit parent after returning from child
    return sequence


# Pre-compute at module load — used by tssci_generator and tssci_player
DFS_SEQUENCE: list[int] = dfs_column_sequence(MEDIAPIPE_TREE, root=33)
DFS_LEN: int = len(DFS_SEQUENCE)  # 67 for the tree above


if __name__ == "__main__":
    print(f"DFS sequence length: {DFS_LEN}")
    print(f"DFS sequence: {DFS_SEQUENCE}")
    print("\nJoint occurrence counts:")
    for j in range(34):
        count = DFS_SEQUENCE.count(j)
        name = LANDMARK_NAMES.get(j, f"Joint_{j}")
        print(f"  [{j:2d}] {name:15s}  ×{count}")
