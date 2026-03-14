"""
TSSCI pipeline CLI — Tree Structure Skeleton Color Image from video.

Subcommands:
  all      Run full pipeline: extract → generate → play
  extract  Pose estimation + annotated video (saves landmarks.npy)
  generate TSSCI image from saved landmarks.npy
  play     Skeleton animation from TSSCI image

Examples:
  uv run python src/main.py all      --input video.mp4  --output outputs/
  uv run python src/main.py extract  --input video.mp4  --output outputs/
  uv run python src/main.py generate --input outputs/   --output outputs/
  uv run python src/main.py play     --input outputs/   --output outputs/
"""

import sys
import argparse
import numpy as np
from pathlib import Path

# Ensure src/ is in sys.path so sibling modules resolve correctly
# when the script is run as: uv run python src/main.py
sys.path.insert(0, str(Path(__file__).parent))

from pose_estimator import extract_landmarks          # noqa: E402
from video_annotator import write_annotated_video     # noqa: E402
from tssci_generator import generate_tssci            # noqa: E402
from tssci_player import write_replay_video           # noqa: E402


# ── Subcommand handlers ───────────────────────────────────────────────────────

def cmd_extract(args: argparse.Namespace,
                _landmarks=None, _fps=None) -> dict:
    """Pose estimation → landmarks.npy + annotated_video.mp4."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n[extract] Input: {args.input}")
    frames, fps, landmarks = extract_landmarks(args.input)

    annotated_path = str(out / "annotated_video.mp4")
    write_annotated_video(frames, landmarks, annotated_path, fps)

    # Persist landmarks and fps so 'generate' and 'play' can run standalone
    np.save(str(out / "landmarks.npy"), landmarks)
    np.save(str(out / "fps.npy"), np.array([fps], dtype=np.float32))
    print(f"  Landmarks  → {out / 'landmarks.npy'}  shape: {landmarks.shape}")

    return {"frames": frames, "fps": fps, "landmarks": landmarks}


def cmd_generate(args: argparse.Namespace,
                 landmarks=None, fps=None) -> dict:
    """Build TSSCI image from landmarks."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if landmarks is None:
        # Standalone mode: load from disk
        lm_path = Path(args.input) / "landmarks.npy"
        print(f"\n[generate] Loading landmarks: {lm_path}")
        landmarks = np.load(str(lm_path))
    else:
        print("\n[generate] Using in-memory landmarks")

    tssci_path = str(out / "tssci_image.png")
    generate_tssci(landmarks, tssci_path)
    return {"tssci_path": tssci_path}


def cmd_play(args: argparse.Namespace,
             tssci_path: str = None, fps: float = None) -> None:
    """Decode TSSCI → skeleton animation video."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if tssci_path is None:
        tssci_path = str(Path(args.input) / "tssci_image.png")

    if fps is None:
        fps_file = out / "fps.npy"
        fps = float(np.load(str(fps_file))[0]) if fps_file.exists() else 30.0

    # --fps flag overrides saved/derived fps
    if getattr(args, "fps", None):
        fps = args.fps

    replay_path = str(out / "replay_video.mp4")
    print(f"\n[play] TSSCI: {tssci_path}  fps={fps:.1f}")
    write_replay_video(tssci_path, replay_path, fps)


def cmd_all(args: argparse.Namespace) -> None:
    """Run the complete pipeline end-to-end."""
    print("=" * 55)
    print("  TSSCI Pipeline — all steps")
    print("=" * 55)

    state = cmd_extract(args)
    gen = cmd_generate(args, landmarks=state["landmarks"])
    cmd_play(args, tssci_path=gen["tssci_path"], fps=state["fps"])

    out = Path(args.output)
    print("\n" + "=" * 55)
    print("Done. Outputs saved to:", args.output)
    print(f"  {out / 'annotated_video.mp4'} — skeleton overlay on input video")
    print(f"  {out / 'tssci_image.png'}     — TSSCI encoding (frames × DFS joints)")
    print(f"  {out / 'replay_video.mp4'}    — skeleton animation decoded from TSSCI")
    print("=" * 55)


# ── CLI definition ────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tssci",
        description="TSSCI: Tree Structure Skeleton Color Image pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("all", "extract", "generate", "play"):
        p = sub.add_parser(name, help=f"Run '{name}' stage")
        p.add_argument("--input", required=True,
                       help="Input video (all/extract) or output dir (generate/play)")
        p.add_argument("--output", default="outputs/",
                       help="Directory for output files (default: outputs/)")
        if name == "play":
            p.add_argument("--fps", type=float, default=None,
                           help="Override frame rate for replay video")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    {"all": cmd_all, "extract": cmd_extract,
     "generate": cmd_generate, "play": cmd_play}[args.command](args)


if __name__ == "__main__":
    main()
