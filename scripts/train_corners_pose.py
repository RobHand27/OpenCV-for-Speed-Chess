"""Train a lightweight YOLOv8-pose 4-keypoint chessboard corner detector."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def _detect_best_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8-pose 4-corner chessboard detector.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT_DIR / "data" / "yolo_corners_pose" / "data.yaml"),
        help="Path to corner-pose data.yaml",
    )
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=config.CORNER_POSE_IMGSZ)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=config.CORNER_POSE_WEIGHTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Corner-pose YAML not found at '{data_yaml}'. Run scripts/prepare_corners_pose.py first."
        )

    from ultralytics import YOLO

    device = args.device or _detect_best_device()
    print(f"[Train Corners] model={args.model}, device={device}, epochs={args.epochs}, imgsz={args.imgsz}")
    model = YOLO(args.model)

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT_DIR / "runs"),
        name="chess_corners_pose",
        exist_ok=True,
        # IMPORTANT: disable flips so [a8, h8, h1, a1] chirality stays exact
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.10,
        scale=0.30,
        perspective=0.0005,
        mosaic=0.0,   # Keep full board context intact for corner keypoints
        erasing=0.10,
        cos_lr=True,
        patience=15,
    )

    save_dir = Path(getattr(results, "save_dir", ROOT_DIR / "runs" / "chess_corners_pose"))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")

    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, dest)
    print(f"[Train Corners] Exported corner-pose weights to {dest}")


if __name__ == "__main__":
    main()
