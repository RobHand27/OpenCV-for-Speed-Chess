"""YOLOv8 training script with chess-specific lighting/perspective augmentations."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import yaml

# Ensure repository root is importable when running as a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from modules.detector import normalize_class_name_to_fen


def _detect_best_device() -> str:
    """Select CUDA, Apple Silicon MPS, or CPU automatically."""
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _validate_dataset_yaml(data_yaml: Path) -> None:
    """Inspect data.yaml and verify class names map cleanly to FEN symbols."""
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at '{data_yaml}'. "
            "Export a 12-class chess dataset in YOLOv8 format and pass --data path/to/data.yaml."
        )
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data.get("names")
    if not names:
        raise ValueError(f"No 'names' field found in {data_yaml}")

    print(f"[Train] Dataset '{data_yaml}' class mapping check:")
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for idx, raw_name in items:
        fen = normalize_class_name_to_fen(str(raw_name))
        status = f"-> '{fen}'" if fen else "-> [UNMAPPED / IGNORED]"
        print(f"  class {idx:2d}: {raw_name!r:18s} {status}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 chess piece detector.")
    parser.add_argument("--data", type=str, required=True, help="Path to Roboflow/Kaggle data.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO weights (use yolov8n.pt for max FPS, yolov8s.pt for higher small-piece mAP).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input image size (default: 1024)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--device", type=str, default=None, help="Training device ('0', 'mps', 'cpu')")
    parser.add_argument(
        "--output",
        type=str,
        default=config.YOLO_WEIGHTS_PATH,
        help="Destination path for exported best.pt weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data).resolve()
    _validate_dataset_yaml(data_yaml)

    from ultralytics import YOLO

    device = args.device or _detect_best_device()
    print(f"[Train] Starting training with model={args.model}, device={device}, epochs={args.epochs}")
    model = YOLO(args.model)

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT_DIR / "runs"),
        name="chess_yolo",
        exist_ok=True,
        # Heavy lighting & camera-angle augmentations tuned for physical chessboards
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=8.0,
        translate=0.10,
        scale=0.35,
        perspective=0.0005,
        flipud=0.0,     # Never flip chess pieces upside down
        fliplr=0.5,
        mosaic=0.5,
        close_mosaic=10,
        erasing=0.15,   # Simulates partial hand/piece occlusion
        cos_lr=True,
        patience=15,
    )

    save_dir = Path(getattr(results, "save_dir", ROOT_DIR / "runs" / "chess_yolo"))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")

    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, dest)
    print(f"[Train] Exported best weights to {dest}")

    # Run final validation pass for CS 445 paper metrics
    val_model = YOLO(str(dest))
    metrics = val_model.val(data=str(data_yaml), imgsz=args.imgsz, device=device)
    print(
        f"[Val] mAP@50: {metrics.box.map50:.4f} | "
        f"mAP@50-95: {metrics.box.map:.4f} | "
        f"Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f}"
    )


if __name__ == "__main__":
    main()
