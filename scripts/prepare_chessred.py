"""Convert ChessReD2K annotations.json + 1024x1024 images into YOLOv8 dataset format."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from modules.detector import normalize_class_name_to_fen

# Inverse of config.CLASS_ID_TO_FEN: FEN char -> canonical class id (0..11)
_FEN_TO_CANONICAL_ID = {fen_ch: cls_id for cls_id, fen_ch in config.CLASS_ID_TO_FEN.items()}

# Canonical human-readable names matching config.CLASS_ID_TO_FEN (0..11)
_CANONICAL_NAMES = {
    0: "white-pawn",
    1: "white-knight",
    2: "white-bishop",
    3: "white-rook",
    4: "white-queen",
    5: "white-king",
    6: "black-pawn",
    7: "black-knight",
    8: "black-bishop",
    9: "black-rook",
    10: "black-queen",
    11: "black-king",
}


def convert_chessred2k(
    data_dir: Path,
    out_dir: Path,
    copy_images: bool = False,
) -> Path:
    """Convert ChessReD2K COCO-format piece bounding boxes into YOLOv8 labels + data.yaml."""
    ann_path = data_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing {ann_path}")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))

    # Build source category_id -> canonical YOLO class_id (0..11)
    cat_map: dict[int, int] = {}
    for cat in raw["categories"]:
        fen = normalize_class_name_to_fen(cat["name"])
        if fen is not None and fen in _FEN_TO_CANONICAL_ID:
            cat_map[int(cat["id"])] = _FEN_TO_CANONICAL_ID[fen]

    images_by_id = {int(im["id"]): im for im in raw["images"]}

    # Group bounding boxes by image_id
    boxes_by_img: dict[int, list[tuple[int, list[float]]]] = {}
    for ann in raw["annotations"]["pieces"]:
        if "bbox" not in ann:
            continue
        cid = cat_map.get(int(ann["category_id"]))
        if cid is None:
            continue
        img_id = int(ann["image_id"])
        boxes_by_img.setdefault(img_id, []).append((cid, ann["bbox"]))

    splits = raw["splits"]["chessred2k"]
    counts: dict[str, int] = {}
    total_boxes = 0

    for split_name in ("train", "val", "test"):
        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        img_ids = splits[split_name]["image_ids"]
        written = 0

        for img_id in img_ids:
            im_meta = images_by_id[int(img_id)]
            src_img = data_dir / im_meta["path"]
            if not src_img.exists():
                continue

            orig_w = float(im_meta["width"])
            orig_h = float(im_meta["height"])
            stem = Path(im_meta["file_name"]).stem

            dst_img = img_out_dir / im_meta["file_name"]
            if not dst_img.exists():
                if copy_images:
                    shutil.copy2(src_img, dst_img)
                else:
                    # Hardlink uses zero extra disk space; fall back to copy if cross-device
                    try:
                        os.link(src_img, dst_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)

            # Convert COCO [x_min, y_min, w, h] -> normalized YOLO [cls xc yc w h]
            lines: list[str] = []
            for cid, bbox in boxes_by_img.get(int(img_id), []):
                bx, by, bw, bh = [float(v) for v in bbox]
                xc = max(0.0, min(1.0, (bx + 0.5 * bw) / orig_w))
                yc = max(0.0, min(1.0, (by + 0.5 * bh) / orig_h))
                wn = max(0.0, min(1.0, bw / orig_w))
                hn = max(0.0, min(1.0, bh / orig_h))
                if wn > 0.0 and hn > 0.0:
                    lines.append(f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    total_boxes += 1

            (lbl_out_dir / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            written += 1

        counts[split_name] = written

    yaml_path = out_dir / "data.yaml"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(_CANONICAL_NAMES),
        "names": _CANONICAL_NAMES,
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    print(
        f"[Prepare ChessReD2K] Wrote {counts} images and {total_boxes} piece bounding boxes to {out_dir}"
    )
    print(f"[Prepare ChessReD2K] Dataset config saved to {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ChessReD2K annotations.json into YOLOv8 format."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT_DIR / "data",
        help="Path containing annotations.json and images/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "data" / "yolo_chessred",
        help="Output YOLOv8 dataset directory.",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy images instead of hardlinking.",
    )
    args = parser.parse_args()
    convert_chessred2k(args.data_dir.resolve(), args.out_dir.resolve(), copy_images=args.copy)


if __name__ == "__main__":
    main()
