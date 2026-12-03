"""Convert ChessReD2K corner annotations into YOLOv8-pose (4-keypoint) dataset format."""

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


# Canonical board corner keypoint order:
# 0: top_left (a8), 1: top_right (h8), 2: bottom_right (h1), 3: bottom_left (a1)
_CORNER_KEYS = ("top_left", "top_right", "bottom_right", "bottom_left")


def convert_chessred_corners_pose(
    data_dir: Path,
    out_dir: Path,
    copy_images: bool = False,
) -> Path:
    """Convert ChessReD2K annotations.corners into Ultralytics YOLOv8-pose labels + data.yaml."""
    ann_path = data_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing {ann_path}")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    images_by_id = {int(im["id"]): im for im in raw["images"]}
    corners_by_img = {int(c["image_id"]): c["corners"] for c in raw["annotations"]["corners"]}

    splits = raw["splits"]["chessred2k"]
    counts: dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        for img_id in splits[split_name]["image_ids"]:
            iid = int(img_id)
            if iid not in corners_by_img:
                continue
            im_meta = images_by_id[iid]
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
                    try:
                        os.link(src_img, dst_img)
                    except OSError:
                        shutil.copy2(src_img, dst_img)

            c = corners_by_img[iid]
            kpts: list[tuple[float, float]] = []
            for key in _CORNER_KEYS:
                kx = max(0.0, min(1.0, float(c[key][0]) / orig_w))
                ky = max(0.0, min(1.0, float(c[key][1]) / orig_h))
                kpts.append((kx, ky))

            xs = [p[0] for p in kpts]
            ys = [p[1] for p in kpts]
            pad = 0.02
            x_min = max(0.0, min(xs) - pad)
            x_max = min(1.0, max(xs) + pad)
            y_min = max(0.0, min(ys) - pad)
            y_max = min(1.0, max(ys) + pad)

            xc = 0.5 * (x_min + x_max)
            yc = 0.5 * (y_min + y_max)
            bw = max(1e-4, x_max - x_min)
            bh = max(1e-4, y_max - y_min)

            kpt_tokens = " ".join(f"{kx:.6f} {ky:.6f} 2" for kx, ky in kpts)
            line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {kpt_tokens}\n"
            (lbl_out_dir / f"{stem}.txt").write_text(line, encoding="utf-8")
            written += 1

        counts[split_name] = written

    yaml_path = out_dir / "data.yaml"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "kpt_shape": [4, 3],
        "nc": 1,
        "names": {0: "chessboard"},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    print(f"[Prepare Corners Pose] Wrote {counts} corner-pose labels to {out_dir}")
    print(f"[Prepare Corners Pose] Dataset config saved to {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ChessReD2K corners into YOLOv8-pose format."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "yolo_corners_pose")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()
    convert_chessred_corners_pose(
        args.data_dir.resolve(), args.out_dir.resolve(), copy_images=args.copy
    )


if __name__ == "__main__":
    main()
