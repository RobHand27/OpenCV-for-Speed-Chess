"""YOLOv8 chess piece detector, base-anchor projector, and physical anomaly scanner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import config
from modules.homography import BoardHomography


_PIECE_WORDS = {
    "pawn": "p",
    "knight": "n",
    "bishop": "b",
    "rook": "r",
    "queen": "q",
    "king": "k",
}


def normalize_class_name_to_fen(name: str) -> Optional[str]:
    """Normalize common Roboflow/Kaggle class labels to single-character FEN symbols."""
    stripped = str(name).strip()
    if stripped in ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"):
        return stripped

    lower = stripped.lower().replace("-", "_").replace(" ", "_")
    if lower in ("board", "chessboard", "empty", "square"):
        return None

    # Handle two-letter codes like wP, bp, wK, bq
    if len(stripped) == 2 and stripped[0].lower() in ("w", "b"):
        piece_ch = stripped[1].lower()
        if piece_ch in ("p", "n", "b", "r", "q", "k"):
            return piece_ch.upper() if stripped[0].lower() == "w" else piece_ch

    is_white = "white" in lower or lower.startswith("w_")
    is_black = "black" in lower or lower.startswith("b_")
    if is_white == is_black:
        return None

    for word, fen_lower in _PIECE_WORDS.items():
        if word in lower:
            return fen_lower.upper() if is_white else fen_lower
    return None


def square_to_algebraic(row: int, col: int) -> str:
    """Convert (row, col) with row 0=rank 8, col 0=file 'a' to algebraic name like 'e4'."""
    file_char = chr(ord("a") + col)
    rank_char = str(8 - row)
    return f"{file_char}{rank_char}"


class ChessPieceDetector:
    """Runs YOLOv8 inference, maps base anchors to 8x8 squares, and scans physical anomalies."""

    def __init__(
        self,
        weights_path: str = config.YOLO_WEIGHTS_PATH,
        use_mock: bool = False,
    ) -> None:
        self.weights_path = weights_path
        self.use_mock = use_mock
        self.model: Any = None
        self.device: str = self._select_device()
        self.class_id_to_fen: dict[int, str] = dict(config.CLASS_ID_TO_FEN)
        self.mock_detections: list[dict[str, Any]] = []
        # Precompute gamma lookup tables for fast dual-pass highlight/shadow recovery
        self._gamma_dark_lut = np.array(
            [((i / 255.0) ** 1.22) * 255 for i in range(256)], dtype=np.uint8
        )
        self._gamma_light_lut = np.array(
            [((i / 255.0) ** 0.85) * 255 for i in range(256)], dtype=np.uint8
        )

        if not self.use_mock:
            weights_file = Path(self.weights_path)
            if not weights_file.exists():
                raise FileNotFoundError(
                    f"YOLO weights not found at '{self.weights_path}'. "
                    "Train weights with scripts/train_yolo.py or initialize with use_mock=True."
                )
            from ultralytics import YOLO

            self.model = YOLO(str(weights_file))
            self._resolve_model_class_mapping()

    @staticmethod
    def _select_device() -> str:
        """Select CUDA, Apple Silicon MPS, or CPU automatically for fast inference."""
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _resolve_model_class_mapping(self) -> None:
        """Align the loaded YOLO model's class IDs with canonical FEN piece symbols."""
        names = getattr(self.model, "names", None)
        if not isinstance(names, dict):
            return

        resolved: dict[int, str] = {}
        for cls_id, raw_name in names.items():
            fen_char = normalize_class_name_to_fen(str(raw_name))
            if fen_char is not None:
                resolved[int(cls_id)] = fen_char

        # Only override default mapping if model names clearly encode chess piece classes
        if len(resolved) >= 6:
            self.class_id_to_fen = resolved

    def set_mock_detections(self, detections: list[dict[str, Any]]) -> None:
        """Provide synthetic detections for offline unit testing and simulation."""
        self.mock_detections = detections

    def extract_base_anchor(
        self, bbox: tuple[float, float, float, float]
    ) -> tuple[float, float]:
        """Compute perspective-corrected circular-base anchor (u, v) from raw bbox (x1, y1, x2, y2)."""
        x1, y1, x2, y2 = bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        u = 0.5 * float(x1 + x2)

        # Knocked-over pieces lie sideways, so their geometric center reflects their board position
        if (w / h) > config.KNOCKED_OVER_ASPECT_RATIO:
            v = 0.5 * float(y1 + y2)
        else:
            # Default 80% down the box, clamped by box width for very tall low-angle pieces
            base_offset = min(
                (1.0 - config.BASE_ANCHOR_Y_RATIO) * h,
                config.BASE_ANCHOR_MAX_WIDTH_RATIO * w,
            )
            v = float(y2) - base_offset

        return float(u), float(v)

    def _preprocess_frame(self, raw_frame: np.ndarray) -> np.ndarray:
        """Optional CLAHE luminance normalization for harsh shadows or low-contrast boards."""
        if not config.YOLO_APPLY_CLAHE:
            return raw_frame
        lab = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _box_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / (a1 + a2 - inter)

    def _predict_boxes(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], int, float]]:
        results = self.model.predict(
            image,
            conf=config.YOLO_CONF_THRESHOLD,
            iou=config.YOLO_IOU_THRESHOLD,
            imgsz=config.YOLO_IMGSZ,
            agnostic_nms=config.YOLO_AGNOSTIC_NMS,
            device=self.device,
            verbose=False,
        )[0]
        parsed: list[tuple[tuple[float, float, float, float], int, float]] = []
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return parsed
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        for box, cls_id, conf in zip(xyxy, cls_ids, confs):
            parsed.append(
                ((float(box[0]), float(box[1]), float(box[2]), float(box[3])), int(cls_id), float(conf))
            )
        return parsed

    def _run_raw_inference(self, raw_frame: np.ndarray) -> list[tuple[tuple[float, float, float, float], int, float]]:
        """Return list of ((x1, y1, x2, y2), cls_id, conf) with optional dual-pass contrast recovery."""
        if self.use_mock:
            parsed = []
            for det in self.mock_detections:
                bbox = tuple(float(v) for v in det["bbox"])
                cls_id = int(det["cls_id"])
                conf = float(det.get("conf", 0.95))
                parsed.append((bbox, cls_id, conf))
            return parsed

        infer_frame = self._preprocess_frame(raw_frame)
        parsed = self._predict_boxes(infer_frame)

        # Dual-pass recovery: if white pieces blend into bright squares or black pieces hide in shadow,
        # run a highlight-compressed pass (or shadow-lift pass if black pieces are few) and merge
        if config.YOLO_DUAL_PASS_CONTRAST and len(parsed) < config.YOLO_DUAL_PASS_MIN_PIECES:
            w_cnt = sum(
                1 for _, cid, _ in parsed if (self.class_id_to_fen.get(cid) or "p").isupper()
            )
            b_cnt = len(parsed) - w_cnt
            # If fewer white pieces detected, compress highlights (gamma 1.22); otherwise lift shadows (0.85)
            lut = self._gamma_dark_lut if w_cnt <= b_cnt else self._gamma_light_lut
            alt_img = cv2.LUT(raw_frame, lut)
            extra = self._predict_boxes(alt_img)
            for box2, cid2, conf2 in extra:
                if all(self._box_iou(box2, box1) < 0.40 for box1, _, _ in parsed):
                    parsed.append((box2, cid2, conf2))

        return parsed

    def _check_straddling(
        self, row: int, col: int, x_prime: float, y_prime: float, dx_border: float, dy_border: float
    ) -> Optional[str]:
        """Determine if base point straddles an internal square boundary and identify neighbor."""
        sq = float(config.SQUARE_SIZE)
        margin = float(config.STRADDLE_MARGIN_PX)
        rem_x = x_prime % sq
        rem_y = y_prime % sq

        # Ignore outer board boundary edges (e.g. left side of a-file, top of 8th rank)
        straddle_x = (
            dx_border < margin
            and not (col == 0 and rem_x < margin)
            and not (col == 7 and rem_x > (sq - margin))
        )
        straddle_y = (
            dy_border < margin
            and not (row == 0 and rem_y < margin)
            and not (row == 7 and rem_y > (sq - margin))
        )

        if not (straddle_x or straddle_y):
            return None

        sq_name = square_to_algebraic(row, col)
        neighbors: list[str] = []
        if straddle_x:
            n_col = col - 1 if rem_x < margin else col + 1
            if 0 <= n_col <= 7:
                neighbors.append(square_to_algebraic(row, n_col))
        if straddle_y:
            n_row = row - 1 if rem_y < margin else row + 1
            if 0 <= n_row <= 7:
                neighbors.append(square_to_algebraic(n_row, col))

        if neighbors:
            return f"{sq_name}/{'/'.join(neighbors)}"
        return sq_name

    def detect_and_map(self, raw_frame: np.ndarray, homography: BoardHomography) -> dict[str, Any]:
        """Detect chess pieces, project base anchors onto 8x8 grid, and flag physical anomalies."""
        board_grid: list[list[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
        conf_grid: list[list[float]] = [[0.0 for _ in range(8)] for _ in range(8)]
        square_candidates: list[list[list[tuple[str, float]]]] = [
            [[] for _ in range(8)] for _ in range(8)
        ]
        physical_anomalies: list[str] = []
        detections_list: list[dict[str, Any]] = []

        raw_boxes = self._run_raw_inference(raw_frame)

        for bbox, cls_id, conf in raw_boxes:
            fen_char = self.class_id_to_fen.get(cls_id)
            if fen_char is None:
                continue

            x1, y1, x2, y2 = bbox
            u, v = self.extract_base_anchor(bbox)
            x_prime, y_prime = homography.project_point(u, v)
            sq_info = homography.warped_point_to_square(x_prime, y_prime)

            # Ignore captured pieces resting outside the playing surface
            if sq_info is None:
                continue

            row, col, dx_border, dy_border = sq_info
            sq_name = square_to_algebraic(row, col)

            # Physical Anomaly 1: Knocked-over tall piece
            aspect_ratio = (x2 - x1) / max(1.0, y2 - y1)
            is_knocked_over = (
                fen_char in config.TALL_PIECE_CHARS
                and aspect_ratio > config.KNOCKED_OVER_ASPECT_RATIO
            )
            if is_knocked_over:
                physical_anomalies.append(
                    f"ANOMALY: Knocked-over piece ({fen_char}) detected near {sq_name}"
                )

            # Physical Anomaly 2: Piece straddling internal square line
            straddle_label = self._check_straddling(row, col, x_prime, y_prime, dx_border, dy_border)
            is_straddling = straddle_label is not None
            if is_straddling:
                physical_anomalies.append(
                    f"ANOMALY: Piece ({fen_char}) straddling square line at {straddle_label}"
                )

            square_candidates[row][col].append((fen_char, conf))
            if conf > conf_grid[row][col]:
                board_grid[row][col] = fen_char
                conf_grid[row][col] = conf

            detections_list.append(
                {
                    "bbox": bbox,
                    "cls_id": cls_id,
                    "fen_char": fen_char,
                    "conf": conf,
                    "base_uv": (u, v),
                    "warped_xy": (x_prime, y_prime),
                    "square": sq_name,
                    "row": row,
                    "col": col,
                    "is_knocked_over": is_knocked_over,
                    "is_straddling": is_straddling,
                }
            )

        # Sort per-square candidates highest confidence first
        for r in range(8):
            for c in range(8):
                if len(square_candidates[r][c]) > 1:
                    square_candidates[r][c].sort(key=lambda item: item[1], reverse=True)

        return {
            "grid": board_grid,
            "conf_grid": conf_grid,
            "square_candidates": square_candidates,
            "physical_anomalies": physical_anomalies,
            "raw_detections": detections_list,
        }
