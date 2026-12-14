"""YOLOv8 chess piece detector, base-anchor projector, and physical anomaly scanner."""

from __future__ import annotations

from pathlib import Path
import platform
import queue
import threading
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
        self.backend: str = "mock" if use_mock else "pytorch"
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
            self._load_best_backend(weights_file)
            self._resolve_model_class_mapping()

    @staticmethod
    def _is_apple_silicon() -> bool:
        return platform.system() == "Darwin" and platform.machine() == "arm64"

    @staticmethod
    def _coreml_matches_imgsz(mlpackage_path: Path, expected_imgsz: int) -> bool:
        spec_path = mlpackage_path / "Data" / "com.apple.CoreML" / "model.mlmodel"
        if not spec_path.is_file():
            return False
        try:
            from coremltools.models.utils import load_spec

            spec = load_spec(str(spec_path))
            img_type = spec.description.input[0].type.imageType
            return int(img_type.width) == int(expected_imgsz) and int(img_type.height) == int(expected_imgsz)
        except Exception:
            return False

    def _load_best_backend(self, weights_file: Path) -> None:
        """Select fastest available runtime per OS (CoreML/ANE on macOS, TRT/CUDA/ONNX/PT elsewhere)."""
        from ultralytics import YOLO

        # 1. macOS Apple Silicon -> CoreML (.mlpackage, FP16) on Apple Neural Engine
        if (
            self._is_apple_silicon()
            and config.YOLO_USE_COREML
            and weights_file.suffix.lower() == ".pt"
        ):
            coreml_path = weights_file.with_suffix(".mlpackage")
            try:
                import coremltools  # noqa: F401

                needs_export = (
                    not coreml_path.exists()
                    or not self._coreml_matches_imgsz(coreml_path, config.YOLO_IMGSZ)
                )
                if needs_export:
                    print(
                        f"Exporting {weights_file.name} to CoreML "
                        f"(imgsz={config.YOLO_IMGSZ}, half=True) for Apple Neural Engine..."
                    )
                    pt_model = YOLO(str(weights_file))
                    exported = pt_model.export(
                        format="coreml",
                        imgsz=config.YOLO_IMGSZ,
                        half=True,
                    )
                    if exported:
                        coreml_path = Path(str(exported))

                if coreml_path.exists():
                    self.model = YOLO(str(coreml_path), task="detect")
                    self.backend = "coreml"
                    # Trigger Apple Neural Engine JIT compilation during init so Frame 1 doesn't stutter
                    dummy = np.zeros((config.YOLO_IMGSZ, config.YOLO_IMGSZ, 3), dtype=np.uint8)
                    self.model.predict(dummy, imgsz=config.YOLO_IMGSZ, verbose=False)
                    return
            except Exception as exc:
                print(f"CoreML unavailable ({exc}); falling back to PyTorch ({self.device}).")

        # 2. Optional pre-exported cross-platform accelerators next to .pt
        if weights_file.suffix.lower() == ".pt":
            if self.device == "0":
                engine_path = weights_file.with_suffix(".engine")
                if engine_path.exists():
                    self.model = YOLO(str(engine_path), task="detect")
                    self.backend = "tensorrt"
                    return
            elif self.device == "cpu":
                onnx_path = weights_file.with_suffix(".onnx")
                if onnx_path.exists():
                    self.model = YOLO(str(onnx_path), task="detect")
                    self.backend = "onnx"
                    return

        # 3. Universal PyTorch fallback (.pt on CUDA, MPS, or CPU)
        self.model = YOLO(str(weights_file))
        self.backend = f"pytorch:{self.device}"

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
        predict_kwargs: dict[str, Any] = {
            "conf": config.YOLO_CONF_THRESHOLD,
            "iou": config.YOLO_IOU_THRESHOLD,
            "imgsz": config.YOLO_IMGSZ,
            "agnostic_nms": config.YOLO_AGNOSTIC_NMS,
            "verbose": False,
        }
        if self.backend != "coreml":
            predict_kwargs["device"] = self.device
        results = self.model.predict(image, **predict_kwargs)[0]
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

    @staticmethod
    def _compute_roi_crop(
        raw_frame: np.ndarray, homography: BoardHomography
    ) -> Optional[tuple[int, int, int, int]]:
        """Compute padded bounding box around calibrated board quad to boost YOLO piece resolution."""
        if not config.YOLO_ROI_CROP or homography.src_points is None:
            return None
        fh, fw = raw_frame.shape[:2]
        if fh <= 0 or fw <= 0:
            return None
        pts = np.asarray(homography.src_points, dtype=np.float32)
        if pts.shape != (4, 2):
            return None

        min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
        min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
        bw = max_x - min_x
        bh = max_y - min_y
        if bw < 60.0 or bh < 60.0:
            return None

        # Extra top padding catches tall Rank-8 kings/queens protruding above the back edge
        x0 = max(0, int(round(min_x - 0.15 * bw)))
        y0 = max(0, int(round(min_y - 0.26 * bh)))
        x1 = min(fw, int(round(max_x + 0.15 * bw)))
        y1 = min(fh, int(round(max_y + 0.12 * bh)))
        cw, ch = x1 - x0, y1 - y0
        if cw < 120 or ch < 120:
            return None
        # Only crop when it meaningfully trims background area (< 85% of full frame)
        if (cw * ch) >= 0.85 * (fw * fh):
            return None
        return x0, y0, x1, y1

    def _run_raw_inference(
        self,
        raw_frame: np.ndarray,
        expected_pieces: Optional[int] = None,
        allow_dual_pass: bool = False,
    ) -> list[tuple[tuple[float, float, float, float], int, float]]:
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

        if expected_pieces is not None:
            adaptive_thresh = max(6, expected_pieces - 2)
            min_pieces = (
                adaptive_thresh
                if allow_dual_pass
                else min(config.YOLO_DUAL_PASS_MIN_PIECES, adaptive_thresh)
            )
        else:
            min_pieces = config.YOLO_DUAL_PASS_MIN_PIECES
        # Dual-pass recovery: if white pieces blend into bright squares or black pieces hide in shadow,
        # run a highlight-compressed pass (or shadow-lift pass if black pieces are few) and merge
        if config.YOLO_DUAL_PASS_CONTRAST and len(parsed) < min_pieces:
            w_cnt = sum(
                1 for _, cid, _ in parsed if (self.class_id_to_fen.get(cid) or "p").isupper()
            )
            b_cnt = len(parsed) - w_cnt
            # If fewer white pieces detected, compress highlights (gamma 1.22); otherwise lift shadows (0.85)
            lut = self._gamma_dark_lut if w_cnt <= b_cnt else self._gamma_light_lut
            alt_img = cv2.LUT(raw_frame, lut)
            extra = self._predict_boxes(alt_img)
            for box2, cid2, conf2 in extra:
                overlaps = [
                    (idx, self._box_iou(box2, box1), conf1)
                    for idx, (box1, _, conf1) in enumerate(parsed)
                    if self._box_iou(box2, box1) >= 0.40
                ]
                if not overlaps:
                    parsed.append((box2, cid2, conf2))
                else:
                    best_idx, _, best_conf1 = max(overlaps, key=lambda item: item[1])
                    if conf2 > best_conf1 + 0.12:
                        parsed[best_idx] = (box2, cid2, conf2)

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

    def detect_and_map(
        self,
        raw_frame: np.ndarray,
        homography: BoardHomography,
        expected_pieces: Optional[int] = None,
        allow_dual_pass: bool = False,
    ) -> dict[str, Any]:
        """Detect chess pieces, project base anchors onto 8x8 grid, and flag physical anomalies."""
        board_grid: list[list[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
        conf_grid: list[list[float]] = [[0.0 for _ in range(8)] for _ in range(8)]
        square_candidates: list[list[list[tuple[str, float]]]] = [
            [[] for _ in range(8)] for _ in range(8)
        ]
        physical_anomalies: list[str] = []
        detections_list: list[dict[str, Any]] = []

        if self.use_mock:
            raw_boxes = self._run_raw_inference(
                raw_frame, expected_pieces=expected_pieces, allow_dual_pass=allow_dual_pass
            )
        else:
            roi = self._compute_roi_crop(raw_frame, homography)
            if roi is not None:
                rx0, ry0, rx1, ry1 = roi
                cropped_boxes = self._run_raw_inference(
                    raw_frame[ry0:ry1, rx0:rx1],
                    expected_pieces=expected_pieces,
                    allow_dual_pass=allow_dual_pass,
                )
                raw_boxes = [
                    (
                        (bx1 + rx0, by1 + ry0, bx2 + rx0, by2 + ry0),
                        cid,
                        conf,
                    )
                    for (bx1, by1, bx2, by2), cid, conf in cropped_boxes
                ]
            else:
                raw_boxes = self._run_raw_inference(
                    raw_frame, expected_pieces=expected_pieces, allow_dual_pass=allow_dual_pass
                )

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
            # Also record soft neighbor candidates when base anchor falls close to a square border
            edge_margin = float(getattr(config, "BORDER_CANDIDATE_MARGIN_PX", 18))
            sq_sz = float(config.SQUARE_SIZE)
            rem_x = x_prime % sq_sz
            rem_y = y_prime % sq_sz
            if dx_border < edge_margin:
                n_col = col - 1 if rem_x < edge_margin else col + 1
                if 0 <= n_col <= 7:
                    square_candidates[row][n_col].append((fen_char, conf * 0.85))
            if dy_border < edge_margin:
                n_row = row - 1 if rem_y < edge_margin else row + 1
                if 0 <= n_row <= 7:
                    square_candidates[n_row][col].append((fen_char, conf * 0.85))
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


class AsyncPieceDetector:
    """Single-slot background YOLO worker decoupling UI/motion tracking from inference latency."""

    def __init__(self, detector: ChessPieceDetector) -> None:
        self.detector = detector
        self._in_queue: queue.Queue[
            Optional[tuple[np.ndarray, BoardHomography, int, Any, Optional[int], bool]]
        ] = queue.Queue(maxsize=1)
        self._result_lock = threading.Lock()
        self._submit_lock = threading.Lock()
        self._latest_result: Optional[tuple[dict[str, Any], int, Any]] = None
        self._busy_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="AsyncYOLO")
        self._thread.start()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._in_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if job is None:
                self._busy_event.clear()
                break
            frame, homography_snap, epoch, meta, expected_pieces, allow_dual_pass = job
            try:
                det_info = self.detector.detect_and_map(
                    frame,
                    homography_snap,
                    expected_pieces=expected_pieces,
                    allow_dual_pass=allow_dual_pass,
                )
                with self._result_lock:
                    self._latest_result = (det_info, epoch, meta)
            finally:
                self._busy_event.clear()

    def is_busy(self) -> bool:
        """Return True while an inference job is queued or running."""
        return self._busy_event.is_set() or not self._in_queue.empty()

    def submit(
        self,
        raw_frame: np.ndarray,
        homography: BoardHomography,
        epoch: int,
        meta: Any = None,
        expected_pieces: Optional[int] = None,
        allow_dual_pass: bool = False,
    ) -> bool:
        """Queue a snapshot for background detection if the worker slot is free."""
        if self._stop_event.is_set():
            return False
        with self._submit_lock:
            if self.is_busy():
                return False
            job = (
                raw_frame.copy(),
                homography.snapshot(),
                epoch,
                meta,
                expected_pieces,
                allow_dual_pass,
            )
            self._busy_event.set()
            try:
                self._in_queue.put_nowait(job)
                return True
            except queue.Full:
                self._busy_event.clear()
                return False

    def poll(self) -> Optional[tuple[dict[str, Any], int, Any]]:
        """Non-blocking retrieval of the latest completed (det_info, epoch, meta) result."""
        with self._result_lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def close(self) -> None:
        """Stop the background worker cleanly."""
        self._stop_event.set()
        try:
            while not self._in_queue.empty():
                self._in_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._in_queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
