"""Board calibration, perspective warp, and coordinate projection module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import config


class BoardHomography:
    """Manages 2D homography between raw camera coordinates and an 800x800 top-down board."""

    def __init__(
        self,
        calibration_file: str = config.CALIBRATION_FILE,
        corner_weights_path: str = config.CORNER_POSE_WEIGHTS_PATH,
    ) -> None:
        self.calibration_file = calibration_file
        self.corner_weights_path = corner_weights_path
        self._corner_model: Any = None
        self._corner_device: str = self._select_device()
        self._prev_track_gray: Optional[np.ndarray] = None
        self._prev_track_pts: Optional[np.ndarray] = None
        self._track_frame_counter: int = 0
        self._initial_area: Optional[float] = None
        self.src_points: Optional[np.ndarray] = None  # shape (4, 2), float32
        self.H: Optional[np.ndarray] = None           # shape (3, 3), float64
        self.H_inv: Optional[np.ndarray] = None       # shape (3, 3), float64
        self.board_rotation: int = 0                  # 0, 90, 180, 270 clockwise

        w = float(config.WARP_SIZE)
        # Canonical destination corners: [TL (a8), TR (h8), BR (h1), BL (a1)]
        self._base_dst_points = np.array(
            [[0.0, 0.0], [w, 0.0], [w, w], [0.0, w]],
            dtype=np.float32,
        )
        self.dst_points = self._base_dst_points.copy()

        if self.calibration_file and Path(self.calibration_file).exists():
            self.load_calibration(self.calibration_file)

    def snapshot(self) -> "BoardHomography":
        """Return a lightweight thread-safe geometry snapshot without disk/model state."""
        snap = object.__new__(BoardHomography)
        snap.calibration_file = ""
        snap.corner_weights_path = ""
        snap._corner_model = None
        snap._corner_device = "cpu"
        snap._prev_track_gray = None
        snap._prev_track_pts = None
        snap._track_frame_counter = self._track_frame_counter
        snap._initial_area = self._initial_area
        snap.src_points = None if self.src_points is None else self.src_points.copy()
        snap.H = None if self.H is None else self.H.copy()
        snap.H_inv = None if self.H_inv is None else self.H_inv.copy()
        snap.board_rotation = self.board_rotation
        snap._base_dst_points = self._base_dst_points.copy()
        snap.dst_points = self.dst_points.copy()
        return snap

    def _compute_homography(self, save: bool = True) -> np.ndarray:
        """Compute H and H_inv from current src_points and dst_points."""
        if self.src_points is None or self.src_points.shape != (4, 2):
            raise ValueError("src_points must have shape (4, 2) before computing homography.")

        # Apply orientation rotation by cyclically shifting destination corners
        shift = (self.board_rotation // 90) % 4
        self.dst_points = np.roll(self._base_dst_points, shift=shift, axis=0)

        H, _ = cv2.findHomography(self.src_points.astype(np.float32), self.dst_points)
        if H is None:
            raise RuntimeError("cv2.findHomography failed to compute a valid transform.")
        self.H = H.astype(np.float64)
        self.H_inv = np.linalg.inv(self.H)
        if self._initial_area is None:
            self._initial_area = float(cv2.contourArea(self.src_points.reshape(-1, 1, 2)))

        if save and self.calibration_file:
            self.save_calibration(self.calibration_file)
        return self.H

    def save_calibration(self, path: Optional[str] = None) -> None:
        """Persist calibrated 4 corner points and board orientation to JSON."""
        target = Path(path or self.calibration_file)
        if self.src_points is None:
            return
        payload = {
            "src_points": self.src_points.tolist(),
            "board_rotation": self.board_rotation,
            "warp_size": config.WARP_SIZE,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_calibration(self, path: Optional[str] = None) -> bool:
        """Load cached calibration corners from JSON if present and valid."""
        target = Path(path or self.calibration_file)
        if not target.exists():
            return False
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            pts = np.array(data["src_points"], dtype=np.float32)
            if pts.shape != (4, 2):
                return False
            self.src_points = pts
            self.board_rotation = int(data.get("board_rotation", 0)) % 360
            self._compute_homography(save=False)
            return True
        except (json.JSONDecodeError, KeyError, ValueError, np.linalg.LinAlgError):
            return False

    def rotate_orientation(self, degrees: int = 90) -> Optional[np.ndarray]:
        """Rotate canonical board orientation clockwise by multiples of 90 degrees."""
        self.board_rotation = (self.board_rotation + degrees) % 360
        if self.src_points is not None:
            return self._compute_homography(save=True)
        return None

    def order_points(self, pts: np.ndarray) -> np.ndarray:
        """Sort 4 arbitrary (x, y) points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
        pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        ordered = np.zeros((4, 2), dtype=np.float32)

        sums = pts[:, 0] + pts[:, 1]       # x + y
        diffs = pts[:, 1] - pts[:, 0]      # y - x

        tl_idx = int(np.argmin(sums))
        br_idx = int(np.argmax(sums))
        ordered[0] = pts[tl_idx]
        ordered[2] = pts[br_idx]

        # Exclude already assigned indices so degenerate shapes never duplicate points
        remaining = [i for i in range(4) if i not in (tl_idx, br_idx)]
        if len(remaining) == 2:
            i0, i1 = remaining
            if diffs[i0] <= diffs[i1]:
                ordered[1] = pts[i0]
                ordered[3] = pts[i1]
            else:
                ordered[1] = pts[i1]
                ordered[3] = pts[i0]
        else:
            ordered[1] = pts[int(np.argmin(diffs))]
            ordered[3] = pts[int(np.argmax(diffs))]

        return ordered

    def _refine_corners_subpix(
        self, frame: np.ndarray, corners: np.ndarray, max_shift_px: float = 12.0
    ) -> np.ndarray:
        """Snap rough corner coordinates onto nearby sub-pixel saddle corners safely."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        refined = corners.astype(np.float32).reshape(-1, 1, 2).copy()
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        try:
            cv2.cornerSubPix(gray, refined, (7, 7), (-1, -1), criteria)
        except cv2.error:
            return corners.astype(np.float32)

        refined_2d = refined.reshape(4, 2)
        shifts = np.linalg.norm(refined_2d - corners.astype(np.float32), axis=1)
        # Only accept sub-pixel shifts that stayed close to the user/detected corner
        mask = shifts <= max_shift_px
        result = corners.astype(np.float32).copy()
        result[mask] = refined_2d[mask]
        return result

    def set_manual_corners(self, pts: np.ndarray, save: bool = True) -> np.ndarray:
        """Directly set 4 board corners (useful for headless calibration and testing)."""
        self.src_points = self.order_points(pts)
        return self._compute_homography(save=save)

    def calibrate_interactive(self, frame: np.ndarray, refine: bool = True) -> np.ndarray:
        """Open an interactive window for 4-click manual calibration of outer board corners."""
        window_name = "Calibrate Board Corners (Click TL, TR, BR, BL)"
        clicked_points: list[tuple[int, int]] = []
        labels = ["TL (a8)", "TR (h8)", "BR (h1)", "BL (a1)"]

        def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 4:
                clicked_points.append((x, y))

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, _on_mouse)

        try:
            while True:
                display = frame.copy()
                next_idx = len(clicked_points)
                prompt = (
                    f"Click corner {next_idx + 1}/4: {labels[next_idx]} | 'r': reset | 'a': auto"
                    if next_idx < 4
                    else "4 corners captured!"
                )
                cv2.rectangle(display, (10, 10), (620, 46), (20, 20, 20), -1)
                cv2.putText(
                    display, prompt, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2,
                )

                for idx, (px, py) in enumerate(clicked_points):
                    cv2.circle(display, (px, py), 5, (0, 255, 0), -1)
                    cv2.putText(
                        display, labels[idx], (px + 8, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                    )

                if len(clicked_points) >= 2:
                    for i in range(len(clicked_points) - 1):
                        cv2.line(display, clicked_points[i], clicked_points[i + 1], (0, 255, 0), 2)

                cv2.imshow(window_name, display)
                key = cv2.waitKey(20) & 0xFF

                if key == ord("r"):
                    clicked_points.clear()
                elif key == ord("a"):
                    if self.auto_detect_corners(frame):
                        return self.H  # type: ignore[return-value]
                elif len(clicked_points) == 4:
                    pts = np.array(clicked_points, dtype=np.float32)
                    pts = self.order_points(pts)
                    if refine:
                        pts = self._refine_corners_subpix(frame, pts)
                    self.src_points = self.order_points(pts)
                    return self._compute_homography(save=True)
                elif key == 27:  # ESC
                    raise RuntimeError("Interactive calibration cancelled by user.")
        finally:
            cv2.destroyWindow(window_name)

    @staticmethod
    def _select_device() -> str:
        """Select CUDA, Apple Silicon MPS, or CPU automatically for corner-pose inference."""
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _try_yolo_pose_corners(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect ordered [a8, h8, h1, a1] corners using trained YOLOv8-pose weights."""
        weights_file = Path(self.corner_weights_path)
        if not self.corner_weights_path or not weights_file.exists():
            return None

        if self._corner_model is None:
            from ultralytics import YOLO

            self._corner_model = YOLO(str(weights_file))

        res = self._corner_model.predict(
            frame,
            conf=config.CORNER_POSE_CONF_THRESHOLD,
            imgsz=config.CORNER_POSE_IMGSZ,
            device=self._corner_device,
            verbose=False,
        )[0]

        kpts = getattr(res, "keypoints", None)
        boxes = getattr(res, "boxes", None)
        if kpts is None or kpts.xy is None or len(kpts.xy) == 0:
            return None

        best_idx = int(boxes.conf.argmax().item()) if (boxes is not None and len(boxes.conf) > 0) else 0
        pts = kpts.xy[best_idx].cpu().numpy().astype(np.float32)
        if pts.shape != (4, 2):
            return None

        frame_area = float(frame.shape[0] * frame.shape[1])
        poly = pts.reshape(-1, 1, 2)
        if cv2.contourArea(poly) < 0.05 * frame_area or not cv2.isContourConvex(poly):
            return None

        return self._refine_corners_subpix(frame, pts, max_shift_px=6.0)

    def _try_chessboard_sb_corners(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Attempt exact 7x7 inner-corner detection and extrapolate outer 8x8 corners."""
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        found, inner = cv2.findChessboardCornersSB(gray, (7, 7), flags=flags)
        if not found or inner is None or len(inner) != 49:
            return None

        grid = inner.reshape(7, 7, 2).astype(np.float32)
        # Extrapolate 1 square outward from the 7x7 internal intersections
        tl = grid[0, 0] - (grid[0, 1] - grid[0, 0]) - (grid[1, 0] - grid[0, 0])
        tr = grid[0, 6] + (grid[0, 6] - grid[0, 5]) - (grid[1, 6] - grid[0, 6])
        br = grid[6, 6] + (grid[6, 6] - grid[6, 5]) + (grid[6, 6] - grid[5, 6])
        bl = grid[6, 0] - (grid[6, 1] - grid[6, 0]) + (grid[6, 0] - grid[5, 0])
        return np.array([tl, tr, br, bl], dtype=np.float32)

    def compute_grid_alignment_score(self, warped_frame: np.ndarray) -> float:
        """Score how well warped 100px grid lines align with actual checkerboard edges."""
        gray = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2GRAY) if warped_frame.ndim == 3 else warped_frame
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        sq = config.SQUARE_SIZE
        # Use ±8px window and harmonic mean of X/Y edge contrast so minor sub-pixel jitter is
        # tolerated while 1-rank cutoffs or 25px+ shifts fail sharply.
        line_x = np.mean([np.median(np.max(gx[:, k * sq - 8:k * sq + 9], axis=1)) for k in range(1, 8)])
        mid_x = np.mean([np.median(gx[:, k * sq + 30:k * sq + 70]) for k in range(8)])
        line_y = np.mean([np.median(np.max(gy[k * sq - 8:k * sq + 9, :], axis=0)) for k in range(1, 8)])
        mid_y = np.mean([np.median(gy[k * sq + 30:k * sq + 70, :]) for k in range(8)])
        score_x = float(line_x / max(1.0, mid_x))
        score_y = float(line_y / max(1.0, mid_y))
        return float((2.0 * score_x * score_y) / max(1e-6, score_x + score_y))

    def compute_square_occupancy(self, warped_frame: np.ndarray) -> list[list[bool]]:
        """Return 8x8 boolean grid indicating squares that visually contain a piece or occlusion."""
        gray = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2GRAY) if warped_frame.ndim == 3 else warped_frame
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 100)
        sq = config.SQUARE_SIZE

        # Estimate reference light/dark empty square brightness from middle ranks (rows 2..5)
        light_vals, dark_vals = [], []
        for r in range(2, 6):
            for c in range(8):
                patch = gray[r * sq + 30:r * sq + 70, c * sq + 30:c * sq + 70]
                if float(np.std(patch)) < 14.0:
                    (light_vals if (r + c) % 2 == 0 else dark_vals).append(float(np.mean(patch)))
        light_ref = float(np.median(light_vals)) if light_vals else 200.0
        dark_ref = float(np.median(dark_vals)) if dark_vals else 100.0

        # Sample interior [26:74] away from square borders so minor camera drift stays clean
        occ_grid = [[False for _ in range(8)] for _ in range(8)]
        for r in range(8):
            for c in range(8):
                p_g = gray[r * sq + 26:r * sq + 74, c * sq + 26:c * sq + 74]
                p_e = edges[r * sq + 26:r * sq + 74, c * sq + 26:c * sq + 74]
                edge_dens = float(np.mean(p_e > 0))
                std_val = float(np.std(p_g))
                ref = light_ref if (r + c) % 2 == 0 else dark_ref
                color_diff = abs(float(np.mean(p_g)) - ref)
                occ_grid[r][c] = (edge_dens > 0.032) or (std_val > 15.0) or (color_diff > 28.0)
        return occ_grid

    def _refine_warped_checkerboard(self, frame: np.ndarray) -> bool:
        """Refine rough corners using inner empty-rank checkerboard intersections + color parity."""
        if self.H is None or self.H_inv is None:
            return False

        warped = self.warp_frame(frame)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        for y1, y2 in ((160, 500), (200, 600), (180, 520), (150, 560)):
            found, pts = cv2.findChessboardCornersSB(
                gray[y1:y2, :], (7, 3), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if not found or pts is None or len(pts) != 21:
                continue

            g = pts.reshape(3, 7, 2).copy()
            g[:, :, 1] += float(y1)
            if g[0, 0, 1] > g[-1, 0, 1]:
                g = g[::-1, :, :]
            if g[0, 0, 0] > g[0, -1, 0]:
                g = g[:, ::-1, :]

            # Reject detections that skipped a row or column
            row_y = np.mean(g[:, :, 1], axis=1)
            col_x = np.mean(g[:, :, 0], axis=0)
            row_diffs = np.diff(row_y)
            col_diffs = np.diff(col_x)
            if np.min(row_diffs) < 35.0 or (np.max(row_diffs) / np.min(row_diffs)) > 1.35:
                continue
            if np.min(col_diffs) < 35.0 or (np.max(col_diffs) / np.min(col_diffs)) > 1.35:
                continue

            # Determine rank parity strictly from the piece-free interior squares of the detected
            # 3x7 grid itself so pawns outside g (e.g. c6/b6 shadows) can never flip rank parity.
            def _quad_mean(p_tl: np.ndarray, p_tr: np.ndarray, p_br: np.ndarray, p_bl: np.ndarray) -> float:
                cx = float(0.25 * (p_tl[0] + p_tr[0] + p_br[0] + p_bl[0]))
                cy = float(0.25 * (p_tl[1] + p_tr[1] + p_br[1] + p_bl[1]))
                r_box = 10
                x_a, x_b = max(0, int(cx - r_box)), min(gray.shape[1], int(cx + r_box))
                y_a, y_b = max(0, int(cy - r_box)), min(gray.shape[0], int(cy + r_box))
                if x_b <= x_a or y_b <= y_a:
                    return 0.0
                return float(np.mean(gray[y_a:y_b, x_a:x_b]))

            even_rank_above_vals = [
                _quad_mean(g[0, c], g[0, c + 1], g[1, c + 1], g[1, c]) for c in range(0, 6, 2)
            ] + [
                _quad_mean(g[1, c], g[1, c + 1], g[2, c + 1], g[2, c]) for c in range(1, 6, 2)
            ]
            odd_rank_above_vals = [
                _quad_mean(g[0, c], g[0, c + 1], g[1, c + 1], g[1, c]) for c in range(1, 6, 2)
            ] + [
                _quad_mean(g[1, c], g[1, c + 1], g[2, c + 1], g[2, c]) for c in range(0, 6, 2)
            ]
            # For mid_y == 400 (r=3 above g[1], r=4 below), ir=0 even cols (b-file) are LIGHT and
            # ir=0 odd cols (c-file) are DARK -> even_rank_above_vals > odd_rank_above_vals.
            even_rank_above = float(np.median(even_rank_above_vals)) > float(np.median(odd_rank_above_vals))

            mid_y = float(row_y[1])
            candidate_mids = [400.0] if even_rank_above else [300.0, 500.0]
            best_mid = min(candidate_mids, key=lambda target: abs(mid_y - target))
            ys_dst = [best_mid - 100.0, best_mid, best_mid + 100.0]
            xs_dst = [100.0 * (c + 1) for c in range(7)]

            src_21 = g.reshape(-1, 2).astype(np.float32)
            dst_21 = np.array([[x, y] for y in ys_dst for x in xs_dst], dtype=np.float32)
            H_delta, _ = cv2.findHomography(src_21, dst_21)
            if H_delta is None:
                continue
            try:
                H_delta_inv = np.linalg.inv(H_delta)
            except np.linalg.LinAlgError:
                continue

            w = float(config.WARP_SIZE)
            canon = np.array([[[0.0, 0.0], [w, 0.0], [w, w], [0.0, w]]], dtype=np.float32)
            raw_corners = cv2.perspectiveTransform(
                cv2.perspectiveTransform(canon, H_delta_inv), self.H_inv
            )[0]

            poly = raw_corners.reshape(-1, 1, 2).astype(np.float32)
            frame_area = float(gray.shape[0] * gray.shape[1])
            if cv2.isContourConvex(poly) and cv2.contourArea(poly) > 0.05 * frame_area:
                self.src_points = raw_corners.astype(np.float32)
                self._compute_homography(save=False)
                return True

        return False

    @staticmethod
    def _fit_grid_line_offsets(
        edge_map: np.ndarray, sq: int, axis: int, radius: int = 22
    ) -> Optional[np.ndarray]:
        """Find median Sobel edge peaks near internal k*sq lines and fit a robust linear offset."""
        coords: list[float] = []
        offsets: list[float] = []
        for k in range(1, 8):
            center = k * sq
            band = (
                edge_map[:, center - radius:center + radius + 1]
                if axis == 0
                else edge_map[center - radius:center + radius + 1, :]
            )
            prof = np.median(band, axis=axis)
            pk = int(np.argmax(prof))
            if float(prof[pk]) > max(15.0, 2.5 * float(np.median(prof))):
                coords.append(float(center))
                offsets.append(float(pk - radius))
        if len(coords) < 5:
            return None
        poly = np.polyfit(coords, offsets, 1)
        inliers = np.abs(np.polyval(poly, coords) - np.array(offsets)) <= 4.0
        if int(np.sum(inliers)) < 4:
            return None
        return np.polyfit(np.array(coords)[inliers], np.array(offsets)[inliers], 1)

    def refine_local_grid(self, frame: np.ndarray) -> bool:
        """Snap minor midgame LK drift back to internal Sobel grid lines without full empty ranks."""
        if self.H is None or self.H_inv is None or self.src_points is None:
            return False

        warped = self.warp_frame(frame)
        old_score = self.compute_grid_alignment_score(warped)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        sq = config.SQUARE_SIZE

        px = self._fit_grid_line_offsets(gx, sq, axis=0)
        py = self._fit_grid_line_offsets(gy, sq, axis=1)
        if px is None or py is None:
            return False

        w = float(config.WARP_SIZE)
        x0, x8 = float(np.polyval(px, 0.0)), w + float(np.polyval(px, w))
        y0, y8 = float(np.polyval(py, 0.0)), w + float(np.polyval(py, w))
        # Constrain local drift snap well below half a square so rank/file jumps cannot happen
        if max(abs(x0), abs(x8 - w), abs(y0), abs(y8 - w)) > 35.0:
            return False
        if not (0.93 <= ((x8 - x0) / w) <= 1.07 and 0.93 <= ((y8 - y0) / w) <= 1.07):
            return False

        canon = np.array([[[x0, y0], [x8, y0], [x8, y8], [x0, y8]]], dtype=np.float32)
        new_corners = cv2.perspectiveTransform(canon, self.H_inv)[0]
        fh, fw = frame.shape[:2]
        out_of_bounds = (
            np.any(new_corners[:, 0] < -5.0)
            or np.any(new_corners[:, 0] > fw + 5.0)
            or np.any(new_corners[:, 1] < -5.0)
            or np.any(new_corners[:, 1] > fh + 5.0)
        )
        poly = new_corners.reshape(-1, 1, 2).astype(np.float32)
        if out_of_bounds or not cv2.isContourConvex(poly):
            return False

        backup = self.src_points.copy()
        self.src_points = new_corners.astype(np.float32)
        self._compute_homography(save=False)
        new_warped = self.warp_frame(frame)
        new_score = self.compute_grid_alignment_score(new_warped)

        # Verify checkerboard color parity in middle ranks (light squares brighter than dark)
        new_gray = cv2.cvtColor(new_warped, cv2.COLOR_BGR2GRAY)
        lv = [
            float(np.mean(new_gray[r * sq + 30:r * sq + 70, c * sq + 30:c * sq + 70]))
            for r in range(2, 6)
            for c in range(8)
            if (r + c) % 2 == 0
        ]
        dv = [
            float(np.mean(new_gray[r * sq + 30:r * sq + 70, c * sq + 30:c * sq + 70]))
            for r in range(2, 6)
            for c in range(8)
            if (r + c) % 2 == 1
        ]
        parity_ok = bool(lv and dv and (float(np.median(lv)) > float(np.median(dv)) + 20.0))

        if not parity_ok or new_score <= max(12.0, old_score * 1.03):
            self.src_points = backup
            self._compute_homography(save=False)
            return False
        return True

    def auto_detect_corners(self, frame: np.ndarray, save: bool = True) -> bool:
        """Automatically detect board corners via YOLOv8-pose, SB grid, or Canny contour fallback."""
        # Stage 0: Learned 4-keypoint YOLOv8-pose corner detector (works on populated boards)
        pose_corners = self._try_yolo_pose_corners(frame)
        if pose_corners is not None:
            # Preserve exact [a8, h8, h1, a1] keypoint ordering predicted by the pose model
            self.src_points = pose_corners.astype(np.float32)
            self.board_rotation = 0
            self._compute_homography(save=False)
            self._refine_warped_checkerboard(frame)
            if save and self.calibration_file:
                self.save_calibration(self.calibration_file)
            return True

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        frame_area = float(gray.shape[0] * gray.shape[1])

        # Stage 1: Exact internal checkerboard detection (works well on empty/sparse boards)
        sb_corners = self._try_chessboard_sb_corners(gray)
        if sb_corners is not None:
            self.src_points = self.order_points(sb_corners)
            self._compute_homography(save=save)
            return True

        # Stage 2: Canny edge + morphological dilation + 4-vertex convex polygon contour
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.15 * frame_area:
                break
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(4, 2).astype(np.float32)
                pts = self.order_points(pts)
                pts = self._refine_corners_subpix(frame, pts)
                self.src_points = self.order_points(pts)
                self._compute_homography(save=False)
                self._refine_warped_checkerboard(frame)
                if save and self.calibration_file:
                    self.save_calibration(self.calibration_file)
                return True

        return False

    def reanchor_with_pose(self, frame: np.ndarray, min_drift_px: float = 20.0) -> bool:
        """Re-anchor corners via YOLOv8-pose only if drift is real, in-bounds, and SB-verified."""
        pose_corners = self._try_yolo_pose_corners(frame)
        if pose_corners is None:
            return False

        h, w = frame.shape[:2]
        if (
            np.any(pose_corners[:, 0] < -5.0)
            or np.any(pose_corners[:, 0] > w + 5.0)
            or np.any(pose_corners[:, 1] < -5.0)
            or np.any(pose_corners[:, 1] > h + 5.0)
        ):
            return False

        # Reject partial/hand-occluded pose boxes that shrink or inflate far from calibrated area
        ref_area = self._initial_area
        if ref_area is None and self.src_points is not None:
            ref_area = float(cv2.contourArea(self.src_points.reshape(-1, 1, 2)))
        if ref_area is not None and ref_area > 1.0:
            new_area = float(cv2.contourArea(pose_corners.reshape(-1, 1, 2)))
            if not (0.70 <= (new_area / ref_area) <= 1.35):
                return False
        if self.src_points is not None:
            dist = float(np.mean(np.linalg.norm(pose_corners - self.src_points, axis=1)))
            if dist < min_drift_px:
                return False

        backup_pts = self.src_points.copy() if self.src_points is not None else None
        old_score = (
            self.compute_grid_alignment_score(self.warp_frame(frame))
            if backup_pts is not None
            else 0.0
        )
        # Preserve well-aligned tracked corners (refined locally via Sobel); only invoke pose
        # re-anchoring when alignment actually breaks down (< 10.0) so rank-1 cuts aren't introduced.
        if backup_pts is not None and old_score >= 10.0:
            return False
        self.src_points = pose_corners.astype(np.float32)
        self.board_rotation = 0
        self._compute_homography(save=False)
        # Never run local Sobel grid snap on raw pose_corners (which may sit >0.5 square off
        # and snap into a 1-rank/1-file phase error); require full SB(7,3) refinement or severe loss.
        refined = self._refine_warped_checkerboard(frame)
        out_of_bounds = (
            np.any(self.src_points[:, 0] < -5.0)
            or np.any(self.src_points[:, 0] > w + 5.0)
            or np.any(self.src_points[:, 1] < -5.0)
            or np.any(self.src_points[:, 1] > h + 5.0)
        )
        new_warped = self.warp_frame(frame) if not out_of_bounds else None
        new_score = self.compute_grid_alignment_score(new_warped) if new_warped is not None else 0.0
        occ_count = (
            sum(1 for row in self.compute_square_occupancy(new_warped) for cell in row if cell)
            if new_warped is not None
            else 64
        )
        # Reject updates that fall out of bounds, sit under arm occlusion, fail SB refinement
        # without severe prior tracking loss, or degrade existing alignment.
        reject = (
            out_of_bounds
            or occ_count > 40
            or new_score < 12.0
            or (old_score >= 10.0 and new_score < 0.90 * old_score)
            or (not refined and backup_pts is not None and not (old_score < 5.0 and new_score >= 16.0))
        )
        if reject:
            if backup_pts is not None:
                self.src_points = backup_pts
                self._compute_homography(save=False)
            return False

        return True

    def reset_tracking(self) -> None:
        """Reset Lucas-Kanade camera-shake tracking history."""
        self._prev_track_gray = None
        self._prev_track_pts = None
        self._track_frame_counter = 0

    def track_camera_motion(self, frame: np.ndarray) -> bool:
        """Stabilize src_points and H against camera shake/pan via LK optical flow + RANSAC."""
        if self.src_points is None or self.H is None:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self._track_frame_counter += 1

        if (
            self._prev_track_gray is None
            or self._prev_track_pts is None
            or len(self._prev_track_pts) < 25
            or (self._track_frame_counter % 15 == 0)
        ):
            self._prev_track_pts = cv2.goodFeaturesToTrack(
                gray, maxCorners=120, qualityLevel=0.02, minDistance=20, blockSize=7
            )
            self._prev_track_gray = gray
            return False

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_track_gray,
            gray,
            self._prev_track_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            self._prev_track_gray = gray
            self._prev_track_pts = None
            return False

        ok = status.ravel() == 1
        p0 = self._prev_track_pts[ok].reshape(-1, 2)
        p1 = next_pts[ok].reshape(-1, 2)
        if len(p0) < 12:
            self._prev_track_gray = gray
            self._prev_track_pts = None
            return False

        deltas = np.linalg.norm(p1 - p0, axis=1)
        med_shift = float(np.median(deltas))
        # Ignore sub-pixel sensor noise (<0.4px) and abrupt non-camera jumps (>20px)
        if med_shift < 0.4 or med_shift > 20.0:
            self._prev_track_gray = gray
            self._prev_track_pts = p1.reshape(-1, 1, 2)
            return False

        # Use 4-DOF similarity transform (tx, ty, rotation, uniform scale) instead of 8-DOF
        # projective homography so hand/arm outliers can never shrink or skew rank 1 off-board
        M_sim, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5
        )
        if M_sim is None or inliers is None:
            self._prev_track_gray = gray
            self._prev_track_pts = None
            return False

        inlier_count = int(inliers.sum())
        if inlier_count < 16 or (inlier_count / float(len(p0))) < 0.60:
            self._prev_track_gray = gray
            self._prev_track_pts = None
            return False

        # Reject implausible scale jumps (>3% per frame)
        scale = float(np.hypot(M_sim[0, 0], M_sim[0, 1]))
        if scale < 0.97 or scale > 1.03:
            self._prev_track_gray = gray
            self._prev_track_pts = None
            return False

        new_src = cv2.transform(
            self.src_points.reshape(1, 4, 2).astype(np.float32), M_sim
        ).reshape(4, 2)

        poly = new_src.reshape(-1, 1, 2)
        frame_area = float(gray.shape[0] * gray.shape[1])
        if cv2.isContourConvex(poly) and cv2.contourArea(poly) > 0.05 * frame_area:
            self.src_points = new_src.astype(np.float32)
            self._compute_homography(save=False)
            self._prev_track_gray = gray
            self._prev_track_pts = p1.reshape(-1, 1, 2)
            return True

        self._prev_track_gray = gray
        self._prev_track_pts = None
        return False

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        """Warp raw camera frame into an 800x800 top-down BGR board image."""
        if self.H is None:
            raise RuntimeError("Homography is not calibrated. Call calibrate_interactive or auto_detect_corners first.")
        return cv2.warpPerspective(frame, self.H, (config.WARP_SIZE, config.WARP_SIZE))

    def project_point(self, u: float, v: float) -> tuple[float, float]:
        """Project a single raw image point (u, v) into warped 800x800 coordinates (x', y')."""
        if self.H is None:
            raise RuntimeError("Homography is not calibrated.")
        pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(pt, self.H)
        return float(projected[0, 0, 0]), float(projected[0, 0, 1])

    def unproject_point(self, x_prime: float, y_prime: float) -> tuple[float, float]:
        """Project a warped coordinate (x', y') back into raw camera image space (u, v)."""
        if self.H_inv is None:
            raise RuntimeError("Inverse homography is not available.")
        pt = np.array([[[float(x_prime), float(y_prime)]]], dtype=np.float32)
        unprojected = cv2.perspectiveTransform(pt, self.H_inv)
        return float(unprojected[0, 0, 0]), float(unprojected[0, 0, 1])

    def warped_point_to_square(
        self, x_prime: float, y_prime: float
    ) -> Optional[tuple[int, int, float, float]]:
        """Map warped (x', y') to (row, col, dx_border, dy_border) or None if off-board."""
        if (
            x_prime < 0.0
            or x_prime >= float(config.WARP_SIZE)
            or y_prime < 0.0
            or y_prime >= float(config.WARP_SIZE)
        ):
            return None

        sq = float(config.SQUARE_SIZE)
        col = min(7, max(0, int(x_prime // sq)))
        row = min(7, max(0, int(y_prime // sq)))

        rem_x = x_prime % sq
        rem_y = y_prime % sq
        dx_border = float(min(rem_x, sq - rem_x))
        dy_border = float(min(rem_y, sq - rem_y))

        return row, col, dx_border, dy_border
