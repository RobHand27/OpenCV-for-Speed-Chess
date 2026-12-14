"""Farneback dense optical flow, frame differencing, and hand occlusion gate."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import config


class MotionGate:
    """Detects active player hands, fast piece motion, stationary occlusions, and blur."""

    def __init__(self) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.last_confirmed_gray: Optional[np.ndarray] = None
        self.baseline_sharpness: Optional[float] = None
        self.stable_frame_count: int = 0
        self._quiet_static_occ_frames: int = 0
        self.is_moving: bool = False
        self._last_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear motion history (e.g. after board reset or recalibration)."""
        self.prev_gray = None
        self.last_confirmed_gray = None
        self.baseline_sharpness = None
        self.stable_frame_count = 0
        self._quiet_static_occ_frames = 0
        self.is_moving = False
        self._last_gray = None

    @staticmethod
    def _to_downscaled_gray(frame_or_warped: np.ndarray) -> np.ndarray:
        sz = config.MOTION_DOWNSCALE_SIZE
        resized = cv2.resize(frame_or_warped, (sz, sz), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def mark_board_confirmed(
        self,
        raw_frame: Optional[np.ndarray] = None,
        warped_frame: Optional[np.ndarray] = None,
    ) -> None:
        """Anchor the current quiescent grayscale frame as the clean reference board."""
        _ = raw_frame
        if warped_frame is not None:
            self.last_confirmed_gray = self._to_downscaled_gray(warped_frame)
        elif self._last_gray is not None:
            self.last_confirmed_gray = self._last_gray.copy()

    def reproject_prev_gray(self, prev_warped_with_new_h: np.ndarray) -> None:
        """Re-anchor prev_gray when homography updates so camera panning causes zero flow."""
        self.prev_gray = self._to_downscaled_gray(prev_warped_with_new_h)

    def compute_square_change_map(
        self, curr_gray: np.ndarray
    ) -> tuple[Optional[list[list[bool]]], float]:
        """Compare 8x8 interior patches against clean reference after global brightness normalization."""
        ref = self.last_confirmed_gray
        if ref is None or ref.shape != curr_gray.shape:
            return None, 0.0

        sz = curr_gray.shape[0]
        sq = sz // 8
        margin = max(2, sq // 5)
        if sq <= 2 * margin:
            return None, 0.0

        ref_means = np.zeros((8, 8), dtype=np.float32)
        cur_means = np.zeros((8, 8), dtype=np.float32)
        ref_stds = np.zeros((8, 8), dtype=np.float32)
        cur_stds = np.zeros((8, 8), dtype=np.float32)

        for r in range(8):
            y1, y2 = r * sq + margin, (r + 1) * sq - margin
            for c in range(8):
                x1, x2 = c * sq + margin, (c + 1) * sq - margin
                rp = ref[y1:y2, x1:x2]
                cp = curr_gray[y1:y2, x1:x2]
                ref_means[r, c] = float(np.mean(rp))
                cur_means[r, c] = float(np.mean(cp))
                ref_stds[r, c] = float(np.std(rp))
                cur_stds[r, c] = float(np.std(cp))

        bias = float(np.median(cur_means - ref_means))
        scores = np.abs((cur_means - bias) - ref_means) + np.abs(cur_stds - ref_stds)
        med = float(np.median(scores))
        max_sc = float(np.max(scores))

        # Ignore map if global exposure/viewpoint shifted sharply vs the stored reference
        if med >= 16.0:
            return None, max_sc

        thresh = max(12.0, 2.5 * med)
        changed = [[bool(scores[r, c] > thresh) for c in range(8)] for r in range(8)]
        return changed, max_sc

    def _detect_static_hand_occlusion(self, curr_gray: np.ndarray) -> bool:
        """Detect a motionless hand/arm resting over the board via border-connected diff blobs."""
        if self.last_confirmed_gray is None or self.last_confirmed_gray.shape != curr_gray.shape:
            return False

        # Remove uniform global exposure drift before checking localized border-touching blobs
        signed = curr_gray.astype(np.int16) - self.last_confirmed_gray.astype(np.int16)
        bias = int(np.median(signed))
        if abs(bias) > 2:
            corrected = np.clip(curr_gray.astype(np.int16) - bias, 0, 255).astype(np.uint8)
        else:
            corrected = curr_gray
        diff_ref = cv2.absdiff(corrected, self.last_confirmed_gray)
        _, mask = cv2.threshold(diff_ref, 28, 255, cv2.THRESH_BINARY)
        h, w = curr_gray.shape
        open_k = max(3, int(round(5.0 * h / 200.0)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        area_thresh = config.STATIC_OCCLUSION_BLOB_RATIO * float(h * w)

        for label_idx in range(1, num_labels):
            x, y, bw, bh, area = stats[label_idx]
            touches_border = (x <= 2) or (y <= 2) or (x + bw >= w - 2) or (y + bh >= h - 2)
            # Reject full-board unaligned wash (>75% area) as global exposure/viewpoint shift,
            # while catching hands/arms covering 8%..75% of the board edge.
            if area_thresh <= area <= 0.75 * float(h * w) and touches_border:
                return True
        return False

    def _build_flow_vis(self, mag: np.ndarray, ang: np.ndarray) -> np.ndarray:
        """Render Farneback flow vectors into a compact HSV->BGR heatmap at downscaled size."""
        hsv = np.zeros((mag.shape[0], mag.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        # Scale magnitude consistently so quiet frames stay dark and fast hands glow brightly
        scaled_mag = np.clip(mag * 18.0, 0.0, 255.0).astype(np.uint8)
        hsv[..., 2] = scaled_mag
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def update(self, warped_frame: np.ndarray) -> dict:
        """Evaluate whether the current warped board frame is quiescent and occlusion-free."""
        sz = config.MOTION_DOWNSCALE_SIZE
        curr_gray = self._to_downscaled_gray(warped_frame)
        self._last_gray = curr_gray

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.baseline_sharpness = float(cv2.Laplacian(curr_gray, cv2.CV_64F).var())
            return {
                "is_stable": False,
                "is_quiet": False,
                "flow_mag": 0.0,
                "diff_mag": 0.0,
                "max_patch_flow": 0.0,
                "static_occlusion": False,
                "is_blurred": False,
                "square_changed": None,
                "max_sq_diff": 0.0,
                "flow_vis": np.zeros((sz, sz, 3), dtype=np.uint8),
            }

        # 1. Frame differencing
        diff = cv2.absdiff(curr_gray, self.prev_gray)
        diff_mag = float(np.mean(diff))

        # 2. Farneback dense optical flow (normalize magnitude to canonical 400px scale)
        winsize = 11 if sz <= 240 else 15
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=winsize,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        flow_scale = 400.0 / float(max(1, sz))
        mag_norm = mag * flow_scale
        flow_mag = float(np.mean(mag_norm))
        max_patch_flow = float(np.percentile(mag_norm, 98))

        # 3. Stationary hand / large border-connected occlusion check (with anti-deadlock probe)
        raw_static_occ = self._detect_static_hand_occlusion(curr_gray)
        motion_quiet = (
            flow_mag <= config.MOTION_FLOW_THRESHOLD
            and diff_mag <= config.MOTION_DIFF_THRESHOLD
            and max_patch_flow <= config.MOTION_MAX_PATCH_FLOW
        )
        static_occlusion = raw_static_occ
        if raw_static_occ and motion_quiet:
            self._quiet_static_occ_frames += 1
            # Periodically allow a CONSENSUS_BUFFER_SIZE-frame probe so Rule 1b / validator verify
            # clean moved boards after drift while keeping stationary hands gated on frames 1..14.
            probe_span = max(3, config.CONSENSUS_BUFFER_SIZE)
            if self._quiet_static_occ_frames >= 15 and (self._quiet_static_occ_frames % 18) < probe_span:
                static_occlusion = False
        else:
            self._quiet_static_occ_frames = 0

        # 4. Motion blur rejection via Laplacian variance
        sharpness = float(cv2.Laplacian(curr_gray, cv2.CV_64F).var())
        is_blurred = False
        if self.baseline_sharpness is not None and self.baseline_sharpness > 1.0:
            is_blurred = sharpness < (config.MIN_SHARPNESS_RATIO * self.baseline_sharpness)

        motion_active = (
            flow_mag > config.MOTION_FLOW_THRESHOLD
            or diff_mag > config.MOTION_DIFF_THRESHOLD
            or max_patch_flow > config.MOTION_MAX_PATCH_FLOW
            or static_occlusion
            or is_blurred
        )

        if motion_active:
            self.stable_frame_count = 0
            self.is_moving = True
        else:
            self.stable_frame_count += 1
            if self.stable_frame_count >= config.COOLDOWN_FRAMES:
                self.is_moving = False
                # Track slow natural drift in scene sharpness when completely stable
                if self.baseline_sharpness is None:
                    self.baseline_sharpness = sharpness
                else:
                    self.baseline_sharpness = 0.9 * self.baseline_sharpness + 0.1 * sharpness

        self.prev_gray = curr_gray
        flow_vis = self._build_flow_vis(mag_norm, ang)
        square_changed, max_sq_diff = (
            self.compute_square_change_map(curr_gray) if not self.is_moving else (None, 0.0)
        )

        return {
            "is_stable": not self.is_moving,
            "is_quiet": motion_quiet,
            "flow_mag": flow_mag,
            "diff_mag": diff_mag,
            "max_patch_flow": max_patch_flow,
            "static_occlusion": static_occlusion,
            "is_blurred": is_blurred,
            "square_changed": square_changed,
            "max_sq_diff": max_sq_diff,
            "flow_vis": flow_vis,
        }
