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
        self.is_moving: bool = False
        self._last_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clear motion history (e.g. after board reset or recalibration)."""
        self.prev_gray = None
        self.last_confirmed_gray = None
        self.baseline_sharpness = None
        self.stable_frame_count = 0
        self.is_moving = False
        self._last_gray = None

    def mark_board_confirmed(self) -> None:
        """Anchor the current quiescent grayscale frame as the clean reference board."""
        if self._last_gray is not None:
            self.last_confirmed_gray = self._last_gray.copy()

    def reproject_prev_gray(self, prev_warped_with_new_h: np.ndarray) -> None:
        """Re-anchor prev_gray when homography updates so camera panning causes zero flow."""
        sz = config.MOTION_DOWNSCALE_SIZE
        resized = cv2.resize(prev_warped_with_new_h, (sz, sz), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        self.prev_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.last_confirmed_gray is not None:
            self.last_confirmed_gray = self.prev_gray.copy()

    def _detect_static_hand_occlusion(self, curr_gray: np.ndarray) -> bool:
        """Detect a motionless hand/arm resting over the board via border-connected diff blobs."""
        if self.last_confirmed_gray is None:
            return False

        diff_ref = cv2.absdiff(curr_gray, self.last_confirmed_gray)
        _, mask = cv2.threshold(diff_ref, 28, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        h, w = curr_gray.shape
        area_thresh = config.STATIC_OCCLUSION_BLOB_RATIO * float(h * w)

        for label_idx in range(1, num_labels):
            x, y, bw, bh, area = stats[label_idx]
            touches_border = (x <= 2) or (y <= 2) or (x + bw >= w - 2) or (y + bh >= h - 2)
            if area >= area_thresh and touches_border:
                return True
        return False

    def _build_flow_vis(
        self, mag: np.ndarray, ang: np.ndarray, target_shape: tuple[int, int]
    ) -> np.ndarray:
        """Render Farneback flow vectors into an HSV->BGR heatmap matching target (H, W)."""
        hsv = np.zeros((mag.shape[0], mag.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        # Scale magnitude consistently so quiet frames stay dark and fast hands glow brightly
        scaled_mag = np.clip(mag * 18.0, 0.0, 255.0).astype(np.uint8)
        hsv[..., 2] = scaled_mag
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        target_h, target_w = target_shape
        if bgr.shape[0] != target_h or bgr.shape[1] != target_w:
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return bgr

    def update(self, warped_frame: np.ndarray) -> dict:
        """Evaluate whether the current warped board frame is quiescent and occlusion-free."""
        sz = config.MOTION_DOWNSCALE_SIZE
        resized = cv2.resize(warped_frame, (sz, sz), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        curr_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self._last_gray = curr_gray

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.baseline_sharpness = float(cv2.Laplacian(curr_gray, cv2.CV_64F).var())
            return {
                "is_stable": False,
                "flow_mag": 0.0,
                "diff_mag": 0.0,
                "max_patch_flow": 0.0,
                "static_occlusion": False,
                "is_blurred": False,
                "flow_vis": np.zeros_like(warped_frame),
            }

        # 1. Frame differencing
        diff = cv2.absdiff(curr_gray, self.prev_gray)
        diff_mag = float(np.mean(diff))

        # 2. Farneback dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            curr_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        flow_mag = float(np.mean(mag))
        max_patch_flow = float(np.percentile(mag, 98))

        # 3. Stationary hand / large border-connected occlusion check
        static_occlusion = self._detect_static_hand_occlusion(curr_gray)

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
        flow_vis = self._build_flow_vis(mag, ang, (warped_frame.shape[0], warped_frame.shape[1]))

        return {
            "is_stable": not self.is_moving,
            "flow_mag": flow_mag,
            "diff_mag": diff_mag,
            "max_patch_flow": max_patch_flow,
            "static_occlusion": static_occlusion,
            "is_blurred": is_blurred,
            "flow_vis": flow_vis,
        }
