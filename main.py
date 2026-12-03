"""Main real-time execution loop for the Blitz Chess CV & Anomaly Engine."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time
from typing import Union

import cv2

import config
from modules.dashboard import DashboardUI
from modules.detector import ChessPieceDetector
from modules.engine_wrapper import ChessEngineWrapper
from modules.homography import BoardHomography
from modules.motion_gate import MotionGate
from modules.state_validator import ChessStateValidator


def _parse_source(source_arg: str) -> Union[int, str]:
    """Convert numeric webcam index string to int, otherwise treat as file/stream path."""
    if source_arg.isdigit():
        return int(source_arg)
    return source_arg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Blitz Chess Computer Vision Tracker & Anomaly Engine"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. '0') or path to recorded .mp4 video.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Force interactive 4-corner manual board calibration on startup.",
    )
    parser.add_argument(
        "--auto-calibrate",
        action="store_true",
        help="Attempt automatic corner detection first before interactive fallback.",
    )
    parser.add_argument(
        "--weights",
        default=config.YOLO_WEIGHTS_PATH,
        help="Path to trained YOLOv8 weights (.pt).",
    )
    parser.add_argument(
        "--stockfish",
        default=config.STOCKFISH_PATH,
        help="Path to Stockfish UCI binary.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with mock detector (useful for testing pipeline/UI without YOLO weights).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headlessly without opening OpenCV display windows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = _parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.source}")

    homography = BoardHomography(config.CALIBRATION_FILE)
    motion_gate = MotionGate()
    detector = ChessPieceDetector(weights_path=args.weights, use_mock=args.mock)
    validator = ChessStateValidator()
    engine = ChessEngineWrapper(stockfish_path=args.stockfish)
    dashboard = DashboardUI()

    window_name = "Blitz Chess CV Tracker & Anomaly Engine"
    screenshots_dir = config.BASE_DIR / "screenshots"

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        engine.close()
        raise RuntimeError("Failed to read initial frame from video source.")

    if args.calibrate or homography.H is None:
        calibrated = False
        has_corner_model = Path(config.CORNER_POSE_WEIGHTS_PATH).exists()
        if (args.auto_calibrate or has_corner_model) and not args.calibrate:
            calibrated = homography.auto_detect_corners(first_frame)
        if not calibrated:
            if args.no_display:
                h, w = first_frame.shape[:2]
                homography.set_manual_corners(
                    [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], save=False
                )
            else:
                homography.calibrate_interactive(first_frame)

    # Initial engine query for starting board
    best_move_uci, eval_str = engine.get_recommendation(validator.board.fen())
    last_det_info: dict = {"raw_detections": []}
    last_state_info: dict = validator._build_state_dict("STABILIZING")

    prev_time = time.perf_counter()
    fps = 0.0
    hand_left_timestamp: float | None = None
    last_reported_latency_ms = engine.last_latency_ms
    frame_counter = 0
    has_corner_pose = Path(config.CORNER_POSE_WEIGHTS_PATH).exists()

    prev_frame: object = None
    try:
        frame = first_frame
        while True:
            now = time.perf_counter()
            dt = max(1e-6, now - prev_time)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_time = now

            h_changed = homography.track_camera_motion(frame)
            if h_changed and prev_frame is not None:
                motion_gate.reproject_prev_gray(homography.warp_frame(prev_frame))  # type: ignore[arg-type]
            frame_counter += 1
            warped_frame = homography.warp_frame(frame)
            motion_info = motion_gate.update(warped_frame)

            # Keep warped grid locked onto checkerboard edges on stable hand-free frames
            if motion_info["is_stable"]:
                if hand_left_timestamp is None:
                    hand_left_timestamp = time.perf_counter()

                grid_score = homography.compute_grid_alignment_score(warped_frame)
                if (grid_score < 18.0 or (frame_counter % 10 == 0)) and homography.refine_local_grid(frame):
                    warped_frame = homography.warp_frame(frame)
                    grid_score = homography.compute_grid_alignment_score(warped_frame)
                    if prev_frame is not None:
                        motion_gate.reproject_prev_gray(homography.warp_frame(prev_frame))  # type: ignore[arg-type]

                visual_occ = homography.compute_square_occupancy(warped_frame)
                occ_count = sum(1 for row in visual_occ for cell in row if cell)
                if (
                    has_corner_pose
                    and occ_count <= 40
                    and grid_score < 8.0
                    and homography.reanchor_with_pose(frame, min_drift_px=15.0)
                ):
                    warped_frame = homography.warp_frame(frame)
                    grid_score = homography.compute_grid_alignment_score(warped_frame)
                    visual_occ = homography.compute_square_occupancy(warped_frame)
                    if prev_frame is not None:
                        motion_gate.reproject_prev_gray(homography.warp_frame(prev_frame))  # type: ignore[arg-type]

                last_det_info = detector.detect_and_map(frame, homography)
                last_state_info = validator.update_state(
                    last_det_info["grid"],
                    last_det_info["physical_anomalies"],
                    is_stable=True,
                    conf_grid=last_det_info.get("conf_grid"),
                    square_candidates=last_det_info.get("square_candidates"),
                    visual_occupancy=visual_occ,
                    grid_score=grid_score,
                )

                if last_state_info["status"] in ("VALID / READY", "MOVE ACCEPTED", "BOARD RESYNCED"):
                    motion_gate.mark_board_confirmed()
                    engine.request_recommendation_async(last_state_info["fen"])
            else:
                hand_left_timestamp = None
                last_state_info = validator.update_state([], [], is_stable=False)
            prev_frame = frame

            best_move_uci, eval_str = engine.poll_recommendation()
            if engine.cached_fen == last_state_info["fen"]:
                last_reported_latency_ms = engine.last_latency_ms

            canvas = dashboard.render(
                raw_frame=frame,
                warped_frame=warped_frame,
                homography=homography,
                motion_info=motion_info,
                det_info=last_det_info,
                state_info=last_state_info,
                best_move_uci=best_move_uci,
                eval_str=eval_str,
                latency_ms=last_reported_latency_ms,
                fps=fps,
                using_stockfish=engine.using_stockfish,
                engine_details=engine.get_details(),
            )

            if not args.no_display:
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    homography.calibrate_interactive(frame)
                    homography.reset_tracking()
                    motion_gate.reset()
                elif key == ord("r"):
                    validator.reset()
                    motion_gate.reset()
                    engine.request_recommendation_async(validator.board.fen())
                elif key == ord("u"):
                    if validator.force_resync():
                        motion_gate.mark_board_confirmed()
                        engine.request_recommendation_async(validator.board.fen())
                elif key == ord("f"):
                    homography.rotate_orientation(90)
                    homography.reset_tracking()
                    motion_gate.reset()
                elif key == ord("s"):
                    screenshots_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_path = screenshots_dir / f"dashboard_{stamp}.png"
                    cv2.imwrite(str(out_path), canvas)
                    print(f"Saved dashboard screenshot to {out_path}")

            ok, frame = cap.read()
            if not ok or frame is None:
                break
    finally:
        cap.release()
        engine.close()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
