"""Quantitative evaluation harness for the Blitz Chess CV & Anomaly pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

import chess
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from modules.detector import ChessPieceDetector
from modules.engine_wrapper import ChessEngineWrapper
from modules.homography import BoardHomography
from modules.motion_gate import MotionGate
from modules.state_validator import ChessStateValidator


_FEN_TO_CLASS_ID = {v: k for k, v in config.CLASS_ID_TO_FEN.items()}


def _render_synthetic_board_frame(
    board: chess.Board,
    H_inv: np.ndarray,
    frame_size: tuple[int, int] = (720, 1280),
    hand_rect: Optional[tuple[int, int, int, int]] = None,
    blur_ksize: int = 0,
    rng: Optional[random.Random] = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render an angled synthetic board frame + ground-truth raw detections."""
    w_sz = config.WARP_SIZE
    sq_sz = config.SQUARE_SIZE
    warped = np.zeros((w_sz, w_sz, 3), dtype=np.uint8)

    for r in range(8):
        for c in range(8):
            x1, y1 = c * sq_sz, r * sq_sz
            col = (210, 228, 242) if (r + c) % 2 == 0 else (95, 130, 170)
            cv2.rectangle(warped, (x1, y1), (x1 + sq_sz, y1 + sq_sz), col, -1)

    detections: list[dict[str, Any]] = []
    for sq, piece in board.piece_map().items():
        r = 7 - chess.square_rank(sq)
        c = chess.square_file(sq)
        cx = c * sq_sz + sq_sz * 0.5
        cy = r * sq_sz + sq_sz * 0.5

        sym = piece.symbol()
        fill = (245, 245, 245) if sym.isupper() else (35, 35, 40)
        edge = (30, 30, 30) if sym.isupper() else (210, 200, 180)
        cv2.circle(warped, (int(cx), int(cy)), 28, fill, -1)
        cv2.circle(warped, (int(cx), int(cy)), 28, edge, 2)

        # Map warped base back to raw angled camera frame to build realistic raw bbox
        pt = np.array([[[cx, cy]]], dtype=np.float32)
        raw_pt = cv2.perspectiveTransform(pt, H_inv)[0, 0]
        u, v = float(raw_pt[0]), float(raw_pt[1])
        # Simulated tall vs short piece bbox around base anchor (u, v = y1 + 0.80 * h)
        box_w = 42.0
        box_h = 74.0 if sym.upper() in ("K", "Q") else (62.0 if sym.upper() in ("R", "B", "N") else 48.0)
        x1 = u - 0.5 * box_w
        y2 = v + 0.20 * box_h
        y1 = y2 - box_h
        x2 = u + 0.5 * box_w

        conf = 0.92 if rng is None else rng.uniform(0.72, 0.97)
        detections.append(
            {"bbox": (x1, y1, x2, y2), "cls_id": _FEN_TO_CLASS_ID[sym], "conf": conf}
        )

    if hand_rect is not None:
        hx1, hy1, hx2, hy2 = hand_rect
        cv2.rectangle(warped, (hx1, hy1), (hx2, hy2), (145, 175, 215), -1)

    fh, fw = frame_size
    raw_frame = np.full((fh, fw, 3), (45, 48, 52), dtype=np.uint8)
    warped_back = cv2.warpPerspective(warped, H_inv, (fw, fh))
    mask = cv2.warpPerspective(np.ones((w_sz, w_sz), dtype=np.uint8) * 255, H_inv, (fw, fh))
    raw_frame[mask > 0] = warped_back[mask > 0]

    if blur_ksize >= 3:
        raw_frame = cv2.GaussianBlur(raw_frame, (blur_ksize, blur_ksize), 0)

    return raw_frame, detections


def _build_angled_homography() -> BoardHomography:
    """Create a realistic trapezoid perspective homography on a 1280x720 canvas."""
    homography = BoardHomography(calibration_file="")
    src = np.array(
        [[300.0, 90.0], [980.0, 90.0], [1140.0, 660.0], [140.0, 660.0]],
        dtype=np.float32,
    )
    homography.set_manual_corners(src, save=False)
    return homography


def run_synthetic_benchmark(seed: int = 42) -> dict[str, float]:
    """Run an end-to-end synthetic blitz game + occlusion + anomaly benchmark."""
    rng = random.Random(seed)
    homography = _build_angled_homography()
    assert homography.H_inv is not None

    motion_gate = MotionGate()
    detector = ChessPieceDetector(use_mock=True)
    validator = ChessStateValidator()
    engine = ChessEngineWrapper()

    # 14-ply real blitz sequence covering openings, captures, check, and castling
    uci_moves = [
        "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4",
        "g8f6", "e1g1", "f8e7", "d2d4", "e5d4", "f3d4", "c6d4",
    ]

    def _stabilize_and_step(board: chess.Board, custom_dets: Optional[list[dict[str, Any]]] = None,
                            hand_rect: Optional[tuple[int, int, int, int]] = None,
                            blur_ksize: int = 0) -> tuple[dict[str, Any], float]:
        state_info = {}
        t_start = time.perf_counter()
        # Run cooldown + consensus frames (COOLDOWN_FRAMES + CONSENSUS_BUFFER_SIZE)
        total_frames = config.COOLDOWN_FRAMES + config.CONSENSUS_BUFFER_SIZE + 1
        for f_idx in range(total_frames):
            frame, dets = _render_synthetic_board_frame(
                board, homography.H_inv, hand_rect=hand_rect, blur_ksize=blur_ksize, rng=rng
            )
            if custom_dets is not None:
                dets = custom_dets
            elif f_idx == config.COOLDOWN_FRAMES + 1 and hand_rect is None:
                # Inject realistic single-frame YOLO dropout on one random piece to test consensus!
                if len(dets) > 5:
                    dets = dets[:-1]

            warped = homography.warp_frame(frame)
            motion_info = motion_gate.update(warped)
            if motion_info["is_stable"]:
                detector.set_mock_detections(dets)
                det_info = detector.detect_and_map(frame, homography)
                state_info = validator.update_state(
                    det_info["grid"],
                    det_info["physical_anomalies"],
                    is_stable=True,
                    conf_grid=det_info["conf_grid"],
                    square_candidates=det_info["square_candidates"],
                )
                if state_info["status"] in ("VALID / READY", "MOVE ACCEPTED"):
                    motion_gate.mark_board_confirmed()
            else:
                state_info = validator.update_state([], [], is_stable=False)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return state_info, elapsed_ms

    # Warm up initial starting board
    sim_board = chess.Board()
    _stabilize_and_step(sim_board)

    legal_total = 0
    legal_correct = 0
    occlusion_frames = 0
    occlusion_false_triggers = 0
    latencies_ms: list[float] = []

    for uci in uci_moves:
        # 1. Simulate 5 frames of sweeping hand across the board + blur
        for sweep_idx in range(5):
            hx1 = 650 - sweep_idx * 110
            hand_box = (max(0, hx1), 220, min(800, hx1 + 170), 799)
            frame, dets = _render_synthetic_board_frame(
                sim_board, homography.H_inv, hand_rect=hand_box, blur_ksize=5, rng=rng
            )
            warped = homography.warp_frame(frame)
            motion_info = motion_gate.update(warped)
            occlusion_frames += 1
            if motion_info["is_stable"]:
                detector.set_mock_detections(dets)
                det_info = detector.detect_and_map(frame, homography)
                st = validator.update_state(det_info["grid"], det_info["physical_anomalies"], True)
                if st["status"] in ("MOVE ACCEPTED", "ILLEGAL MOVE DETECTED"):
                    occlusion_false_triggers += 1
            else:
                validator.update_state([], [], is_stable=False)

        # 2. Simulate stationary hand resting motionless for 3 frames
        for _ in range(3):
            frame, dets = _render_synthetic_board_frame(
                sim_board, homography.H_inv, hand_rect=(260, 320, 490, 799), rng=rng
            )
            warped = homography.warp_frame(frame)
            motion_info = motion_gate.update(warped)
            occlusion_frames += 1
            if motion_info["is_stable"]:
                occlusion_false_triggers += 1
            else:
                validator.update_state([], [], is_stable=False)

        # 3. Hand leaves and new legal board state settles
        sim_board.push(chess.Move.from_uci(uci))
        t_hand_left = time.perf_counter()
        state_info, _ = _stabilize_and_step(sim_board)
        best_mv, _ = engine.get_recommendation(validator.board.fen())
        total_latency_ms = (time.perf_counter() - t_hand_left) * 1000.0
        latencies_ms.append(total_latency_ms)

        legal_total += 1
        if validator.board.board_fen() == sim_board.board_fen() and best_mv is not None:
            legal_correct += 1

    # 4. Injected Anomaly Suite
    anomalies_total = 0
    anomalies_caught = 0

    # Anomaly A: Straddling piece (e2 shifted right onto e2/f2 boundary)
    anomalies_total += 1
    _, base_dets = _render_synthetic_board_frame(sim_board, homography.H_inv, rng=rng)
    straddle_pt = homography.unproject_point(497.0, 550.0)  # 3px from e/f border at x=500
    base_dets.append(
        {
            "bbox": (straddle_pt[0] - 20, straddle_pt[1] - 40, straddle_pt[0] + 20, straddle_pt[1] + 10),
            "cls_id": _FEN_TO_CLASS_ID["P"],
            "conf": 0.90,
        }
    )
    st_a, _ = _stabilize_and_step(sim_board, custom_dets=base_dets)
    if st_a.get("status") == "PHYSICAL ANOMALY":
        anomalies_caught += 1

    # Anomaly B: Knocked-over Queen (width/height > 1.35)
    anomalies_total += 1
    _, ko_dets = _render_synthetic_board_frame(sim_board, homography.H_inv, rng=rng)
    ko_pt = homography.unproject_point(350.0, 450.0)
    ko_dets.append(
        {
            "bbox": (ko_pt[0] - 42, ko_pt[1] - 20, ko_pt[0] + 42, ko_pt[1] + 20),  # AR = 2.1
            "cls_id": _FEN_TO_CLASS_ID["Q"],
            "conf": 0.91,
        }
    )
    st_b, _ = _stabilize_and_step(sim_board, custom_dets=ko_dets)
    if st_b.get("status") == "PHYSICAL ANOMALY":
        anomalies_caught += 1

    # Anomaly C: Illegal move (White pawn jumps from a2 to a5)
    anomalies_total += 1
    illegal_board = sim_board.copy()
    illegal_board.remove_piece_at(chess.A2)
    illegal_board.set_piece_at(chess.A5, chess.Piece(chess.PAWN, chess.WHITE))
    st_c, _ = _stabilize_and_step(illegal_board)
    if st_c.get("status") == "ILLEGAL MOVE DETECTED":
        anomalies_caught += 1

    # Anomaly D: Out-of-turn move (Black moves on White's turn)
    anomalies_total += 1
    oot_board = sim_board.copy()
    oot_board.remove_piece_at(chess.H7)
    oot_board.set_piece_at(chess.H6, chess.Piece(chess.PAWN, chess.BLACK))
    st_d, _ = _stabilize_and_step(oot_board)
    if st_d.get("status") == "ILLEGAL MOVE DETECTED":
        anomalies_caught += 1

    engine.close()

    fen_acc = 100.0 * legal_correct / max(1, legal_total)
    false_trig = 100.0 * occlusion_false_triggers / max(1, occlusion_frames)
    anom_rate = 100.0 * anomalies_caught / max(1, anomalies_total)
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    return {
        "legal_move_fen_accuracy_pct": fen_acc,
        "hand_occlusion_false_trigger_pct": false_trig,
        "anomaly_catch_rate_pct": anom_rate,
        "mean_engine_response_latency_ms": mean_lat,
        "legal_moves_evaluated": float(legal_total),
        "occlusion_frames_evaluated": float(occlusion_frames),
        "anomalies_evaluated": float(anomalies_total),
    }


def evaluate_video(video_path: Path, gt_path: Path, weights_path: str) -> dict[str, float]:
    """Evaluate real recorded video paired with JSON frame-level ground truth."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    homography = BoardHomography(config.CALIBRATION_FILE)
    if "corners" in gt:
        homography.set_manual_corners(np.array(gt["corners"], dtype=np.float32), save=False)
    elif homography.H is None:
        raise RuntimeError("Homography not calibrated; include 'corners' in ground-truth JSON.")

    motion_gate = MotionGate()
    detector = ChessPieceDetector(weights_path=weights_path)
    validator = ChessStateValidator(gt.get("starting_fen", chess.STARTING_FEN))
    engine = ChessEngineWrapper()

    expected_fens: dict[int, str] = {int(k): v for k, v in gt.get("expected_board_fens", {}).items()}
    occlusion_set: set[int] = set(gt.get("occlusion_frames", []))
    anomaly_frames: dict[int, str] = {int(k): v for k, v in gt.get("anomaly_frames", {}).items()}

    legal_checked = 0
    legal_hits = 0
    occ_false = 0
    anom_hits = 0
    latencies: list[float] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            warped = homography.warp_frame(frame)
            motion_info = motion_gate.update(warped)
            if motion_info["is_stable"]:
                t0 = time.perf_counter()
                det_info = detector.detect_and_map(frame, homography)
                st = validator.update_state(
                    det_info["grid"],
                    det_info["physical_anomalies"],
                    is_stable=True,
                    conf_grid=det_info["conf_grid"],
                    square_candidates=det_info["square_candidates"],
                )
                if st["status"] in ("VALID / READY", "MOVE ACCEPTED"):
                    motion_gate.mark_board_confirmed()
                    engine.get_recommendation(st["fen"])
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                if frame_idx in occlusion_set and st["status"] in ("MOVE ACCEPTED", "ILLEGAL MOVE DETECTED"):
                    occ_false += 1
            else:
                st = validator.update_state([], [], is_stable=False)

            if frame_idx in expected_fens:
                legal_checked += 1
                if validator.board.board_fen() == expected_fens[frame_idx]:
                    legal_hits += 1
            if frame_idx in anomaly_frames and st["status"] in ("PHYSICAL ANOMALY", "ILLEGAL MOVE DETECTED"):
                anom_hits += 1
            frame_idx += 1
    finally:
        cap.release()
        engine.close()

    return {
        "legal_move_fen_accuracy_pct": 100.0 * legal_hits / max(1, legal_checked),
        "hand_occlusion_false_trigger_pct": 100.0 * occ_false / max(1, len(occlusion_set)),
        "anomaly_catch_rate_pct": 100.0 * anom_hits / max(1, len(anomaly_frames)),
        "mean_engine_response_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Blitz Chess CV Pipeline metrics.")
    parser.add_argument("--video", type=str, default=None, help="Optional path to test video clip.")
    parser.add_argument("--ground-truth", type=str, default=None, help="Path to ground-truth JSON.")
    parser.add_argument("--weights", type=str, default=config.YOLO_WEIGHTS_PATH, help="YOLO weights.")
    parser.add_argument("--synthetic", action="store_true", help="Run built-in synthetic benchmark.")
    args = parser.parse_args()

    if args.video and args.ground_truth:
        results = evaluate_video(Path(args.video), Path(args.ground_truth), args.weights)
        mode = f"Video Evaluation ({args.video})"
    else:
        results = run_synthetic_benchmark()
        mode = "End-to-End Synthetic Blitz Benchmark"

    print(f"\n=== {mode} ===")
    print(f"{'Metric':<42} | {'Measured':<12} | {'Target'}")
    print("-" * 74)
    print(f"{'Legal Blitz Move FEN Accuracy (%)':<42} | {results['legal_move_fen_accuracy_pct']:>10.2f}% | >= 90.0%")
    print(f"{'Hand Occlusion False-Trigger Rate (%)':<42} | {results['hand_occlusion_false_trigger_pct']:>10.2f}% | 0.0%")
    print(f"{'Anomaly Catch Rate (%)':<42} | {results['anomaly_catch_rate_pct']:>10.2f}% | 100.0%")
    print(f"{'Mean Engine Response Latency (ms)':<42} | {results['mean_engine_response_latency_ms']:>9.1f}ms | < 1000.0ms")


if __name__ == "__main__":
    main()
