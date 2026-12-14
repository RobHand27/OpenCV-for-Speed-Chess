"""Comprehensive unit and integration tests for the Blitz Chess CV pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import chess
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from modules.dashboard import DashboardUI
from modules.detector import AsyncPieceDetector, ChessPieceDetector, normalize_class_name_to_fen
from modules.engine_wrapper import ChessEngineWrapper
from modules.homography import BoardHomography
from modules.motion_gate import MotionGate
from modules.state_validator import ChessStateValidator, _board_to_grid


class TestHomography(unittest.TestCase):
    def test_order_and_project_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = str(Path(tmp) / "cal.json")
            hom = BoardHomography(calibration_file=cal_path)
            pts = np.array([[900, 600], [100, 100], [100, 600], [900, 100]], dtype=np.float32)
            ordered = hom.order_points(pts)
            np.testing.assert_allclose(ordered[0], [100, 100])
            np.testing.assert_allclose(ordered[1], [900, 100])
            np.testing.assert_allclose(ordered[2], [900, 600])
            np.testing.assert_allclose(ordered[3], [100, 600])

            hom.set_manual_corners(pts, save=True)
            self.assertTrue(Path(cal_path).exists())

            x_p, y_p = hom.project_point(500.0, 350.0)
            self.assertAlmostEqual(x_p, 400.0, delta=1.0)
            self.assertAlmostEqual(y_p, 400.0, delta=1.0)

            sq = hom.warped_point_to_square(450.0, 350.0)
            self.assertIsNotNone(sq)
            row, col, dx, dy = sq  # type: ignore[misc]
            self.assertEqual((row, col), (3, 4))  # e5
            self.assertAlmostEqual(dx, 50.0, delta=0.1)
            self.assertAlmostEqual(dy, 50.0, delta=0.1)

            # Reload from JSON cache
            hom2 = BoardHomography(calibration_file=cal_path)
            self.assertIsNotNone(hom2.H)

    def test_camera_shake_tracking(self) -> None:
        import cv2

        hom = BoardHomography(calibration_file="")
        corners = np.array([[100, 80], [540, 80], [540, 400], [100, 400]], dtype=np.float32)
        hom.set_manual_corners(corners, save=False)

        # Build textured static scene and shift it by (+12, -8) px to simulate camera shake
        rng = np.random.default_rng(7)
        base = np.full((480, 640, 3), 80, dtype=np.uint8)
        for _ in range(80):
            x, y = int(rng.integers(20, 620)), int(rng.integers(20, 460))
            cv2.circle(base, (x, y), 6, (220, 220, 220), -1)
        M = np.float32([[1, 0, 12], [0, 1, -8]])
        shifted = cv2.warpAffine(base, M, (640, 480))

        hom.track_camera_motion(base)
        moved = hom.track_camera_motion(shifted)
        self.assertTrue(moved)
        self.assertAlmostEqual(float(hom.src_points[0][0]), 112.0, delta=2.0)  # type: ignore[index]
        self.assertAlmostEqual(float(hom.src_points[0][1]), 72.0, delta=2.0)   # type: ignore[index]


class TestMotionGate(unittest.TestCase):
    def test_cooldown_and_motion_detection(self) -> None:
        gate = MotionGate()
        static_img = np.full((800, 800, 3), 120, dtype=np.uint8)
        # Add checkerboard texture so Laplacian sharpness is well-defined
        for r in range(8):
            for c in range(8):
                if (r + c) % 2 == 0:
                    static_img[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100] = 200

        res0 = gate.update(static_img)
        self.assertFalse(res0["is_stable"])

        # After COOLDOWN_FRAMES static frames, motion gate stabilizes
        for _ in range(config.COOLDOWN_FRAMES):
            res = gate.update(static_img)
        self.assertTrue(res["is_stable"])
        gate.mark_board_confirmed()

        # Moving hand across board must immediately trigger unstable
        hand_img = static_img.copy()
        hand_img[150:480, 200:799] = 40
        res_move = gate.update(hand_img)
        self.assertFalse(res_move["is_stable"])

        # Stationary hand resting on board (identical to previous frame) still caught via static occlusion
        res_still_hand = gate.update(hand_img)
        self.assertFalse(res_still_hand["is_stable"])
        self.assertTrue(res_still_hand["static_occlusion"])


class TestDetectorAndValidator(unittest.TestCase):
    def test_class_name_normalization(self) -> None:
        self.assertEqual(normalize_class_name_to_fen("white-king"), "K")
        self.assertEqual(normalize_class_name_to_fen("black_knight"), "n")
        self.assertEqual(normalize_class_name_to_fen("wP"), "P")
        self.assertEqual(normalize_class_name_to_fen("bq"), "q")
        self.assertIsNone(normalize_class_name_to_fen("board"))

    def test_base_anchor_and_physical_anomalies(self) -> None:
        hom = BoardHomography(calibration_file="")
        hom.set_manual_corners(
            np.array([[0, 0], [800, 0], [800, 800], [0, 800]], dtype=np.float32),
            save=False,
        )
        det = ChessPieceDetector(use_mock=True)

        # Normal upright King on e1 (warped center ~ (450, 750))
        u, v = det.extract_base_anchor((425.0, 650.0, 475.0, 775.0))
        self.assertAlmostEqual(u, 450.0)
        self.assertAlmostEqual(v, 757.5)

        # Knocked-over Queen (AR = 2.0 > 1.35) + straddling piece near x=496 (4px from e/f line)
        det.set_mock_detections(
            [
                {"bbox": (400.0, 430.0, 500.0, 480.0), "cls_id": 4, "conf": 0.9},   # Knocked-over Q
                {"bbox": (476.0, 520.0, 516.0, 570.0), "cls_id": 0, "conf": 0.85},  # Straddling P
            ]
        )
        out = det.detect_and_map(np.zeros((800, 800, 3), dtype=np.uint8), hom)
        self.assertTrue(any("Knocked-over" in a for a in out["physical_anomalies"]))
        self.assertTrue(any("straddling" in a for a in out["physical_anomalies"]))

    def test_state_validator_legal_illegal_and_flicker_tolerance(self) -> None:
        val = ChessStateValidator()
        start_grid = _board_to_grid(chess.Board())

        # Stabilize on starting position
        for _ in range(config.CONSENSUS_BUFFER_SIZE - 1):
            st = val.update_state(start_grid, [], is_stable=True)
            self.assertEqual(st["status"], "STABILIZING")
        st = val.update_state(start_grid, [], is_stable=True)
        self.assertEqual(st["status"], "VALID / READY")

        # Hand moves piece (MotionGate sets is_stable=False and resets buffer)
        st_moving = val.update_state([], [], is_stable=False)
        self.assertEqual(st_moving["status"], "MOVING / HAND OCCLUSION")

        # Play e2e4 with 1-frame dropout of a7 pawn in 1 of 3 frames (consensus filters it!)
        b_e4 = chess.Board()
        b_e4.push_uci("e2e4")
        e4_grid = _board_to_grid(b_e4)
        e4_flicker = [row[:] for row in e4_grid]
        e4_flicker[1][0] = None  # drop a7 pawn for 1 frame

        val.update_state(e4_grid, [], is_stable=True)
        val.update_state(e4_flicker, [], is_stable=True)
        st_e4 = val.update_state(e4_grid, [], is_stable=True)
        self.assertEqual(st_e4["status"], "MOVE ACCEPTED")
        self.assertEqual(st_e4["last_move_uci"], "e2e4")

        # 1-square permanent occlusion tolerance on e7e5 (with a2 pawn missing)
        val.update_state([], [], is_stable=False)
        b_e5 = b_e4.copy()
        b_e5.push_uci("e7e5")
        e5_occluded = _board_to_grid(b_e5)
        e5_occluded[6][0] = None
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st_e5 = val.update_state(e5_occluded, [], is_stable=True)
        self.assertEqual(st_e5["status"], "MOVE ACCEPTED")
        self.assertEqual(st_e5["last_move_uci"], "e7e5")

        # Illegal move detection (e.g., White moves King to e3 illegally)
        val.update_state([], [], is_stable=False)
        b_illegal = b_e5.copy()
        b_illegal.remove_piece_at(chess.E1)
        b_illegal.set_piece_at(chess.E3, chess.Piece(chess.KING, chess.WHITE))
        ill_grid = _board_to_grid(b_illegal)
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st_ill = val.update_state(ill_grid, [], is_stable=True)
        self.assertEqual(st_ill["status"], "ILLEGAL MOVE DETECTED")
        self.assertTrue(len(st_ill["active_anomalies"]) > 0)

        # Restoring legal position clears anomaly
        val.update_state([], [], is_stable=False)
        e5_grid = _board_to_grid(b_e5)
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st_ok = val.update_state(e5_grid, [], is_stable=True)
        self.assertEqual(st_ok["status"], "VALID / READY")
        self.assertEqual(st_ok["active_anomalies"], [])

        # Missed multi-move post-occlusion divergence (skip 4 plies) must auto-resync after RESYNC_STABLE_FRAMES
        val.update_state([], [], is_stable=False)
        b_future = b_e5.copy()
        for uci in ("g1f3", "b8c6", "f1b5", "a7a6"):
            b_future.push_uci(uci)
        future_grid = _board_to_grid(b_future)
        # First CONSENSUS_BUFFER_SIZE frames stabilize; then RESYNC_STABLE_FRAMES - 1 checks flag divergence;
        # on the RESYNC_STABLE_FRAMES-th consensus check, BOARD RESYNCED commits the new board!
        statuses = []
        for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES):
            statuses.append(val.update_state(future_grid, [], is_stable=True)["status"])
        self.assertIn("BOARD RESYNCED", statuses)
        self.assertEqual(val.board.board_fen(), b_future.board_fen())

        # Subsequent legal move after resync (b5a4) must be accepted cleanly
        val.update_state([], [], is_stable=False)
        b_next = val.board.copy()
        b_next.push_uci("b5a4")
        next_grid = _board_to_grid(b_next)
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st_next = val.update_state(next_grid, [], is_stable=True)
        self.assertEqual(st_next["status"], "MOVE ACCEPTED")
        self.assertEqual(st_next["last_move_uci"], "b5a4")

    def test_grid_score_occupancy_and_piece_conservation(self) -> None:
        import cv2

        # 1. Grid alignment score drops sharply when shifted by 30px
        hom = BoardHomography(calibration_file="")
        hom.set_manual_corners(
            np.array([[0, 0], [800, 0], [800, 800], [0, 800]], dtype=np.float32),
            save=False,
        )
        board_img = np.zeros((800, 800, 3), dtype=np.uint8)
        for r in range(8):
            for c in range(8):
                col = (225, 225, 225) if (r + c) % 2 == 0 else (90, 130, 100)
                cv2.rectangle(board_img, (c * 100, r * 100), ((c + 1) * 100, (r + 1) * 100), col, -1)
        # Put dark piece disc on a8 (0, 0) and leave e4 (4, 4) empty, with mild sensor noise
        cv2.circle(board_img, (50, 50), 26, (25, 25, 25), -1)
        rng = np.random.default_rng(1)
        noise = rng.integers(-6, 7, size=board_img.shape, dtype=np.int16)
        board_img = np.clip(board_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        score_aligned = hom.compute_grid_alignment_score(board_img)
        shifted_img = np.roll(board_img, shift=(25, 25), axis=(0, 1))
        score_shifted = hom.compute_grid_alignment_score(shifted_img)
        self.assertGreater(score_aligned, score_shifted * 2.0)

        occ = hom.compute_square_occupancy(board_img)
        self.assertTrue(occ[0][0])   # a8 occupied by dark piece
        self.assertFalse(occ[4][4])  # e4 clean empty square

        # 2. Piece-conservation guard blocks catastrophic resync (>5 dropped pieces)
        val = ChessStateValidator()
        val.update_state([], [], is_stable=False)
        clipped_board = chess.Board("7k/4p3/8/8/4P3/8/8/3K4 w - - 0 1")
        clipped_grid = _board_to_grid(clipped_board)
        for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES + 2):
            st = val.update_state(clipped_grid, [], is_stable=True)
        self.assertNotEqual(st["status"], "BOARD RESYNCED")
        self.assertEqual(val.board.board_fen(), chess.STARTING_BOARD_FEN)

        # 3. Visual occupancy preserves occluded rank-1 pieces during valid multi-move resync
        val2 = ChessStateValidator()
        val2.update_state([], [], is_stable=False)
        b_played = chess.Board()
        for uci in ("e2e4", "c7c6", "d2d4", "d7d5"):
            b_played.push_uci(uci)
        occluded_grid = _board_to_grid(b_played)
        # Simulate rank 1 occluded by arm (all 8 rank-1 squares dropped by YOLO, but marked visually occupied)
        occluded_grid[7] = [None] * 8
        # Also simulate 1 extra missed pawn on b2 while rank 1 is visually occluded
        vis_occ = [[False for _ in range(8)] for _ in range(8)]
        for c in range(8):
            vis_occ[7][c] = True
        # Note: 8 dropped squares in raw obs > 5 -> test preservation when 4 squares are occluded
        occluded_grid_4 = _board_to_grid(b_played)
        for c in (0, 1, 2, 3):  # a1..d1 occluded under sleeve
            occluded_grid_4[7][c] = None
        res_statuses = []
        for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES):
            res_statuses.append(
                val2.update_state(occluded_grid_4, [], is_stable=True, visual_occupancy=vis_occ)["status"]
            )
        self.assertIn("BOARD RESYNCED", res_statuses)
        self.assertEqual(val2.board.board_fen(), b_played.board_fen())

    def test_rank1_cutoff_refine_local_grid_and_stationary_arm(self) -> None:
        import cv2
        from unittest.mock import patch

        # Synthesize a full 800x800 checkerboard inside a 960x960 raw camera frame with midgame pieces
        raw = np.full((960, 960, 3), 140, dtype=np.uint8)
        x0, y0, sq = 80, 80, 100
        for r in range(8):
            for c in range(8):
                col = (230, 230, 230) if (r + c) % 2 == 0 else (70, 125, 90)
                cv2.rectangle(
                    raw,
                    (x0 + c * sq, y0 + r * sq),
                    (x0 + (c + 1) * sq, y0 + (r + 1) * sq),
                    col,
                    -1,
                )
        # Place 1 piece on ranks 7, 4, 2, 1 so midgame pieces coexist with crisp grid edges
        for r, c in ((1, 4), (4, 4), (6, 3), (7, 4)):
            cv2.circle(raw, (x0 + c * sq + 50, y0 + r * sq + 50), 22, (30, 30, 30), -1)

        exact_pts = np.array([[80, 80], [880, 80], [880, 880], [80, 880]], dtype=np.float32)
        hom = BoardHomography(calibration_file="")
        hom.set_manual_corners(exact_pts, save=False)
        exact_score = hom.compute_grid_alignment_score(hom.warp_frame(raw))

        # 1. Rank-1-clipped quad (bottom edge raised 100px onto Rank 2) scores much worse than exact
        clipped_pts = np.array([[80, 80], [880, 80], [880, 780], [80, 780]], dtype=np.float32)
        h_clip = BoardHomography(calibration_file="")
        h_clip.set_manual_corners(clipped_pts, save=False)
        clipped_score = h_clip.compute_grid_alignment_score(h_clip.warp_frame(raw))
        self.assertGreater(exact_score, clipped_score * 2.0)

        # In midgame (when center pieces block SB(7,3)), reanchor_with_pose must reject rank-1-clipped
        # pose predictions both when healthy AND when alignment needs recovery (old_score < 10)
        with patch.object(hom, "_refine_warped_checkerboard", return_value=False), patch.object(
            hom, "_try_yolo_pose_corners", return_value=clipped_pts
        ):
            self.assertFalse(hom.reanchor_with_pose(raw, min_drift_px=5.0))
            hom.set_manual_corners(exact_pts + 35.0, save=False)
            self.assertFalse(hom.reanchor_with_pose(raw, min_drift_px=5.0))
            hom.set_manual_corners(exact_pts, save=False)
        np.testing.assert_allclose(hom.src_points, exact_pts, atol=1.0)

        # 2. Minor 12px LK drift is recovered in midgame by Sobel refine_local_grid
        drifted_pts = exact_pts + np.array([[10.0, 12.0], [10.0, 12.0], [10.0, 12.0], [10.0, 12.0]], dtype=np.float32)
        hom.set_manual_corners(drifted_pts, save=False)
        drifted_score = hom.compute_grid_alignment_score(hom.warp_frame(raw))
        self.assertTrue(hom.refine_local_grid(raw))
        snapped_score = hom.compute_grid_alignment_score(hom.warp_frame(raw))
        self.assertGreater(snapped_score, drifted_score)

        # 3. Stationary arm occlusion (high visual occupancy + sudden piece drop) pauses cleanly
        val = ChessStateValidator()
        b_played = chess.Board()
        for uci in ("e2e4", "c7c6", "d2d4", "d7d5"):
            val.update_state([], [], is_stable=False)
            b_played.push_uci(uci)
            g = _board_to_grid(b_played)
            for _ in range(config.CONSENSUS_BUFFER_SIZE):
                st = val.update_state(g, [], is_stable=True)
            self.assertEqual(st["status"], "MOVE ACCEPTED")

        arm_occ = [[True for _ in range(8)] for _ in range(8)]  # 64 squares visually covered by static arm
        partial_grid = _board_to_grid(b_played)
        for r in range(4, 8):
            partial_grid[r] = [None] * 8  # half the board occluded under arm -> < max(8, 32 // 2)
        for _ in range(config.CONSENSUS_BUFFER_SIZE + 2):
            arm_st = val.update_state(partial_grid, [], is_stable=True, visual_occupancy=arm_occ)
            self.assertEqual(arm_st["status"], "MOVING / HAND OCCLUSION")
        self.assertEqual(val.board.board_fen(), b_played.board_fen())

        # 4. 2-ply catch-up enforces minimum piece conservation on severely clipped boards
        val.update_state([], [], is_stable=False)
        b2 = b_played.copy(stack=False)
        b2.push_uci("f2f3")
        b2.push_uci("d5e4")
        clipped_2ply = _board_to_grid(b2)
        for r in (0, 1, 6, 7):
            clipped_2ply[r] = [None] * 8  # leaves < 8 pieces visible
        self.assertIsNone(val.find_matching_legal_sequence(val.grid_to_board_fen(clipped_2ply)))

        # 5. Visual occupancy + back-rank prior heals missing/misclassified rank-1 pieces during resync
        val3 = ChessStateValidator()
        val3.update_state([], [], is_stable=False)
        b_real = chess.Board()
        for uci in ("e2e4", "c7c6", "d2d4", "d7d5", "f2f3", "d5e4", "f3e4"):
            b_real.push_uci(uci)
        noisy_obs = _board_to_grid(b_real)
        noisy_obs[7] = [None, None, "P", "K", "K", "B", None, None]  # rank-1 misreads + dropouts
        r1_occ = [[(r == 7) for _ in range(8)] for r in range(8)]
        resync_statuses = [
            val3.update_state(noisy_obs, [], is_stable=True, visual_occupancy=r1_occ, grid_score=35.0)["status"]
            for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES)
        ]
        self.assertIn("BOARD RESYNCED", resync_statuses)
        self.assertEqual(val3.board.board_fen(), b_real.board_fen())

    def test_king_e1_f1_hallucination_and_reconcile(self) -> None:
        # 1. Start after 1. e4 e5 2. Bc4 Nc6 (f1 is empty, White to move -> e1f1 would be legal!)
        val = ChessStateValidator()
        for mv in ("e2e4", "e7e5", "f1c4", "b8c6"):
            val.board.push_uci(mv)
        curr_grid = _board_to_grid(val.board)
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st = val.update_state(curr_grid, [], is_stable=True)
        self.assertEqual(st["status"], "VALID / READY")

        # Simulate YOLO losing King on e1 (7,4) and hallucinating King on f1 (7,5)
        hall_grid = [row[:] for row in curr_grid]
        hall_grid[7][4] = None
        hall_grid[7][5] = "K"
        unchanged_map = [[False for _ in range(8)] for _ in range(8)]
        occ_map = [[curr_grid[r][c] is not None for c in range(8)] for r in range(8)]
        for _ in range(config.CONSENSUS_BUFFER_SIZE):
            st_phantom = val.update_state(
                hall_grid,
                [],
                is_stable=True,
                visual_occupancy=occ_map,
                grid_score=28.0,
                square_changed=unchanged_map,
            )
        # Must NOT accept phantom e1f1 OR raise ILLEGAL MOVE; must keep King on e1!
        self.assertEqual(st_phantom["status"], "VALID / READY")
        self.assertEqual(val.board.board_fen(), val.grid_to_board_fen(curr_grid))
        self.assertEqual(st_phantom["active_anomalies"], [])

        # 2. Simulate Black-to-move with f1 occupied / b1='K', e1='B' confusion after occlusion
        val2 = ChessStateValidator()
        for mv in ("e2e4", "c7c6", "d2d4", "d7d5"):
            val2.board.push_uci(mv)
        val2.update_state([], [], is_stable=False)  # occlusion occurred

        # Post-occlusion: f2f3 and d5xe4 genuinely happened, but YOLO swapped b1='K' and e1='B'
        b_after = val2.board.copy()
        for mv in ("f2f3", "d5e4"):
            b_after.push_uci(mv)
        noisy_resync = _board_to_grid(b_after)
        noisy_resync[7][1] = "K"
        noisy_resync[7][4] = "B"
        occ_after = [[_board_to_grid(b_after)[r][c] is not None for c in range(8)] for r in range(8)]
        statuses = [
            val2.update_state(noisy_resync, [], is_stable=True, visual_occupancy=occ_after, grid_score=26.0)["status"]
            for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES)
        ]
        # Must heal b1/e1 class confusion and catch the exact 2-ply legal sequence!
        self.assertIn("MOVE ACCEPTED", statuses)
        self.assertEqual(val2.board.board_fen(), b_after.board_fen())
        self.assertEqual(val2.board.piece_at(chess.E1), chess.Piece(chess.KING, chess.WHITE))
        self.assertEqual(val2.board.piece_at(chess.B1), chess.Piece(chess.KNIGHT, chess.WHITE))

        # 3. 4-ply jump forcing BOARD RESYNCED with e1='B', d1='K' King shift must preserve Ke1
        val2.update_state([], [], is_stable=False)
        b_jump = b_after.copy()
        for mv in ("g1h3", "e7e6", "f1d3", "f8c5"):
            b_jump.push_uci(mv)
        jump_obs = _board_to_grid(b_jump)
        jump_obs[7][4] = "B"
        jump_obs[7][3] = "K"
        occ_jump = [[_board_to_grid(b_jump)[r][c] is not None for c in range(8)] for r in range(8)]
        jump_statuses = [
            val2.update_state(jump_obs, [], is_stable=True, visual_occupancy=occ_jump, grid_score=28.0)["status"]
            for _ in range(config.CONSENSUS_BUFFER_SIZE + config.RESYNC_STABLE_FRAMES)
        ]
        self.assertIn("BOARD RESYNCED", jump_statuses)
        self.assertEqual(val2.board.piece_at(chess.E1), chess.Piece(chess.KING, chess.WHITE))
        self.assertEqual(val2.board.piece_at(chess.D1), chess.Piece(chess.QUEEN, chess.WHITE))


class TestEngineAndDashboard(unittest.TestCase):
    def test_engine_and_dashboard_render(self) -> None:
        engine = ChessEngineWrapper()
        try:
            mv, eval_str = engine.get_recommendation(chess.STARTING_FEN)
            self.assertIsNotNone(mv)
            self.assertTrue(len(mv) >= 4)  # type: ignore[arg-type]
            self.assertIsInstance(eval_str, str)
            details = engine.get_details()
            self.assertIsNotNone(details["best_move_san"])
            self.assertGreater(details["depth"], 0)
            self.assertTrue(len(details["pv_san"]) > 0)
        finally:
            engine.close()

        ui = DashboardUI()
        hom = BoardHomography(calibration_file="")
        hom.set_manual_corners(
            np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32),
            save=False,
        )
        raw = np.zeros((480, 640, 3), dtype=np.uint8)
        warped = np.zeros((800, 800, 3), dtype=np.uint8)
        canvas = ui.render(
            raw_frame=raw,
            warped_frame=warped,
            homography=hom,
            motion_info={"flow_mag": 0.1, "diff_mag": 0.2, "flow_vis": warped},
            det_info={"raw_detections": []},
            state_info={
                "status": "ILLEGAL MOVE DETECTED",
                "fen": chess.STARTING_FEN,
                "turn": "White",
                "last_move_uci": "e2e4",
                "active_anomalies": ["ILLEGAL MOVE: Test alert banner"],
                "is_check": False,
            },
            best_move_uci="g1f3",
            eval_str="+0.35",
            latency_ms=145.0,
            fps=30.0,
            using_stockfish=details["using_stockfish"],
            engine_details=details,
        )
        self.assertEqual(canvas.shape, (720, 1280, 3))

    def test_roi_crop_snapshot_and_async_detector(self) -> None:
        import time

        hom = BoardHomography(calibration_file="")
        hom.set_manual_corners(
            np.array([[200, 120], [520, 120], [520, 340], [200, 340]], dtype=np.float32),
            save=False,
        )
        snap = hom.snapshot()
        self.assertIsNotNone(snap.H)
        np.testing.assert_allclose(snap.H, hom.H)

        raw = np.zeros((360, 640, 3), dtype=np.uint8)
        roi = ChessPieceDetector._compute_roi_crop(raw, snap)
        self.assertIsNotNone(roi)
        x0, y0, x1, y1 = roi  # type: ignore[misc]
        self.assertLess(x0, 200)
        self.assertLess(y0, 120)
        self.assertGreater(x1, 520)
        self.assertGreater(y1, 340)

        det = ChessPieceDetector(use_mock=True)
        det.set_mock_detections([{"bbox": (340.0, 200.0, 380.0, 240.0), "cls_id": 0, "conf": 0.9}])
        worker = AsyncPieceDetector(det)
        try:
            self.assertTrue(worker.submit(raw, hom, epoch=3, meta="ok"))
            res = None
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                res = worker.poll()
                if res is not None:
                    break
                time.sleep(0.005)
            self.assertIsNotNone(res)
            det_info, epoch, meta = res  # type: ignore[misc]
            self.assertEqual(epoch, 3)
            self.assertEqual(meta, "ok")
            self.assertEqual(len(det_info["raw_detections"]), 1)
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
