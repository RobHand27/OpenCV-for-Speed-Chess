"""1280x720 split-screen OpenCV dashboard rendering webcam, optical flow, 2D board, and alerts."""

from __future__ import annotations

import textwrap
import time
from typing import Any, Optional

import chess
import cv2
import numpy as np

import config
from modules.homography import BoardHomography


# Colors in BGR
_LIGHT_SQ_BGR = (181, 217, 240)   # #F0D9B5
_DARK_SQ_BGR = (99, 136, 181)     # #B58863
_HIGHLIGHT_LAST_BGR = (120, 210, 195)
_ANOMALY_CRIMSON_BGR = (0, 0, 220)
_ARROW_GREEN_BGR = (60, 255, 60)

_STATUS_COLORS = {
    "VALID / READY": (60, 200, 90),
    "MOVE ACCEPTED": (40, 235, 160),
    "BOARD RESYNCED": (235, 190, 40),
    "STABILIZING": (0, 210, 230),
    "MOVING / HAND OCCLUSION": (0, 155, 255),
    "PHYSICAL ANOMALY": (0, 60, 240),
    "ILLEGAL MOVE DETECTED": (0, 0, 235),
}


class DashboardUI:
    """Renders the 1280x720 real-time blitz chess telemetry and board dashboard."""

    def __init__(self) -> None:
        self.width = config.DASHBOARD_WIDTH
        self.height = config.DASHBOARD_HEIGHT
        self.board_size = config.BOARD_UI_SIZE
        self.sq_size = config.BOARD_UI_SQUARE
        self._piece_icons = self._load_piece_icons()

    def _load_piece_icons(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        icons: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        size = self.sq_size * 4 // 5
        for symbol in "PNBRQKpnbrqk":
            color = "l" if symbol.isupper() else "d"
            path = config.BASE_DIR / "icons" / f"Chess_{symbol.lower()}{color}t45.png"
            if not path.is_file():
                continue
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                continue

            # Premultiply before resizing so transparent edges blend cleanly.
            icon = image.astype(np.float32)
            icon[:, :, 3:] /= 255.0
            icon[:, :, :3] *= icon[:, :, 3:]
            icon = cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)
            icons[symbol] = (icon[:, :, :3], 1.0 - icon[:, :, 3:])

        return icons

    def _draw_raw_panel(
        self,
        raw_frame: np.ndarray,
        homography: BoardHomography,
        detections: list[dict[str, Any]],
    ) -> np.ndarray:
        """Top-Left (640x360): Raw webcam feed with corner polygon, grid, boxes, and base dots."""
        panel_w, panel_h = 640, 360
        raw_h, raw_w = raw_frame.shape[:2]
        sx = panel_w / float(raw_w)
        sy = panel_h / float(raw_h)
        panel = cv2.resize(raw_frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

        # Draw projected 8x8 grid lines and outer green border onto raw view
        if homography.H_inv is not None:
            w_sz = float(config.WARP_SIZE)
            sq_sz = float(config.SQUARE_SIZE)
            for i in range(1, 8):
                coord = i * sq_sz
                p1 = homography.unproject_point(coord, 0.0)
                p2 = homography.unproject_point(coord, w_sz)
                cv2.line(
                    panel,
                    (int(p1[0] * sx), int(p1[1] * sy)),
                    (int(p2[0] * sx), int(p2[1] * sy)),
                    (40, 160, 40),
                    1,
                )
                p3 = homography.unproject_point(0.0, coord)
                p4 = homography.unproject_point(w_sz, coord)
                cv2.line(
                    panel,
                    (int(p3[0] * sx), int(p3[1] * sy)),
                    (int(p4[0] * sx), int(p4[1] * sy)),
                    (40, 160, 40),
                    1,
                )

            if homography.src_points is not None:
                poly = np.array(
                    [[int(pt[0] * sx), int(pt[1] * sy)] for pt in homography.src_points],
                    dtype=np.int32,
                ).reshape(-1, 1, 2)
                cv2.polylines(panel, [poly], isClosed=True, color=(0, 255, 0), thickness=2)

        # Draw YOLO bounding boxes & base anchors
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            u, v = det["base_uv"]
            px1, py1 = int(x1 * sx), int(y1 * sy)
            px2, py2 = int(x2 * sx), int(y2 * sy)
            pu, pv = int(u * sx), int(v * sy)

            if det.get("is_knocked_over"):
                color = (0, 0, 255)
            elif det.get("is_straddling"):
                color = (0, 215, 255)
            else:
                color = (255, 200, 40)

            cv2.rectangle(panel, (px1, py1), (px2, py2), color, 1)
            cv2.circle(panel, (pu, pv), 3, (255, 0, 255), -1)
            label = f"{det['fen_char']} {det['conf']:.2f}"
            cv2.putText(
                panel,
                label,
                (px1, max(12, py1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(panel, (0, 0), (225, 24), (15, 15, 15), -1)
        cv2.putText(
            panel,
            "RAW CAM + BASE ANCHORS",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _draw_warped_flow_panel(
        self,
        warped_frame: np.ndarray,
        flow_vis: Optional[np.ndarray],
        motion_info: dict[str, Any],
    ) -> np.ndarray:
        """Bottom-Left (640x360): 70/30 warped board + optical flow heatmap + 8x8 grid."""
        panel_w, panel_h = 640, 360
        if flow_vis is not None and flow_vis.shape == warped_frame.shape:
            blended = cv2.addWeighted(warped_frame, 0.70, flow_vis, 0.30, 0.0)
        else:
            blended = warped_frame.copy()

        # Draw 8x8 grid in 800x800 warped coordinates before resizing
        sq = config.SQUARE_SIZE
        for i in range(1, 8):
            pos = i * sq
            cv2.line(blended, (pos, 0), (pos, config.WARP_SIZE), (0, 255, 120), 1)
            cv2.line(blended, (0, pos), (config.WARP_SIZE, pos), (0, 255, 120), 1)

        for idx in range(8):
            file_lbl = chr(ord("a") + idx)
            rank_lbl = str(8 - idx)
            cv2.putText(
                blended, file_lbl, (idx * sq + 42, config.WARP_SIZE - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
            )
            cv2.putText(
                blended, rank_lbl, (6, idx * sq + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
            )

        panel = cv2.resize(blended, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

        flow_mag = motion_info.get("flow_mag", 0.0)
        diff_mag = motion_info.get("diff_mag", 0.0)
        cv2.rectangle(panel, (0, 0), (345, 24), (15, 15, 15), -1)
        cv2.putText(
            panel,
            f"WARPED 2D + FLOW (F:{flow_mag:.2f} D:{diff_mag:.1f})",
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _square_center_px(self, square: chess.Square) -> tuple[int, int]:
        """Return (x, y) center pixel on the 480x480 digital board for a chess.Square."""
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        row = 7 - rank_idx
        cx = file_idx * self.sq_size + self.sq_size // 2
        cy = row * self.sq_size + self.sq_size // 2
        return cx, cy

    def _draw_piece(self, canvas: np.ndarray, cx: int, cy: int, symbol: str) -> None:
        icon = self._piece_icons.get(symbol)
        if icon is None:
            self._draw_piece_badge(canvas, cx, cy, symbol)
            return

        foreground, background_weight = icon
        height, width = foreground.shape[:2]
        x = cx - width // 2
        y = cy - height // 2
        square_region = canvas[y:y + height, x:x + width]
        square_region[:] = np.rint(foreground + square_region * background_weight)

    def _draw_piece_badge(
        self, canvas: np.ndarray, cx: int, cy: int, symbol: str
    ) -> None:
        """Draw a high-contrast vector piece disc and bold symbol."""
        is_white = symbol.isupper()
        fill = (248, 248, 245) if is_white else (38, 40, 44)
        border = (35, 35, 35) if is_white else (220, 210, 185)
        text_col = (20, 20, 20) if is_white else (245, 245, 245)

        radius = 21 if symbol.upper() in ("K", "Q") else (19 if symbol.upper() in ("R", "B", "N") else 16)
        cv2.circle(canvas, (cx, cy), radius, fill, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius, border, 2, lineType=cv2.LINE_AA)

        letter = symbol.upper()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.72 if symbol.upper() != "P" else 0.62
        thickness = 2
        (tw, th), _ = cv2.getTextSize(letter, font, scale, thickness)
        tx = cx - tw // 2
        ty = cy + th // 2
        cv2.putText(canvas, letter, (tx, ty), font, scale, text_col, thickness, cv2.LINE_AA)

    def _draw_digital_board(
        self,
        board_fen_full: str,
        last_move_uci: Optional[str],
        best_move_uci: Optional[str],
    ) -> np.ndarray:
        """Render 480x480 digital chessboard with pieces, last-move tint, and Stockfish arrow."""
        board_img = np.zeros((self.board_size, self.board_size, 3), dtype=np.uint8)
        board = chess.Board(board_fen_full)

        highlight_squares: set[int] = set()
        if last_move_uci and len(last_move_uci) >= 4:
            try:
                m = chess.Move.from_uci(last_move_uci)
                highlight_squares.add(m.from_square)
                highlight_squares.add(m.to_square)
            except ValueError:
                pass

        for r in range(8):
            for c in range(8):
                x1, y1 = c * self.sq_size, r * self.sq_size
                x2, y2 = x1 + self.sq_size, y1 + self.sq_size
                sq = chess.square(c, 7 - r)
                is_light = (r + c) % 2 == 0
                color = _LIGHT_SQ_BGR if is_light else _DARK_SQ_BGR
                if sq in highlight_squares:
                    color = tuple(int(0.6 * c0 + 0.4 * c1) for c0, c1 in zip(color, _HIGHLIGHT_LAST_BGR))
                cv2.rectangle(board_img, (x1, y1), (x2, y2), color, -1)

                # Rank & file edge indices
                if c == 0:
                    cv2.putText(
                        board_img, str(8 - r), (x1 + 3, y1 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (45, 45, 45), 1, cv2.LINE_AA,
                    )
                if r == 7:
                    cv2.putText(
                        board_img, chr(ord("a") + c), (x2 - 11, y2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (45, 45, 45), 1, cv2.LINE_AA,
                    )

        for sq, piece in board.piece_map().items():
            cx, cy = self._square_center_px(sq)
            self._draw_piece(board_img, cx, cy, piece.symbol())

        # Draw Stockfish Best Move Arrow
        if best_move_uci and len(best_move_uci) >= 4:
            try:
                bm = chess.Move.from_uci(best_move_uci)
                p_from = self._square_center_px(bm.from_square)
                p_to = self._square_center_px(bm.to_square)
                cv2.arrowedLine(
                    board_img, p_from, p_to, (20, 80, 20), thickness=7,
                    tipLength=0.25, line_type=cv2.LINE_AA,
                )
                cv2.arrowedLine(
                    board_img, p_from, p_to, _ARROW_GREEN_BGR, thickness=4,
                    tipLength=0.25, line_type=cv2.LINE_AA,
                )
            except ValueError:
                pass

        return board_img

    def _draw_eval_bar(
        self,
        eval_cp: int,
        eval_str: str,
        height: int = 480,
        width: int = 26,
    ) -> np.ndarray:
        """Draw a Lichess-style vertical White/Black evaluation bar beside the 2D board."""
        bar = np.full((height, width, 3), (38, 40, 44), dtype=np.uint8)
        # Sigmoid-like clamping so +-10 pawns fills ~96% of the bar cleanly
        clamped = max(-1000, min(1000, int(eval_cp)))
        white_frac = 0.5 + 0.46 * float(np.tanh(clamped / 400.0))
        white_h = int(round(white_frac * height))
        black_h = height - white_h

        if white_h > 0:
            cv2.rectangle(bar, (0, black_h), (width, height), (240, 240, 236), -1)
        cv2.line(bar, (0, height // 2), (width, height // 2), (110, 115, 125), 1)
        cv2.rectangle(bar, (0, 0), (width - 1, height - 1), (85, 90, 100), 1)

        # Put score label on whichever side has more room or matching advantage
        lbl = eval_str[:5]
        if white_frac >= 0.5:
            cv2.putText(
                bar, lbl, (2, height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (25, 25, 25), 1, cv2.LINE_AA,
            )
        else:
            cv2.putText(
                bar, lbl, (2, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (235, 235, 235), 1, cv2.LINE_AA,
            )
        return bar

    def _draw_telemetry_bar(
        self,
        state_info: dict[str, Any],
        best_move_uci: Optional[str],
        eval_str: str,
        latency_ms: float,
        fps: float,
        using_stockfish: bool,
        best_move_san: Optional[str] = None,
        pv_san: str = "",
        depth: int = 0,
    ) -> np.ndarray:
        """Render 640x240 status, FEN, Stockfish recommendation, PV line, and anomaly banner."""
        bar = np.full((240, 640, 3), (26, 28, 33), dtype=np.uint8)
        status = state_info.get("status", "UNKNOWN")
        status_col = _STATUS_COLORS.get(status, (200, 200, 200))

        # Status badge
        cv2.rectangle(bar, (14, 12), (310, 44), status_col, -1)
        cv2.putText(
            bar, status, (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 15, 15), 2, cv2.LINE_AA,
        )

        # Turn & FPS
        turn = state_info.get("turn", "White")
        check_tag = " [CHECK]" if state_info.get("is_check") else ""
        engine_tag = "Stockfish" if using_stockfish else "Minimax"
        cv2.putText(
            bar, f"Turn: {turn}{check_tag} | FPS: {fps:.1f} ({engine_tag})",
            (325, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 230), 1, cv2.LINE_AA,
        )

        # Stockfish Recommendation (SAN + UCI + Depth + Latency)
        if best_move_san and best_move_uci:
            move_lbl = f"{best_move_san} [{best_move_uci}]"
        else:
            move_lbl = best_move_uci if best_move_uci else "---"
        depth_lbl = f" | d{depth}" if depth > 0 else ""
        last_mv = state_info.get("last_move_uci") or "---"
        cv2.putText(
            bar,
            f"Best: {move_lbl} ({eval_str}){depth_lbl} | {latency_ms:.0f}ms | Last: {last_mv}",
            (16, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (100, 255, 130),
            1,
            cv2.LINE_AA,
        )

        # Principal variation line
        if pv_san:
            cv2.putText(
                bar,
                f"Line: {pv_san[:64]}",
                (16, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (155, 215, 255),
                1,
                cv2.LINE_AA,
            )

        # FEN string
        fen = state_info.get("fen", "")
        cv2.putText(
            bar,
            f"FEN: {fen[:68]}",
            (16, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (185, 195, 205),
            1,
            cv2.LINE_AA,
        )
        if len(fen) > 68:
            cv2.putText(
                bar,
                f"     {fen[68:136]}",
                (16, 129),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (185, 195, 205),
                1,
                cv2.LINE_AA,
            )

        # Anomaly Banner
        anomalies: list[str] = state_info.get("active_anomalies") or []
        if anomalies:
            # Subtle 2 Hz flash between crimson and bright red
            flash_on = int(time.time() * 3.0) % 2 == 0
            banner_col = _ANOMALY_CRIMSON_BGR if flash_on else (0, 0, 150)
            cv2.rectangle(bar, (14, 136), (626, 226), banner_col, -1)
            cv2.rectangle(bar, (14, 136), (626, 226), (120, 120, 255), 2)

            wrapped_lines: list[str] = []
            for msg in anomalies[:2]:
                wrapped_lines.extend(textwrap.wrap(msg, width=62)[:2])
            for idx, line in enumerate(wrapped_lines[:3]):
                cv2.putText(
                    bar,
                    line,
                    (24, 162 + idx * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                bar,
                "Hotkeys: [q] Quit  [c] Calib  [r] Reset  [u] Force Sync  [f] Rotate  [s] Save",
                (16, 218),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (140, 150, 160),
                1,
                cv2.LINE_AA,
            )

        return bar

    def render(
        self,
        raw_frame: np.ndarray,
        warped_frame: np.ndarray,
        homography: BoardHomography,
        motion_info: dict[str, Any],
        det_info: dict[str, Any],
        state_info: dict[str, Any],
        best_move_uci: Optional[str],
        eval_str: str,
        latency_ms: float = 0.0,
        fps: float = 0.0,
        using_stockfish: bool = True,
        engine_details: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        """Assemble the complete 1280x720 BGR dashboard canvas."""
        canvas = np.full((self.height, self.width, 3), (24, 26, 30), dtype=np.uint8)
        details = engine_details or {}
        eval_cp = int(details.get("eval_cp", 0))
        best_move_san = details.get("best_move_san")
        pv_san = str(details.get("pv_san", ""))
        depth = int(details.get("depth", 0))

        top_left = self._draw_raw_panel(
            raw_frame, homography, det_info.get("raw_detections", [])
        )
        bot_left = self._draw_warped_flow_panel(
            warped_frame, motion_info.get("flow_vis"), motion_info
        )
        board_img = self._draw_digital_board(
            state_info["fen"],
            state_info.get("last_move_uci"),
            best_move_uci,
        )
        eval_bar = self._draw_eval_bar(eval_cp, eval_str, height=self.board_size, width=26)
        telemetry_bar = self._draw_telemetry_bar(
            state_info,
            best_move_uci,
            eval_str,
            latency_ms,
            fps,
            using_stockfish,
            best_move_san=best_move_san,
            pv_san=pv_san,
            depth=depth,
        )

        # Left column (640x720)
        canvas[0:360, 0:640] = top_left
        canvas[360:720, 0:640] = bot_left

        # Right column (640x720): eval bar + 480x480 board on top + 640x240 telemetry below
        board_x = 640 + (640 - self.board_size) // 2  # 720
        canvas[0:self.board_size, board_x - 36:board_x - 10] = eval_bar
        canvas[0:self.board_size, board_x:board_x + self.board_size] = board_img
        canvas[self.board_size:720, 640:1280] = telemetry_bar

        # Subtle panel dividers
        cv2.line(canvas, (640, 0), (640, 720), (70, 75, 85), 2)
        cv2.line(canvas, (0, 360), (640, 360), (70, 75, 85), 2)
        cv2.line(canvas, (640, 480), (1280, 480), (70, 75, 85), 2)

        return canvas
