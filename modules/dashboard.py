"""1280x720 split-screen OpenCV dashboard rendering webcam, optical flow, 2D board, and alerts."""

from __future__ import annotations

import textwrap
from typing import Any, Optional

import chess
import cv2
import numpy as np

import config
from modules.homography import BoardHomography


# Colors in BGR
_BACKGROUND = (32, 26, 21)
_PANEL = (45, 37, 30)
_PANEL_BORDER = (67, 56, 46)
_VIEW_BACKGROUND = (28, 23, 18)
_TEXT = (240, 242, 238)
_MUTED_TEXT = (192, 181, 168)
_ACCENT = (180, 218, 139)
_WARNING = (125, 197, 241)
_ALERT = (151, 154, 250)
_LIGHT_SQ_BGR = (209, 226, 229)
_DARK_SQ_BGR = (148, 170, 132)
_HIGHLIGHT_LAST_BGR = (102, 191, 236)
_ARROW_BGR = (66, 113, 28)

_STATUS_COLORS = {
    "VALID / READY": _ACCENT,
    "MOVE ACCEPTED": _ACCENT,
    "BOARD RESYNCED": (238, 207, 144),
    "STABILIZING": _WARNING,
    "MOVING / HAND OCCLUSION": _WARNING,
    "PHYSICAL ANOMALY": _ALERT,
    "ILLEGAL MOVE DETECTED": _ALERT,
}


def _text(
    canvas: np.ndarray, value: str, x: int, y: int, scale: float = 0.46,
    color: tuple[int, int, int] = _TEXT, *, bold: bool = False,
) -> None:
    font = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, value, (x, y), font, scale, color, 1, cv2.LINE_AA)


def _card(canvas: np.ndarray, x: int, y: int, width: int, height: int) -> None:
    """Draw a rounded panel with a subtle top edge."""
    radius = 10
    right, bottom = x + width - 1, y + height - 1
    cv2.rectangle(canvas, (x + radius, y), (right - radius, bottom), _PANEL, -1)
    cv2.rectangle(canvas, (x, y + radius), (right, bottom - radius), _PANEL, -1)
    for cx in (x + radius, right - radius):
        for cy in (y + radius, bottom - radius):
            cv2.circle(canvas, (cx, cy), radius, _PANEL, -1, cv2.LINE_AA)
    cv2.line(canvas, (x + radius, y), (right - radius, y), _PANEL_BORDER, 1)


class DashboardUI:
    """Renders the 1280x720 real-time blitz chess telemetry and board dashboard."""

    def __init__(self) -> None:
        self.width = config.DASHBOARD_WIDTH
        self.height = config.DASHBOARD_HEIGHT
        self.board_size = config.BOARD_UI_SIZE
        self.sq_size = config.BOARD_UI_SQUARE
        self._piece_icons = self._load_piece_icons()
        self._cached_board_key: Optional[tuple[str, Optional[str], Optional[str]]] = None
        self._cached_board_img: Optional[np.ndarray] = None
        self._cached_eval_key: Optional[tuple[int, int, int]] = None
        self._cached_eval_img: Optional[np.ndarray] = None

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
        width: int,
        height: int,
    ) -> np.ndarray:
        """Fit the camera image into its panel with matching detection coordinates."""
        raw_h, raw_w = raw_frame.shape[:2]
        scale = min(width / raw_w, height / raw_h)
        frame_w, frame_h = max(1, round(raw_w * scale)), max(1, round(raw_h * scale))
        sx, sy = frame_w / raw_w, frame_h / raw_h
        panel = cv2.resize(raw_frame, (frame_w, frame_h), interpolation=cv2.INTER_AREA)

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
                    (111, 150, 88),
                    1,
                    cv2.LINE_AA,
                )
                p3 = homography.unproject_point(0.0, coord)
                p4 = homography.unproject_point(w_sz, coord)
                cv2.line(
                    panel,
                    (int(p3[0] * sx), int(p3[1] * sy)),
                    (int(p4[0] * sx), int(p4[1] * sy)),
                    (111, 150, 88),
                    1,
                    cv2.LINE_AA,
                )

            if homography.src_points is not None:
                poly = np.array(
                    [[int(pt[0] * sx), int(pt[1] * sy)] for pt in homography.src_points],
                    dtype=np.int32,
                ).reshape(-1, 1, 2)
                cv2.polylines(panel, [poly], True, _ACCENT, 1, cv2.LINE_AA)

        # Draw YOLO bounding boxes & base anchors
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            u, v = det["base_uv"]
            px1, py1 = int(x1 * sx), int(y1 * sy)
            px2, py2 = int(x2 * sx), int(y2 * sy)
            pu, pv = int(u * sx), int(v * sy)

            if det.get("is_knocked_over"):
                color = _ALERT
            elif det.get("is_straddling"):
                color = _WARNING
            else:
                color = (225, 190, 132)

            cv2.rectangle(panel, (px1, py1), (px2, py2), color, 1, cv2.LINE_AA)
            cv2.circle(panel, (pu, pv), 2, color, -1, cv2.LINE_AA)
            label = f"{det['fen_char']} {det['conf']:.2f}"
            _text(panel, label, px1, max(10, py1 - 3), 0.32, color)

        view = np.full((height, width, 3), _VIEW_BACKGROUND, dtype=np.uint8)
        x, y = (width - frame_w) // 2, (height - frame_h) // 2
        view[y:y + frame_h, x:x + frame_w] = panel
        return view

    def _draw_warped_flow_panel(
        self,
        warped_frame: np.ndarray,
        flow_vis: Optional[np.ndarray],
        size: int,
    ) -> np.ndarray:
        """Draw the overhead view as a square with a quiet flow overlay."""
        panel = cv2.resize(warped_frame, (size, size), interpolation=cv2.INTER_AREA)
        if flow_vis is not None and flow_vis.ndim == 3 and flow_vis.shape[2] == 3:
            if flow_vis.shape[0] != size or flow_vis.shape[1] != size:
                flow = cv2.resize(flow_vis, (size, size), interpolation=cv2.INTER_LINEAR)
            else:
                flow = flow_vis
            cv2.addWeighted(panel, 0.84, flow, 0.16, 0.0, dst=panel)

        for idx in range(8):
            pos = idx * size // 8
            if idx:
                cv2.line(panel, (pos, 0), (pos, size - 1), (135, 151, 114), 1, cv2.LINE_AA)
                cv2.line(panel, (0, pos), (size - 1, pos), (135, 151, 114), 1, cv2.LINE_AA)
            _text(panel, chr(ord("a") + idx), pos + 10, size - 5, 0.32)
            _text(panel, str(8 - idx), 4, pos + 11, 0.32)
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
        cache_key = (board_fen_full, last_move_uci, best_move_uci)
        if self._cached_board_key == cache_key and self._cached_board_img is not None:
            return self._cached_board_img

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
                x2, y2 = x1 + self.sq_size - 1, y1 + self.sq_size - 1
                sq = chess.square(c, 7 - r)
                is_light = (r + c) % 2 == 0
                color = _LIGHT_SQ_BGR if is_light else _DARK_SQ_BGR
                if sq in highlight_squares:
                    color = tuple(round(0.45 * c0 + 0.55 * c1) for c0, c1 in zip(color, _HIGHLIGHT_LAST_BGR))
                cv2.rectangle(board_img, (x1, y1), (x2, y2), color, -1)

                # Rank & file edge indices
                if c == 0:
                    _text(board_img, str(8 - r), x1 + 4, y1 + 13, 0.35, (53, 70, 39))
                if r == 7:
                    _text(board_img, chr(ord("a") + c), x2 - 10, y2 - 4, 0.35, (53, 70, 39))

        move = None
        if best_move_uci:
            try:
                move = chess.Move.from_uci(best_move_uci)
            except ValueError:
                pass
        if move:
            start = self._square_center_px(move.from_square)
            end = self._square_center_px(move.to_square)
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = np.hypot(dx, dy)
            if board.piece_at(move.to_square):
                inset = self.sq_size * 0.38 / length
                end = (round(end[0] - dx * inset), round(end[1] - dy * inset))
                length *= 1 - inset
            overlay = board_img.copy()
            cv2.arrowedLine(
                overlay, start, end, _ARROW_BGR, thickness=3,
                tipLength=12 / length, line_type=cv2.LINE_AA,
            )
            cv2.addWeighted(overlay, 0.75, board_img, 0.25, 0.0, dst=board_img)

        for sq, piece in board.piece_map().items():
            cx, cy = self._square_center_px(sq)
            self._draw_piece(board_img, cx, cy, piece.symbol())

        self._cached_board_key = cache_key
        self._cached_board_img = board_img
        return board_img

    def _draw_eval_bar(self, eval_cp: int, height: int, width: int) -> np.ndarray:
        """Draw the engine balance beside the board."""
        eval_key = (int(eval_cp), height, width)
        if self._cached_eval_key == eval_key and self._cached_eval_img is not None:
            return self._cached_eval_img

        bar = np.full((height, width, 3), _VIEW_BACKGROUND, dtype=np.uint8)
        clamped = max(-1000, min(1000, int(eval_cp)))
        white_frac = 0.5 + 0.46 * float(np.tanh(clamped / 400.0))
        bar[height - round(white_frac * height):] = _LIGHT_SQ_BGR
        cv2.line(bar, (0, height // 2), (width - 1, height // 2), (120, 121, 116), 1)
        cv2.rectangle(bar, (0, 0), (width - 1, height - 1), _PANEL_BORDER, 1)
        self._cached_eval_key = eval_key
        self._cached_eval_img = bar
        return bar

    def _draw_analysis(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        best_move_uci: Optional[str],
        eval_str: str,
        using_stockfish: bool,
        details: dict[str, Any],
    ) -> None:
        _card(canvas, x, y, width, 368)
        left = x + 18
        _text(canvas, "Engine analysis", left, y + 32, 0.60, bold=True)
        engine = "Stockfish" if using_stockfish else "Minimax"
        depth = int(details.get("depth", 0))
        if depth > 0:
            engine += f"  /  Depth {depth}"
        _text(canvas, engine, left, y + 57, 0.43, _MUTED_TEXT)

        _text(canvas, "Best move", left, y + 100, 0.45, _MUTED_TEXT)
        san = details.get("best_move_san")
        _text(canvas, san or best_move_uci or "--", left, y + 146, 1.28, _ACCENT, bold=True)
        if san and best_move_uci:
            _text(canvas, best_move_uci, left, y + 169, 0.45, _MUTED_TEXT)

        cv2.line(canvas, (left, y + 192), (x + width - 18, y + 192), _PANEL_BORDER, 1)
        _text(canvas, "Evaluation", left, y + 224, 0.45, _MUTED_TEXT)
        _text(canvas, eval_str, left, y + 261, 0.90, bold=True)

        pv = str(details.get("pv_san") or "")
        if pv:
            _text(canvas, "Suggested line", left, y + 305, 0.45, _MUTED_TEXT)
            for idx, line in enumerate(textwrap.wrap(pv, width=28, max_lines=2, placeholder="...")):
                _text(canvas, line, left, y + 329 + idx * 18, 0.46)

    def _draw_tracking(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        fps: float,
        latency_ms: float,
        anomalies: list[str],
    ) -> None:
        _card(canvas, x, y, width, 192)
        left = x + 18
        _text(canvas, "Tracking", left, y + 32, 0.60, bold=True)
        _text(canvas, "Frames / sec", left, y + 64, 0.42, _MUTED_TEXT)
        _text(canvas, f"{fps:.1f}", left, y + 92, 0.71, bold=True)
        _text(canvas, "Engine latency", x + 128, y + 64, 0.42, _MUTED_TEXT)
        _text(canvas, f"{latency_ms:.0f} ms", x + 128, y + 92, 0.71, bold=True)

        if anomalies:
            cv2.rectangle(canvas, (left, y + 108), (x + width - 18, y + 176), (53, 41, 63), -1)
            cv2.line(canvas, (left, y + 108), (left, y + 176), _ALERT, 2)
            lines = textwrap.wrap(" / ".join(anomalies[:2]), width=32, max_lines=5, placeholder="...")
            for idx, line in enumerate(lines):
                _text(canvas, line, left + 12, y + 122 + idx * 12, 0.41, _ALERT)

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
        """Assemble the 1280x720 BGR dashboard around the tracked board."""
        canvas = np.full((self.height, self.width, 3), _BACKGROUND, dtype=np.uint8)
        details = engine_details or {}

        _text(canvas, "Blitz Chess Tracker", 24, 48, 1.02, bold=True)
        status = state_info.get("status", "UNKNOWN")
        status_label = status.capitalize()
        status_color = _STATUS_COLORS.get(status, _MUTED_TEXT)
        (status_width, _), _ = cv2.getTextSize(status_label, cv2.FONT_HERSHEY_DUPLEX, 0.51, 1)
        status_x = self.width - 24 - status_width - 48
        _card(canvas, status_x, 24, status_width + 48, 34)
        cv2.circle(canvas, (status_x + 17, 41), 4, status_color, -1, cv2.LINE_AA)
        _text(canvas, status_label, status_x + 30, 46, 0.51, status_color, bold=True)

        # Camera and overhead feeds
        _card(canvas, 24, 76, 392, 278)
        _text(canvas, "Camera feed", 42, 108, 0.60, bold=True)
        canvas[120:339, 36:404] = self._draw_raw_panel(
            raw_frame, homography, det_info.get("raw_detections", []), width=368, height=219,
        )

        _card(canvas, 24, 370, 392, 282)
        _text(canvas, "Overhead view", 42, 402, 0.60, bold=True)
        canvas[414:638, 36:260] = self._draw_warped_flow_panel(
            warped_frame, motion_info.get("flow_vis"), size=224,
        )
        _text(canvas, "Optical flow", 279, 446, 0.43, _MUTED_TEXT)
        _text(canvas, f"{motion_info.get('flow_mag', 0.0):.2f}", 279, 473, 0.68, bold=True)
        _text(canvas, "Frame difference", 279, 520, 0.43, _MUTED_TEXT)
        _text(canvas, f"{motion_info.get('diff_mag', 0.0):.1f}", 279, 547, 0.68, bold=True)

        # Tracked position and evaluation
        _card(canvas, 432, 76, 552, 576)
        _text(canvas, "Tracked board", 450, 108, 0.60, bold=True)
        turn = state_info.get("turn", "White")
        turn_label = f"{turn} to move"
        if state_info.get("is_check"):
            turn_label += " / Check"
        (turn_width, _), _ = cv2.getTextSize(turn_label, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)
        _text(canvas, turn_label, 962 - turn_width, 108, 0.47, _ACCENT)
        board_x, board_y = 482, 128
        canvas[board_y:board_y + self.board_size, board_x:board_x + self.board_size] = (
            self._draw_digital_board(state_info["fen"], state_info.get("last_move_uci"), best_move_uci)
        )
        canvas[board_y:board_y + self.board_size, 452:470] = self._draw_eval_bar(
            int(details.get("eval_cp", 0)), height=self.board_size, width=18,
        )
        last_move = state_info.get("last_move_uci") or "--"
        _text(canvas, f"Last move   {last_move}", board_x, 634, 0.45, _MUTED_TEXT)

        self._draw_analysis(canvas, 1000, 76, 256, best_move_uci, eval_str, using_stockfish, details)
        self._draw_tracking(
            canvas, 1000, 460, 256, fps, latency_ms, state_info.get("active_anomalies") or [],
        )

        cv2.line(canvas, (24, 664), (self.width - 25, 664), _PANEL_BORDER, 1)
        _text(canvas, "FEN", 24, 683, 0.40, _MUTED_TEXT)
        _text(canvas, state_info["fen"], 62, 683, 0.40)
        _text(
            canvas, "[c] Calibrate    [f] Rotate    [u] Resync    [r] Reset    [s] Screenshot    [q] Quit",
            24, 705, 0.43, _MUTED_TEXT,
        )
        return canvas
