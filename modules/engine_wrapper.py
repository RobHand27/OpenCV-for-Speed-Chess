"""Non-blocking Stockfish UCI wrapper with built-in Alpha-Beta + PST fallback evaluator."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import shutil
import time
from typing import Optional

import chess
import chess.engine

import config


# Standard PeSTO-style piece values & simplified Piece-Square Tables (from White's perspective, a8..h1)
_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

_PAWN_PST = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
]

_KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

_BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

_ROOK_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

_QUEEN_PST = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

_KING_MID_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]

_PST_MAP = {
    chess.PAWN: _PAWN_PST,
    chess.KNIGHT: _KNIGHT_PST,
    chess.BISHOP: _BISHOP_PST,
    chess.ROOK: _ROOK_PST,
    chess.QUEEN: _QUEEN_PST,
    chess.KING: _KING_MID_PST,
}


def _evaluate_board_cp(board: chess.Board) -> int:
    """Static evaluation in centipawns from White's perspective."""
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for sq, piece in board.piece_map().items():
        val = _PIECE_VALUES[piece.piece_type]
        pst = _PST_MAP[piece.piece_type]
        rank = chess.square_rank(sq)
        file_idx = chess.square_file(sq)
        if piece.color == chess.WHITE:
            pst_idx = (7 - rank) * 8 + file_idx
            score += val + pst[pst_idx]
        else:
            pst_idx = rank * 8 + file_idx
            score -= val + pst[pst_idx]
    return score


def _order_moves(board: chess.Board) -> list[chess.Move]:
    """Order captures and promotions first to maximize alpha-beta pruning."""
    def _move_priority(m: chess.Move) -> int:
        prio = 0
        if board.is_capture(m):
            victim = board.piece_at(m.to_square)
            attacker = board.piece_at(m.from_square)
            v_val = _PIECE_VALUES.get(victim.piece_type, 100) if victim else 100
            a_val = _PIECE_VALUES.get(attacker.piece_type, 100) if attacker else 100
            prio += 1000 + v_val - a_val // 10
        if m.promotion:
            prio += _PIECE_VALUES.get(m.promotion, 0)
        if board.gives_check(m):
            prio += 50
        return prio

    return sorted(board.legal_moves, key=_move_priority, reverse=True)


def _alphabeta(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    maximizing_white: bool,
    deadline: float,
) -> int:
    """Depth-limited alpha-beta search with time cutoff."""
    if depth == 0 or board.is_game_over() or time.perf_counter() >= deadline:
        return _evaluate_board_cp(board)

    moves = _order_moves(board)
    if maximizing_white:
        best = -100000
        for move in moves:
            board.push(move)
            val = _alphabeta(board, depth - 1, alpha, beta, False, deadline)
            board.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = 100000
        for move in moves:
            board.push(move)
            val = _alphabeta(board, depth - 1, alpha, beta, True, deadline)
            board.pop()
            if val < best:
                best = val
            if best < beta:
                beta = best
            if alpha >= beta:
                break
        return best


class ChessEngineWrapper:
    """Queries Stockfish UCI within strict latency bounds, with alpha-beta fallback."""

    def __init__(self, stockfish_path: str = config.STOCKFISH_PATH) -> None:
        self.engine: Optional[chess.engine.SimpleEngine] = None
        self.using_stockfish: bool = False
        self.cached_fen: Optional[str] = None
        self.best_move_uci: Optional[str] = None
        self.best_move_san: Optional[str] = None
        self.pv_san: str = ""
        self.search_depth: int = 0
        self.eval_score_cp: int = 0
        self.eval_str: str = "+0.00"
        self.last_latency_ms: float = 0.0

        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending_fen: Optional[str] = None
        self._pending_future: Optional[Future] = None
        self._pending_start: float = 0.0

        resolved = self._resolve_stockfish_binary(stockfish_path)
        if resolved is not None:
            try:
                self.engine = chess.engine.SimpleEngine.popen_uci(resolved)
                self._configure_engine()
                self.using_stockfish = True
            except (FileNotFoundError, OSError, chess.engine.EngineTerminatedError):
                self.engine = None
                self.using_stockfish = False

    def _configure_engine(self) -> None:
        """Apply multi-threaded Stockfish UCI options when supported."""
        if self.engine is None:
            return
        options: dict[str, int] = {}
        if "Threads" in self.engine.options:
            options["Threads"] = config.STOCKFISH_THREADS
        if "Hash" in self.engine.options:
            options["Hash"] = config.STOCKFISH_HASH_MB
        if options:
            try:
                self.engine.configure(options)
            except chess.engine.EngineError:
                pass

    def _resolve_stockfish_binary(self, requested: str) -> Optional[str]:
        """Locate the Stockfish executable from explicit path, PATH, or standard install dirs."""
        which_hit = shutil.which(requested)
        if which_hit:
            return which_hit
        req_path = Path(requested)
        if req_path.is_file():
            return str(req_path)
        for candidate in (
            "/opt/homebrew/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/usr/bin/stockfish",
            "/usr/games/stockfish",
        ):
            if Path(candidate).is_file():
                return candidate
        return None

    def _format_score_white_pov(self, score: chess.engine.PovScore) -> tuple[int, str]:
        """Format python-chess PovScore from White's perspective."""
        white_score = score.white()
        if white_score.is_mate():
            mate_in = white_score.mate()
            assert mate_in is not None
            sign = "+" if mate_in > 0 else "-"
            cp_equiv = 99000 if mate_in > 0 else -99000
            return cp_equiv, f"{sign}M{abs(mate_in)}"
        cp = white_score.score() or 0
        return cp, f"{cp / 100.0:+.2f}"

    def _fallback_evaluate(self, board: chess.Board, time_limit_s: float) -> tuple[Optional[str], int, str]:
        """Run fast depth-2/3 alpha-beta search when Stockfish binary is unavailable."""
        if board.is_game_over():
            cp = _evaluate_board_cp(board)
            return None, cp, f"{cp / 100.0:+.2f}"

        moves = _order_moves(board)
        if not moves:
            return None, 0, "+0.00"

        deadline = time.perf_counter() + max(0.05, time_limit_s * 0.85)
        maximizing = board.turn == chess.WHITE
        best_move = moves[0]
        best_val = -100000 if maximizing else 100000
        depth = 2

        for move in moves:
            board.push(move)
            val = _alphabeta(board, depth - 1, -100000, 100000, not maximizing, deadline)
            board.pop()
            if maximizing and val > best_val:
                best_val = val
                best_move = move
            elif not maximizing and val < best_val:
                best_val = val
                best_move = move
            if time.perf_counter() >= deadline:
                break

        if abs(best_val) >= 90000:
            eval_str = "+M1" if best_val > 0 else "-M1"
        else:
            eval_str = f"{best_val / 100.0:+.2f}"
        return best_move.uci(), best_val, eval_str

    def _evaluate_sync(self, full_fen: str) -> dict:
        """Perform actual engine analysis and return structured move/eval/PV details."""
        board = chess.Board(full_fen)
        if board.is_game_over():
            cp = _evaluate_board_cp(board)
            return {
                "best_move_uci": None,
                "best_move_san": None,
                "pv_san": "",
                "depth": 0,
                "cp": cp,
                "eval_str": "GAME OVER",
            }

        limit_s = config.STOCKFISH_TIME_LIMIT_MS / 1000.0
        if self.engine is not None:
            try:
                info = self.engine.analyse(board, chess.engine.Limit(time=limit_s))
                pv = info.get("pv") or []
                best_move_uci = pv[0].uci() if pv else None
                best_move_san = board.san(pv[0]) if pv else None
                if best_move_uci is None:
                    play_res = self.engine.play(board, chess.engine.Limit(time=limit_s))
                    if play_res.move:
                        best_move_uci = play_res.move.uci()
                        best_move_san = board.san(play_res.move)

                pv_san = board.variation_san(pv[:4]) if pv else ""
                depth = int(info.get("depth") or 0)
                score = info.get("score")
                if score is not None:
                    cp, eval_str = self._format_score_white_pov(score)
                else:
                    cp, eval_str = 0, "+0.00"
                return {
                    "best_move_uci": best_move_uci,
                    "best_move_san": best_move_san,
                    "pv_san": pv_san,
                    "depth": depth,
                    "cp": cp,
                    "eval_str": eval_str,
                }
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError):
                self.engine = None
                self.using_stockfish = False

        uci, cp, eval_str = self._fallback_evaluate(board, limit_s)
        san = board.san(chess.Move.from_uci(uci)) if uci else None
        return {
            "best_move_uci": uci,
            "best_move_san": san,
            "pv_san": san or "",
            "depth": 2,
            "cp": cp,
            "eval_str": eval_str,
        }

    def _store_result(self, full_fen: str, res: dict, latency_ms: float) -> None:
        self.last_latency_ms = latency_ms
        self.cached_fen = full_fen
        self.best_move_uci = res["best_move_uci"]
        self.best_move_san = res["best_move_san"]
        self.pv_san = res["pv_san"]
        self.search_depth = res["depth"]
        self.eval_score_cp = res["cp"]
        self.eval_str = res["eval_str"]

    def get_recommendation(self, full_fen: str) -> tuple[Optional[str], str]:
        """Synchronously return cached or newly computed (best_move_uci, eval_str)."""
        if full_fen == self.cached_fen:
            return self.best_move_uci, self.eval_str

        t0 = time.perf_counter()
        res = self._evaluate_sync(full_fen)
        self._store_result(full_fen, res, (time.perf_counter() - t0) * 1000.0)
        return self.best_move_uci, self.eval_str

    def request_recommendation_async(self, full_fen: str) -> None:
        """Queue non-blocking evaluation for full_fen if not already cached or in flight."""
        if full_fen == self.cached_fen or full_fen == self._pending_fen:
            return
        if self._pending_future is not None and not self._pending_future.done():
            return
        self._pending_fen = full_fen
        self._pending_start = time.perf_counter()
        self._pending_future = self._executor.submit(self._evaluate_sync, full_fen)

    def poll_recommendation(self) -> tuple[Optional[str], str]:
        """Harvest completed async evaluation if ready and return latest cached recommendation."""
        if self._pending_future is not None and self._pending_future.done():
            try:
                res = self._pending_future.result()
                assert self._pending_fen is not None
                self._store_result(
                    self._pending_fen,
                    res,
                    (time.perf_counter() - self._pending_start) * 1000.0,
                )
            finally:
                self._pending_future = None
                self._pending_fen = None
        return self.best_move_uci, self.eval_str

    def get_details(self) -> dict:
        """Return full cached Stockfish/fallback evaluation metadata for UI rendering."""
        return {
            "best_move_uci": self.best_move_uci,
            "best_move_san": self.best_move_san,
            "pv_san": self.pv_san,
            "depth": self.search_depth,
            "eval_cp": self.eval_score_cp,
            "eval_str": self.eval_str,
            "latency_ms": self.last_latency_ms,
            "using_stockfish": self.using_stockfish,
        }

    def close(self) -> None:
        """Cleanly shut down Stockfish subprocess and worker pool."""
        self._executor.shutdown(wait=False)
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None
