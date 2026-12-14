"""Temporal consensus buffer, FEN builder, and python-chess legal move & anomaly engine."""

from __future__ import annotations

import collections
from typing import Any, Optional

import chess

import config


def _board_to_grid(board: chess.Board) -> list[list[Optional[str]]]:
    """Convert a python-chess Board into an 8x8 [row][col] FEN-char grid (row 0 = rank 8)."""
    grid: list[list[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
    for sq, piece in board.piece_map().items():
        rank = chess.square_rank(sq)  # 0 (rank 1) .. 7 (rank 8)
        file_idx = chess.square_file(sq)  # 0 (a) .. 7 (h)
        row = 7 - rank
        grid[row][file_idx] = piece.symbol()
    return grid


def _board_fen_to_grid(board_fen: str) -> list[list[Optional[str]]]:
    """Parse piece-placement FEN (first field) into an 8x8 [row][col] grid."""
    grid: list[list[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
    ranks = board_fen.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid board FEN: '{board_fen}'")
    for r, rank_str in enumerate(ranks):
        c = 0
        for ch in rank_str:
            if ch.isdigit():
                c += int(ch)
            else:
                if c < 8:
                    grid[r][c] = ch
                c += 1
    return grid


def _sq_rc(sq: chess.Square) -> tuple[int, int]:
    """Convert chess.Square (0..63) to (row, col) with row 0 = rank 8."""
    return 7 - chess.square_rank(sq), chess.square_file(sq)


def _rc_name(row: int, col: int) -> str:
    """Convert (row, col) to algebraic square name."""
    return f"{chr(ord('a') + col)}{8 - row}"


class ChessStateValidator:
    """Smooths frame-level piece predictions and validates board transitions against chess rules."""

    def __init__(self, starting_fen: str = chess.STARTING_FEN) -> None:
        self.starting_fen = starting_fen
        self.board = chess.Board(starting_fen)
        self.observation_buffer: collections.deque[str] = collections.deque(
            maxlen=config.CONSENSUS_BUFFER_SIZE
        )
        self._frame_buffer: collections.deque[
            tuple[list[list[Optional[str]]], Optional[list[list[float]]], Any]
        ] = collections.deque(maxlen=config.CONSENSUS_BUFFER_SIZE)
        self.active_anomalies: list[str] = []
        self.last_valid_move_uci: Optional[str] = None
        self.last_status: str = "STABILIZING"
        self._last_stable_obs_grid: Optional[list[list[Optional[str]]]] = None
        self._last_stable_obs_fen: Optional[str] = None
        self._saw_occlusion_since_sync: bool = False
        self._divergent_fen: Optional[str] = None
        self._divergent_streak: int = 0
        self._illegal_sig: Optional[str] = None
        self._illegal_streak: int = 0
        self._straddle_streak: int = 0
        self._turn_ambiguous_after_resync: bool = False

    def reset(self, starting_fen: Optional[str] = None) -> None:
        """Reset chess game state and temporal buffers."""
        fen = starting_fen or self.starting_fen
        self.board = chess.Board(fen)
        self.observation_buffer.clear()
        self._frame_buffer.clear()
        self.active_anomalies = []
        self.last_valid_move_uci = None
        self.last_status = "STABILIZING"
        self._last_stable_obs_grid = None
        self._last_stable_obs_fen = None
        self._saw_occlusion_since_sync = False
        self._divergent_fen = None
        self._divergent_streak = 0
        self._illegal_sig = None
        self._illegal_streak = 0
        self._straddle_streak = 0
        self._turn_ambiguous_after_resync = False

    def grid_to_board_fen(self, grid: list[list[Optional[str]]]) -> str:
        """Convert an 8x8 [row][col] piece grid into the piece-placement FEN field."""
        ranks: list[str] = []
        for row in grid:
            empty_count = 0
            rank_chars: list[str] = []
            for cell in row:
                if cell is None:
                    empty_count += 1
                else:
                    if empty_count > 0:
                        rank_chars.append(str(empty_count))
                        empty_count = 0
                    rank_chars.append(cell)
            if empty_count > 0:
                rank_chars.append(str(empty_count))
            ranks.append("".join(rank_chars))
        return "/".join(ranks)

    def _compute_temporal_consensus(
        self,
    ) -> Optional[tuple[list[list[Optional[str]]], Optional[list[list[float]]], Any]]:
        """Aggregate last K frames per square using vote + confidence weighting.

        Returns None if buffer is not yet full or if any square fails to meet
        SQUARE_CONSENSUS_MIN_VOTES.
        """
        if len(self._frame_buffer) < config.CONSENSUS_BUFFER_SIZE:
            return None

        # Fast path: identical board FEN across all buffered frames
        if len(set(self.observation_buffer)) == 1:
            return self._frame_buffer[-1]

        consensus_grid: list[list[Optional[str]]] = [[None for _ in range(8)] for _ in range(8)]
        has_conf = all(item[1] is not None for item in self._frame_buffer)
        consensus_conf: Optional[list[list[float]]] = (
            [[0.0 for _ in range(8)] for _ in range(8)] if has_conf else None
        )
        latest_candidates = self._frame_buffer[-1][2]

        for r in range(8):
            for c in range(8):
                votes: dict[Optional[str], int] = {}
                conf_sums: dict[Optional[str], float] = {}
                for grid, conf_grid, _ in self._frame_buffer:
                    val = grid[r][c]
                    votes[val] = votes.get(val, 0) + 1
                    score = conf_grid[r][c] if (conf_grid is not None and val is not None) else 0.5
                    conf_sums[val] = conf_sums.get(val, 0.0) + float(score)

                best_val, best_count = max(
                    votes.items(),
                    key=lambda kv: (kv[1], conf_sums[kv[0]]),
                )
                if best_count < config.SQUARE_CONSENSUS_MIN_VOTES:
                    return None
                consensus_grid[r][c] = best_val
                if consensus_conf is not None and best_val is not None:
                    consensus_conf[r][c] = conf_sums[best_val] / float(best_count)

        return consensus_grid, consensus_conf, latest_candidates

    def find_matching_legal_move(
        self,
        observed_board_fen: str,
        conf_grid: Optional[list[list[float]]] = None,
        square_candidates: Any = None,
    ) -> Optional[chess.Move]:
        """Match observed board FEN to a legal move with occlusion/confusion tolerance."""
        # 1. Exact legal move match
        for move in self.board.legal_moves:
            temp_board = self.board.copy(stack=False)
            temp_board.push(move)
            if temp_board.board_fen() == observed_board_fen:
                return move

        obs_grid = _board_fen_to_grid(observed_board_fen)

        # 2. 1-square YOLO dropout / occlusion tolerance (63/64 squares match)
        if config.ENABLE_ONE_SQUARE_TOLERANCE:
            one_sq_matches: list[chess.Move] = []
            for move in self.board.legal_moves:
                temp_board = self.board.copy(stack=False)
                temp_board.push(move)
                temp_grid = _board_to_grid(temp_board)

                from_r, from_c = _sq_rc(move.from_square)
                to_r, to_c = _sq_rc(move.to_square)

                # Origin must appear empty; destination must show expected moved/promoted piece
                if obs_grid[from_r][from_c] is not None:
                    continue
                if obs_grid[to_r][to_c] != temp_grid[to_r][to_c]:
                    continue

                mismatches = 0
                for r in range(8):
                    for c in range(8):
                        if temp_grid[r][c] != obs_grid[r][c]:
                            mismatches += 1
                            if mismatches > 1:
                                break
                    if mismatches > 1:
                        break

                if mismatches <= 1:
                    one_sq_matches.append(move)

            if len(one_sq_matches) == 1:
                return one_sq_matches[0]

        # 3. Single moved-piece class confusion tolerance (only when low-confidence / candidate hit)
        if config.ENABLE_CONFUSION_TOLERANCE and conf_grid is not None:
            confusion_matches: list[chess.Move] = []
            for move in self.board.legal_moves:
                if move.promotion is not None:
                    continue
                temp_board = self.board.copy(stack=False)
                temp_board.push(move)
                temp_grid = _board_to_grid(temp_board)

                from_r, from_c = _sq_rc(move.from_square)
                to_r, to_c = _sq_rc(move.to_square)
                if obs_grid[from_r][from_c] is not None:
                    continue

                obs_dest = obs_grid[to_r][to_c]
                exp_dest = temp_grid[to_r][to_c]
                if obs_dest is None or exp_dest is None:
                    continue
                # Must be same color
                if obs_dest.isupper() != exp_dest.isupper():
                    continue

                # Only tolerate if YOLO confidence on destination was modest OR expected piece was a runner-up
                dest_conf = conf_grid[to_r][to_c]
                runner_up_hit = False
                if square_candidates is not None:
                    runner_up_hit = any(
                        cand_ch == exp_dest for cand_ch, _ in square_candidates[to_r][to_c]
                    )
                if dest_conf >= config.CONFUSION_HIGH_CONF_CUTOFF and not runner_up_hit:
                    continue

                diff_coords = [
                    (r, c)
                    for r in range(8)
                    for c in range(8)
                    if temp_grid[r][c] != obs_grid[r][c]
                ]
                if diff_coords == [(to_r, to_c)]:
                    confusion_matches.append(move)

            if len(confusion_matches) == 1:
                return confusion_matches[0]

        # 4. Arm/sleeve partial-occlusion fallback (up to N missing static pieces, 0 false pieces)
        max_missing = getattr(config, "MAX_OCCLUDED_MISSING_SQUARES", 0)
        if max_missing > 1:
            occluded_matches: list[chess.Move] = []
            for move in self.board.legal_moves:
                temp_board = self.board.copy(stack=False)
                temp_board.push(move)
                temp_grid = _board_to_grid(temp_board)

                from_r, from_c = _sq_rc(move.from_square)
                to_r, to_c = _sq_rc(move.to_square)
                if obs_grid[from_r][from_c] is not None:
                    continue
                if obs_grid[to_r][to_c] != temp_grid[to_r][to_c]:
                    continue

                missing_count = 0
                invalid_diff = False
                for r in range(8):
                    for c in range(8):
                        if temp_grid[r][c] != obs_grid[r][c]:
                            # Only tolerate occluded (missing) squares, never wrong/unexpected pieces
                            if obs_grid[r][c] is None and temp_grid[r][c] is not None:
                                missing_count += 1
                                if missing_count > max_missing:
                                    invalid_diff = True
                                    break
                            else:
                                invalid_diff = True
                                break
                    if invalid_diff:
                        break

                if not invalid_diff and missing_count <= max_missing:
                    occluded_matches.append(move)

            if len(occluded_matches) == 1:
                return occluded_matches[0]

        # 4b. Edge-rank sleeve/arm occlusion fallback (center ranks 3..6 must match 100%,
        # edge ranks 1,2,7,8 tolerate occluded None or same-color back-rank confusion,
        # guarded by minimum piece conservation so severely clipped frames don't trigger false moves)
        curr_piece_count = len(self.board.piece_map())
        obs_piece_count = sum(1 for r in range(8) for c in range(8) if obs_grid[r][c] is not None)
        if obs_piece_count >= max(8, curr_piece_count // 2):
            edge_occluded_matches: list[chess.Move] = []
            for move in self.board.legal_moves:
                temp_board = self.board.copy(stack=False)
                temp_board.push(move)
                temp_grid = _board_to_grid(temp_board)

                from_r, from_c = _sq_rc(move.from_square)
                to_r, to_c = _sq_rc(move.to_square)
                if obs_grid[from_r][from_c] is not None:
                    continue
                if obs_grid[to_r][to_c] != temp_grid[to_r][to_c]:
                    continue

                valid = True
                for r in range(8):
                    for c in range(8):
                        tv, ov = temp_grid[r][c], obs_grid[r][c]
                        if tv != ov:
                            if 2 <= r <= 5:
                                valid = False
                                break
                            # On edge rows {0, 1, 6, 7}: allow missing (None) or back-rank same-color
                            if ov is None and tv is not None:
                                continue
                            if r in (0, 7) and ov is not None and tv is not None and ov.isupper() == tv.isupper():
                                continue
                            valid = False
                            break
                    if not valid:
                        break

                if valid:
                    edge_occluded_matches.append(move)

            if len(edge_occluded_matches) == 1:
                return edge_occluded_matches[0]

        # 5. Transition-delta fallback against last confirmed observation grid
        # Compensates for persistent static back-rank misclassifications on out-of-domain boards
        if self._last_stable_obs_grid is not None:
            prev_grid = self._last_stable_obs_grid
            changed_coords = {
                (r, c)
                for r in range(8)
                for c in range(8)
                if obs_grid[r][c] != prev_grid[r][c]
            }
            if 1 <= len(changed_coords) <= 4:
                delta_matches: list[chess.Move] = []
                for move in self.board.legal_moves:
                    temp_board = self.board.copy(stack=False)
                    temp_board.push(move)
                    temp_grid = _board_to_grid(temp_board)

                    from_r, from_c = _sq_rc(move.from_square)
                    to_r, to_c = _sq_rc(move.to_square)
                    if obs_grid[from_r][from_c] is not None:
                        continue
                    obs_dest = obs_grid[to_r][to_c]
                    exp_dest = temp_grid[to_r][to_c]
                    if obs_dest is None or exp_dest is None:
                        continue
                    if obs_dest.isupper() != exp_dest.isupper():
                        continue
                    if move.promotion is not None and obs_dest != exp_dest:
                        continue

                    footprint = {(from_r, from_c), (to_r, to_c)}
                    if self.board.is_castling(move):
                        rank_r = from_r
                        if chess.square_file(move.to_square) == 6:
                            footprint.update({(rank_r, 7), (rank_r, 5)})
                        else:
                            footprint.update({(rank_r, 0), (rank_r, 3)})
                    elif self.board.is_en_passant(move):
                        footprint.add((from_r, to_c))

                    if not changed_coords.issubset(footprint):
                        continue
                    if (from_r, from_c) not in changed_coords and (to_r, to_c) not in changed_coords:
                        continue
                    delta_matches.append(move)

                if len(delta_matches) == 1:
                    return delta_matches[0]

        return None

    @staticmethod
    def _grids_match_edge_occluded(
        target_grid: list[list[Optional[str]]],
        obs_grid: list[list[Optional[str]]],
        visual_occupancy: Optional[list[list[bool]]] = None,
    ) -> bool:
        """Compare target and observed grids while tolerating occluded/confused edge ranks."""
        for r in range(8):
            for c in range(8):
                tv, ov = target_grid[r][c], obs_grid[r][c]
                if tv == ov:
                    continue
                if 2 <= r <= 5:
                    return False
                if ov is None and tv is not None:
                    if r in (1, 6) and visual_occupancy is not None and not visual_occupancy[r][c]:
                        return False
                    continue
                if r in (0, 7) and ov is not None and tv is not None and ov.isupper() == tv.isupper():
                    continue
                return False
        return True

    def find_matching_legal_sequence(
        self,
        observed_board_fen: str,
        conf_grid: Optional[list[list[float]]] = None,
        square_candidates: Any = None,
        visual_occupancy: Optional[list[list[bool]]] = None,
    ) -> Optional[list[chess.Move]]:
        """Attempt 1-ply match, then unique 2-ply catch-up when hands occlude a fast reply."""
        single = self.find_matching_legal_move(
            observed_board_fen,
            conf_grid=conf_grid,
            square_candidates=square_candidates,
        )
        if single is not None:
            return [single]

        if not getattr(config, "ENABLE_TWO_PLY_CATCHUP", False):
            return None

        obs_grid = _board_fen_to_grid(observed_board_fen)
        curr_grid = _board_to_grid(self.board)

        curr_piece_count = len(self.board.piece_map())
        obs_piece_count = sum(1 for r in range(8) for c in range(8) if obs_grid[r][c] is not None)
        if obs_piece_count < max(8, curr_piece_count // 2):
            return None

        # Require visible change on both sides so single-move illegal plays never trigger 2-ply catch-up
        white_changed = False
        black_changed = False
        for r in range(8):
            for c in range(8):
                cv_val, ov_val = curr_grid[r][c], obs_grid[r][c]
                if cv_val != ov_val and ov_val is not None:
                    if ov_val.isupper():
                        white_changed = True
                    else:
                        black_changed = True
        if not (white_changed and black_changed):
            return None

        def _candidate_moves(board: chess.Board) -> list[chess.Move]:
            cands: list[chess.Move] = []
            for m in board.legal_moves:
                fr, fc = _sq_rc(m.from_square)
                tr, tc = _sq_rc(m.to_square)
                if obs_grid[fr][fc] is None and obs_grid[tr][tc] is not None:
                    cands.append(m)
            return cands

        matched_targets: dict[str, list[chess.Move]] = {}

        for m1 in _candidate_moves(self.board):
            b1 = self.board.copy(stack=False)
            b1.push(m1)
            for m2 in _candidate_moves(b1):
                b2 = b1.copy(stack=False)
                b2.push(m2)
                if self._grids_match_edge_occluded(
                    _board_to_grid(b2), obs_grid, visual_occupancy=visual_occupancy
                ):
                    matched_targets.setdefault(b2.board_fen(), [m1, m2])
                    if len(matched_targets) > 1:
                        return None

        if len(matched_targets) == 1:
            return next(iter(matched_targets.values()))

        # Optional 3-ply catch-up when 3 rapid moves occurred during one occlusion
        if getattr(config, "ENABLE_THREE_PLY_CATCHUP", False) and len(matched_targets) == 0:
            matched_3ply: dict[str, list[chess.Move]] = {}
            cands1 = _candidate_moves(self.board)[:10]
            for m1 in cands1:
                b1 = self.board.copy(stack=False)
                b1.push(m1)
                for m2 in _candidate_moves(b1)[:10]:
                    b2 = b1.copy(stack=False)
                    b2.push(m2)
                    for m3 in _candidate_moves(b2)[:10]:
                        b3 = b2.copy(stack=False)
                        b3.push(m3)
                        if self._grids_match_edge_occluded(
                            _board_to_grid(b3), obs_grid, visual_occupancy=visual_occupancy
                        ):
                            matched_3ply.setdefault(b3.board_fen(), [m1, m2, m3])
                            if len(matched_3ply) > 1:
                                return None
            if len(matched_3ply) == 1:
                return next(iter(matched_3ply.values()))

        return None

    def _reconcile_obs_with_board_priors(
        self,
        obs_grid: list[list[Optional[str]]],
        square_candidates: Any = None,
        visual_occupancy: Optional[list[list[bool]]] = None,
        square_changed: Optional[list[list[bool]]] = None,
    ) -> list[list[Optional[str]]]:
        """Filter impossible sensor dropouts, border slips, and same-color in-place swaps."""
        curr_grid = _board_to_grid(self.board)
        reconciled = [row[:] for row in obs_grid]

        # 1. Preserve squares whose image appearance matches the confirmed reference board
        if square_changed is not None:
            for r in range(8):
                for c in range(8):
                    cv = curr_grid[r][c]
                    ov = reconciled[r][c]
                    if ov == cv or square_changed[r][c]:
                        continue
                    if cv is not None and (visual_occupancy is None or visual_occupancy[r][c]):
                        reconciled[r][c] = cv
                    elif cv is None and (visual_occupancy is None or not visual_occupancy[r][c]):
                        reconciled[r][c] = None

        # 2. Revert impossible in-place same-color class confusions when no origin vacated that class
        vacated_by_class: set[str] = {
            curr_grid[rr][cc]
            for rr in range(8)
            for cc in range(8)
            if curr_grid[rr][cc] is not None and reconciled[rr][cc] is None
        }
        for r in range(8):
            for c in range(8):
                cv = curr_grid[r][c]
                ov = reconciled[r][c]
                if cv is None or ov is None or cv == ov:
                    continue
                if cv.isupper() == ov.isupper() and ov not in vacated_by_class:
                    reconciled[r][c] = cv

        # 3. Restore border-slipped pieces when square_candidates keeps a hit on the origin square
        if square_candidates is not None:
            for r in range(8):
                for c in range(8):
                    cv = curr_grid[r][c]
                    if cv is None or reconciled[r][c] is not None:
                        continue
                    has_cand = any(ch == cv for ch, _ in square_candidates[r][c])
                    if not has_cand:
                        continue
                    # Check 4-connected neighbors for the misplaced same-piece detection
                    for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and reconciled[nr][nc] == cv:
                            is_legal_step = chess.Move(
                                chess.square(c, 7 - r), chess.square(nc, 7 - nr)
                            ) in self.board.legal_moves
                            if not is_legal_step or (
                                curr_grid[nr][nc] is not None
                                and curr_grid[nr][nc].isupper() == cv.isupper()  # type: ignore[union-attr]
                            ):
                                reconciled[r][c] = cv
                                reconciled[nr][nc] = curr_grid[nr][nc]
                                break

        # 4. Enforce King conservation and block phantom King teleports into occupied squares
        for king_sym in ("K", "k"):
            curr_king = next(
                ((r, c) for r in range(8) for c in range(8) if curr_grid[r][c] == king_sym),
                None,
            )
            if curr_king is None:
                continue
            kr, kc = curr_king
            if reconciled[kr][kc] == king_sym:
                continue

            locs = [(r, c) for r in range(8) for c in range(8) if reconciled[r][c] == king_sym]
            restore_king = False
            if not locs:
                if (
                    reconciled[kr][kc] is None
                    or reconciled[kr][kc].isupper() == king_sym.isupper()  # type: ignore[union-attr]
                ) and not (
                    square_changed is not None
                    and square_changed[kr][kc]
                    and visual_occupancy is not None
                    and not visual_occupancy[kr][kc]
                ):
                    restore_king = True
            elif len(locs) == 1:
                kr2, kc2 = locs[0]
                mv_king = chess.Move(chess.square(kc, 7 - kr), chess.square(kc2, 7 - kr2))
                same_color_occupied = (
                    curr_grid[kr2][kc2] is not None
                    and curr_grid[kr2][kc2].isupper() == king_sym.isupper()  # type: ignore[union-attr]
                )
                king_not_legal = mv_king not in self.board.legal_moves and not (
                    self._turn_ambiguous_after_resync
                )
                still_occupied_home = (
                    visual_occupancy is not None and visual_occupancy[kr][kc]
                ) or (square_changed is not None and not square_changed[kr][kc])
                if same_color_occupied or (king_not_legal and (curr_grid[kr2][kc2] is not None or still_occupied_home)):
                    restore_king = True

            if restore_king:
                reconciled[kr][kc] = king_sym
                for r2, c2 in locs:
                    if (r2, c2) != (kr, kc):
                        reconciled[r2][c2] = curr_grid[r2][c2]

        return reconciled

    def _is_move_visually_supported(
        self,
        moves: list[chess.Move],
        square_candidates: Any = None,
        square_changed: Optional[list[list[bool]]] = None,
        grid_score: Optional[float] = None,
    ) -> bool:
        """Reject phantom single-move hallucinations when image pixels confirm neither square changed."""
        if len(moves) != 1 or square_changed is None:
            return True
        if grid_score is not None and grid_score < 12.0:
            return True
        mv = moves[0]
        fr, fc = _sq_rc(mv.from_square)
        tr, tc = _sq_rc(mv.to_square)
        if not square_changed[fr][fc] and not square_changed[tr][tc]:
            return False
        if not square_changed[fr][fc] and square_candidates is not None:
            piece = self.board.piece_at(mv.from_square)
            if piece is not None and any(ch == piece.symbol() for ch, _ in square_candidates[fr][fc]):
                return False
        return True

    def _build_patched_grid_for_resync(
        self,
        obs_grid: list[list[Optional[str]]],
        visual_occupancy: Optional[list[list[bool]]] = None,
        square_changed: Optional[list[list[bool]]] = None,
    ) -> list[list[Optional[str]]]:
        """Reconstruct a rule-consistent 8x8 grid using visual occupancy and back-rank priors."""
        patched = [row[:] for row in obs_grid]
        curr_grid = _board_to_grid(self.board)

        # Resolve illegal back-rank pawns and count current observations per side
        w_pieces, b_pieces = 0, 0
        w_pawns, b_pawns = 0, 0
        for r in range(8):
            for c in range(8):
                ov = patched[r][c]
                if ov in ("P", "p") and r in (0, 7):
                    cv = curr_grid[r][c]
                    if cv is not None and cv not in ("P", "p", "K", "k") and cv.isupper() == ov.isupper():
                        ov = cv
                    else:
                        ov = "B" if ov.isupper() else "b"
                    patched[r][c] = ov
                if ov is not None:
                    if ov.isupper():
                        w_pieces += 1
                        w_pawns += int(ov == "P")
                    else:
                        b_pieces += 1
                        b_pawns += int(ov == "p")

        # Preserve pieces on visually unchanged/occupied squares OR unattacked home squares whose piece
        # neither moved elsewhere nor could have been captured (prevents white-on-white Rank1/2 drops).
        black_across = any(
            patched[rr][cc] is not None and patched[rr][cc].islower()
            for rr in range(4, 8)
            for cc in range(8)
        )
        white_across = any(
            patched[rr][cc] is not None and patched[rr][cc].isupper()
            for rr in range(0, 4)
            for cc in range(8)
        )
        gained_non_pawn: set[str] = {
            patched[rr][cc]
            for rr in range(8)
            for cc in range(8)
            if patched[rr][cc] is not None
            and patched[rr][cc] not in ("P", "p")
            and curr_grid[rr][cc] != patched[rr][cc]
        }
        curr_w_total = sum(1 for r in range(8) for c in range(8) if curr_grid[r][c] is not None and curr_grid[r][c].isupper())
        curr_b_total = sum(1 for r in range(8) for c in range(8) if curr_grid[r][c] is not None and curr_grid[r][c].islower())

        for r in (0, 7, 1, 6, 2, 3, 4, 5):
            for c in range(8):
                if patched[r][c] is not None:
                    continue
                cv = curr_grid[r][c]
                if cv is None:
                    continue
                is_occ = bool(visual_occupancy[r][c]) if visual_occupancy is not None else False
                is_unchanged = bool(
                    square_changed is not None
                    and not square_changed[r][c]
                    and (visual_occupancy is None or visual_occupancy[r][c])
                )
                if cv in ("P", "p"):
                    # Preserve an unmoved home-rank pawn when files [c-1..c+1] show no forward pawn
                    # advance/capture and opposing pieces have not crossed into that half of the board.
                    pawn_file_quiet = all(
                        patched[mr][mc] != cv or curr_grid[mr][mc] == cv
                        for mr in range(2, 6)
                        for mc in range(max(0, c - 1), min(8, c + 2))
                    )
                    unattacked_home = pawn_file_quiet and (
                        (cv == "P" and r == 6 and not black_across and w_pieces < curr_w_total)
                        or (cv == "p" and r == 1 and not white_across and b_pieces < curr_b_total)
                    )
                else:
                    unattacked_home = cv not in gained_non_pawn and (
                        (cv.isupper() and r in (6, 7) and not black_across and w_pieces < curr_w_total)
                        or (cv.islower() and r in (0, 1) and not white_across and b_pieces < curr_b_total)
                    )
                if not (is_occ or is_unchanged or unattacked_home):
                    continue
                if cv.isupper():
                    if w_pieces >= 16 or (cv == "P" and w_pawns >= 8):
                        continue
                    w_pieces += 1
                    w_pawns += int(cv == "P")
                else:
                    if b_pieces >= 16 or (cv == "p" and b_pawns >= 8):
                        continue
                    b_pieces += 1
                    b_pawns += int(cv == "p")
                patched[r][c] = cv

        # Ensure exactly one King per side and block phantom King teleports into occupied squares
        for king_sym, fallback_sym in (("K", "Q"), ("k", "q")):
            curr_king = next(
                ((r, c) for r in range(8) for c in range(8) if curr_grid[r][c] == king_sym),
                None,
            )
            locs = [(r, c) for r in range(8) for c in range(8) if patched[r][c] == king_sym]
            if curr_king is not None and patched[curr_king[0]][curr_king[1]] != king_sym:
                kr, kc = curr_king
                home_occ = bool(visual_occupancy[kr][kc]) if visual_occupancy is not None else False
                home_unchanged = bool(square_changed is not None and not square_changed[kr][kc])
                teleported_to_occupied = bool(locs) and all(
                    curr_grid[r2][c2] is not None
                    and curr_grid[r2][c2] != king_sym
                    and curr_grid[r2][c2].isupper() == king_sym.isupper()  # type: ignore[union-attr]
                    for r2, c2 in locs
                )
                if (not locs) or home_occ or home_unchanged or teleported_to_occupied:
                    if patched[kr][kc] is None or patched[kr][kc].isupper() == king_sym.isupper():  # type: ignore[union-attr]
                        patched[kr][kc] = king_sym
                        for r2, c2 in locs:
                            if (r2, c2) != (kr, kc):
                                cv2 = curr_grid[r2][c2]
                                if cv2 is not None and cv2 != king_sym and cv2.isupper() == king_sym.isupper():
                                    patched[r2][c2] = cv2
                                else:
                                    patched[r2][c2] = fallback_sym
                        locs = [(kr, kc)]

            if not locs and curr_king is not None and patched[curr_king[0]][curr_king[1]] is None:
                patched[curr_king[0]][curr_king[1]] = king_sym
            elif len(locs) > 1:
                keep = next(((r, c) for r, c in locs if curr_grid[r][c] == king_sym), locs[0])
                for r, c in locs:
                    if (r, c) == keep:
                        continue
                    cv = curr_grid[r][c]
                    if cv is not None and cv != king_sym and cv.isupper() == king_sym.isupper():
                        patched[r][c] = cv
                    else:
                        patched[r][c] = fallback_sym

        return patched

    def _should_force_resync(
        self,
        obs_grid: list[list[Optional[str]]],
        grid_score: Optional[float] = None,
        visual_occupancy: Optional[list[list[bool]]] = None,
        square_changed: Optional[list[list[bool]]] = None,
    ) -> bool:
        """Return True when post-occlusion multi-move divergence warrants forced resync."""
        if not getattr(config, "ENABLE_FORCED_RESYNC", False):
            return False
        if not self._saw_occlusion_since_sync:
            return False
        if self._divergent_streak < getattr(config, "RESYNC_STABLE_FRAMES", 4):
            return False
        if grid_score is not None and grid_score < 12.0:
            return False
        curr_total = len(self.board.piece_map())
        if visual_occupancy is not None:
            occ_cnt = sum(1 for row in visual_occupancy for cell in row if cell)
            if occ_cnt > max(42, curr_total + 10):
                return False

        raw_obs_total = sum(1 for r in range(8) for c in range(8) if obs_grid[r][c] is not None)
        if raw_obs_total < max(16, (curr_total * 55) // 100):
            return False

        # Check raw YOLO observations (before visual_occupancy backfill) for 1-rank-shifted grids
        if all(c is None for c in obs_grid[7]) and any(
            obs_grid[6][c] in ("K", "Q", "R") for c in range(8)
        ):
            return False
        if all(c is None for c in obs_grid[0]) and any(
            obs_grid[1][c] in ("k", "q", "r") for c in range(8)
        ):
            return False

        # Evaluate conservation after preserving visually occupied/unchanged pieces
        patched = self._build_patched_grid_for_resync(
            obs_grid, visual_occupancy=visual_occupancy, square_changed=square_changed
        )
        curr_grid = _board_to_grid(self.board)
        white_changed = False
        black_changed = False
        center_changes = 0
        total_changes = 0
        w_pieces, b_pieces = 0, 0
        w_pawns, b_pawns = 0, 0

        for r in range(8):
            for c in range(8):
                pv = patched[r][c]
                cv = curr_grid[r][c]
                if pv is not None:
                    if pv.isupper():
                        w_pieces += 1
                        if pv == "P":
                            w_pawns += 1
                    else:
                        b_pieces += 1
                        if pv == "p":
                            b_pawns += 1
                if pv != cv and pv is not None:
                    total_changes += 1
                    if pv.isupper():
                        white_changed = True
                    else:
                        black_changed = True
                    if 2 <= r <= 5:
                        center_changes += 1

        if w_pieces > 16 or b_pieces > 16 or w_pawns > 8 or b_pawns > 8:
            return False
        # Piece-conservation guard: losing >5 pieces even after visual occupancy preservation
        # indicates camera clipping or arm occlusion — refuse to emit a disjoint partial board.
        if (curr_total - (w_pieces + b_pieces)) > 5:
            return False
        # Require multi-side divergence with real center or >=3 piece changes (never auto-resync 1-piece illegal moves)
        return (white_changed and black_changed and (center_changes >= 1 or total_changes >= 3)) or center_changes >= 3

    def _force_resync_board(
        self,
        obs_grid: list[list[Optional[str]]],
        visual_occupancy: Optional[list[list[bool]]] = None,
        square_changed: Optional[list[list[bool]]] = None,
    ) -> bool:
        """Reconstruct a legal chess.Board from obs_grid while preserving visually occluded pieces."""
        patched = self._build_patched_grid_for_resync(
            obs_grid, visual_occupancy=visual_occupancy, square_changed=square_changed
        )

        board_fen = self.grid_to_board_fen(patched)
        # Infer castling rights from current board & piece placement
        castling = ""
        if patched[7][4] == "K":
            if patched[7][7] == "R" and self.board.has_kingside_castling_rights(chess.WHITE):
                castling += "K"
            if patched[7][0] == "R" and self.board.has_queenside_castling_rights(chess.WHITE):
                castling += "Q"
        if patched[0][4] == "k":
            if patched[0][7] == "r" and self.board.has_kingside_castling_rights(chess.BLACK):
                castling += "k"
            if patched[0][0] == "r" and self.board.has_queenside_castling_rights(chess.BLACK):
                castling += "q"
        castling = castling or "-"

        # Choose likely turn order: if both sides changed (even plies missed), keep current turn first;
        # otherwise alternate turn first. Also flag _turn_ambiguous_after_resync so next move resolves turn.
        curr_grid_b = _board_to_grid(self.board)
        w_chg = any(obs_grid[r][c] != curr_grid_b[r][c] and (obs_grid[r][c] or "").isupper() for r in range(8) for c in range(8))
        b_chg = any(obs_grid[r][c] != curr_grid_b[r][c] and (obs_grid[r][c] or "").islower() for r in range(8) for c in range(8))
        cur_t = "w" if self.board.turn == chess.WHITE else "b"
        alt_t = "b" if self.board.turn == chess.WHITE else "w"
        turn_order = (cur_t, alt_t) if (w_chg and b_chg) else (alt_t, cur_t)

        for turn_char in turn_order:
            candidate_fen = f"{board_fen} {turn_char} {castling} - 0 {self.board.fullmove_number}"
            try:
                cand_board = chess.Board(candidate_fen)
                if cand_board.is_valid():
                    self.board = cand_board
                    self.last_valid_move_uci = None
                    self.active_anomalies = []
                    self._last_stable_obs_grid = [row[:] for row in obs_grid]
                    self._last_stable_obs_fen = self.grid_to_board_fen(obs_grid)
                    self._saw_occlusion_since_sync = False
                    self._divergent_fen = None
                    self._divergent_streak = 0
                    self._illegal_sig = None
                    self._illegal_streak = 0
                    self._turn_ambiguous_after_resync = not cand_board.is_check()
                    return True
            except ValueError:
                continue
        return False

    def force_resync(self) -> bool:
        """Manually resync the digital board to the latest consensus observation."""
        if not self._frame_buffer:
            return False
        latest_grid = self._frame_buffer[-1][0]
        return self._force_resync_board(latest_grid)

    @staticmethod
    def _is_plausible_starting_baseline(
        obs_grid: list[list[Optional[str]]], board: chess.Board
    ) -> bool:
        """Accept initial starting board when only back-rank pieces are occluded/confused."""
        if board.ply() != 0:
            return False
        exp_grid = _board_to_grid(board)
        # Middle ranks (rows 2..5) must be empty
        for r in range(2, 6):
            for c in range(8):
                if obs_grid[r][c] is not None:
                    return False
        # Require at least 10 of 16 pawns on ranks 2 and 7
        pawn_hits = sum(obs_grid[1][c] == "p" for c in range(8)) + sum(
            obs_grid[6][c] == "P" for c in range(8)
        )
        if pawn_hits < 10:
            return False
        # Back-rank discrepancies must be missing or same-color confusion (<= 10 squares)
        back_diffs = 0
        for r in (0, 7):
            for c in range(8):
                obs_v, exp_v = obs_grid[r][c], exp_grid[r][c]
                if obs_v != exp_v:
                    if obs_v is not None and exp_v is not None and obs_v.isupper() != exp_v.isupper():
                        return False
                    back_diffs += 1
        return back_diffs <= 10

    def _diagnose_illegal_transition(self, observed_board_fen: str) -> str:
        """Produce a specific diagnostic message explaining why the observed transition is illegal."""
        obs_grid = _board_fen_to_grid(observed_board_fen)
        flat = [cell for row in obs_grid for cell in row]

        # Check Kings
        if "K" not in flat:
            return "ILLEGAL POSITION: White King ('K') missing from board"
        if "k" not in flat:
            return "ILLEGAL POSITION: Black King ('k') missing from board"

        # Check if a pseudo-legal move matches (i.e. King left in check or moved into check)
        for move in self.board.pseudo_legal_moves:
            temp_board = self.board.copy(stack=False)
            temp_board.push(move)
            if temp_board.board_fen() == observed_board_fen and not self.board.is_legal(move):
                turn_name = "White" if self.board.turn == chess.WHITE else "Black"
                return (
                    f"ILLEGAL MOVE: {turn_name} left/moved King into check "
                    f"({move.uci()})"
                )

        # Check if the opposite side moved out of turn
        flipped_board = self.board.copy(stack=False)
        flipped_board.turn = not self.board.turn
        for move in flipped_board.legal_moves:
            temp_board = flipped_board.copy(stack=False)
            temp_board.push(move)
            if temp_board.board_fen() == observed_board_fen:
                wrong_side = "Black" if self.board.turn == chess.WHITE else "White"
                expected_side = "White" if self.board.turn == chess.WHITE else "Black"
                return (
                    f"ILLEGAL MOVE: {wrong_side} moved out of turn on "
                    f"{expected_side}'s turn ({move.uci()})"
                )

        # Report specific differing squares
        curr_grid = _board_to_grid(self.board)
        emptied: list[str] = []
        changed_or_filled: list[str] = []
        for r in range(8):
            for c in range(8):
                if curr_grid[r][c] != obs_grid[r][c]:
                    sq_name = _rc_name(r, c)
                    if curr_grid[r][c] is not None and obs_grid[r][c] is None:
                        emptied.append(sq_name)
                    else:
                        changed_or_filled.append(sq_name)

        if emptied and changed_or_filled:
            return (
                f"ILLEGAL MOVE: Invalid transition detected on squares "
                f"{','.join(emptied)} -> {','.join(changed_or_filled)}"
            )
        all_changed = emptied + changed_or_filled
        return f"ILLEGAL MOVE: Invalid board state on squares {', '.join(all_changed[:6])}"

    def _build_state_dict(self, status: str) -> dict[str, Any]:
        """Construct standardized state dictionary returned by update_state."""
        self.last_status = status
        return {
            "status": status,
            "fen": self.board.fen(),
            "board_fen": self.board.board_fen(),
            "turn": "White" if self.board.turn == chess.WHITE else "Black",
            "last_move_uci": self.last_valid_move_uci,
            "active_anomalies": list(self.active_anomalies),
            "is_check": self.board.is_check(),
            "is_game_over": self.board.is_game_over(),
        }

    def _enter_occlusion_state(self) -> dict[str, Any]:
        """Reset transient consensus buffers while a moving or stationary arm covers the board."""
        self.observation_buffer.clear()
        self._frame_buffer.clear()
        self._saw_occlusion_since_sync = True
        self._divergent_fen = None
        self._divergent_streak = 0
        self._illegal_sig = None
        self._illegal_streak = 0
        self._straddle_streak = 0
        # Clear transient physical alerts once a hand enters so UI stays accurate
        self.active_anomalies = [
            a for a in self.active_anomalies if not a.startswith("ANOMALY:")
        ]
        return self._build_state_dict("MOVING / HAND OCCLUSION")

    def _is_clear_illegal_move(self, observed_board_fen: str) -> bool:
        """Return True if obs represents a clear single-move illegal transition rather than sparse dropout."""
        obs_grid = _board_fen_to_grid(observed_board_fen)
        curr_grid = _board_to_grid(self.board)
        flat = [cell for row in obs_grid for cell in row]
        if "K" not in flat or "k" not in flat:
            return False
        emptied = sum(1 for r in range(8) for c in range(8) if curr_grid[r][c] is not None and obs_grid[r][c] is None)
        filled = sum(1 for r in range(8) for c in range(8) if curr_grid[r][c] is None and obs_grid[r][c] is not None)
        if emptied == 1 and filled == 1:
            return True
        for move in self.board.pseudo_legal_moves:
            tb = self.board.copy(stack=False)
            tb.push(move)
            if tb.board_fen() == observed_board_fen:
                return True
        flipped = self.board.copy(stack=False)
        flipped.turn = not self.board.turn
        for move in flipped.legal_moves:
            tb = flipped.copy(stack=False)
            tb.push(move)
            if tb.board_fen() == observed_board_fen:
                return True
        return False

    def update_state(
        self,
        grid: list[list[Optional[str]]],
        physical_anomalies: list[str],
        is_stable: bool,
        conf_grid: Optional[list[list[float]]] = None,
        square_candidates: Any = None,
        visual_occupancy: Optional[list[list[bool]]] = None,
        grid_score: Optional[float] = None,
        square_changed: Optional[list[list[bool]]] = None,
    ) -> dict[str, Any]:
        """Advance temporal state machine with latest observation and motion status."""
        # Rule 1: Motion gate
        if not is_stable:
            return self._enter_occlusion_state()

        # Rule 1b: Guard against stationary/slow arms resting over the board that pass optical flow
        if visual_occupancy is not None:
            occ_cnt = sum(1 for row in visual_occupancy for cell in row if cell)
            curr_cnt = len(self.board.piece_map())
            obs_cnt = sum(1 for row in grid for cell in row if cell is not None)
            if occ_cnt > max(44, curr_cnt + 12) and (
                obs_cnt < max(8, curr_cnt - 6)
                or len(physical_anomalies) > 0
                or (grid_score is not None and grid_score < 12.0)
            ):
                return self._enter_occlusion_state()

        # Rule 2: Knocked-over pieces always halt immediately; single-frame straddles require persistence
        has_knocked = any("Knocked-over" in a for a in physical_anomalies)
        if has_knocked:
            self.active_anomalies = list(physical_anomalies)
            return self._build_state_dict("PHYSICAL ANOMALY")
        if physical_anomalies:
            self._straddle_streak += 1
        else:
            self._straddle_streak = 0
        confirmed_physical = physical_anomalies if (physical_anomalies and self._straddle_streak >= 2) else []

        # Rule 3: Temporal consensus
        obs_fen = self.grid_to_board_fen(grid)
        self.observation_buffer.append(obs_fen)
        self._frame_buffer.append((grid, conf_grid, square_candidates))

        consensus = self._compute_temporal_consensus()
        if consensus is None:
            if confirmed_physical:
                self.active_anomalies = list(confirmed_physical)
                return self._build_state_dict("PHYSICAL ANOMALY")
            return self._build_state_dict("STABILIZING")

        consensus_grid, consensus_conf, consensus_cands = consensus
        consensus_fen = self.grid_to_board_fen(consensus_grid)

        # Rule 4: No change vs legal transition vs physical/illegal anomaly
        if consensus_fen == self.board.board_fen() or (
            self._last_stable_obs_fen is not None and consensus_fen == self._last_stable_obs_fen
        ):
            if confirmed_physical:
                self.active_anomalies = list(confirmed_physical)
                return self._build_state_dict("PHYSICAL ANOMALY")
            self.active_anomalies = []
            self._last_stable_obs_grid = [row[:] for row in consensus_grid]
            self._last_stable_obs_fen = consensus_fen
            self._saw_occlusion_since_sync = False
            self._divergent_fen = None
            self._divergent_streak = 0
            self._illegal_sig = None
            self._illegal_streak = 0
            return self._build_state_dict("VALID / READY")

        if self._is_plausible_starting_baseline(consensus_grid, self.board):
            if confirmed_physical:
                self.active_anomalies = list(confirmed_physical)
                return self._build_state_dict("PHYSICAL ANOMALY")
            self.active_anomalies = []
            self._last_stable_obs_grid = [row[:] for row in consensus_grid]
            self._last_stable_obs_fen = consensus_fen
            self._saw_occlusion_since_sync = False
            self._divergent_fen = None
            self._divergent_streak = 0
            self._illegal_sig = None
            self._illegal_streak = 0
            return self._build_state_dict("VALID / READY")

        moves = self.find_matching_legal_sequence(
            consensus_fen,
            conf_grid=consensus_conf,
            square_candidates=consensus_cands,
            visual_occupancy=visual_occupancy,
        )
        if not moves and self._turn_ambiguous_after_resync:
            # Resolve turn ambiguity after an earlier forced resync by checking the other side
            orig_turn = self.board.turn
            self.board.turn = not orig_turn
            alt_moves = self.find_matching_legal_sequence(
                consensus_fen,
                conf_grid=consensus_conf,
                square_candidates=consensus_cands,
                visual_occupancy=visual_occupancy,
            )
            if alt_moves:
                moves = alt_moves
            else:
                self.board.turn = orig_turn

        # Reject phantom legal moves (e.g. e1->f1 hallucination) when image pixels confirm no change
        if moves and not self._is_move_visually_supported(
            moves,
            square_candidates=consensus_cands,
            square_changed=square_changed,
            grid_score=grid_score,
        ):
            moves = None

        effective_grid = consensus_grid
        effective_fen = consensus_fen
        if not moves:
            # Reconcile sensor dropouts, border slips, and same-color class confusions against known board
            reconciled_grid = self._reconcile_obs_with_board_priors(
                consensus_grid,
                square_candidates=consensus_cands,
                visual_occupancy=visual_occupancy,
                square_changed=square_changed,
            )
            reconciled_fen = self.grid_to_board_fen(reconciled_grid)
            if reconciled_fen == self.board.board_fen():
                # Deviations were pure sensor noise on unchanged squares
                if confirmed_physical:
                    self.active_anomalies = list(confirmed_physical)
                    return self._build_state_dict("PHYSICAL ANOMALY")
                self.active_anomalies = []
                self._divergent_fen = None
                self._divergent_streak = 0
                self._illegal_sig = None
                self._illegal_streak = 0
                return self._build_state_dict("VALID / READY")

            if reconciled_fen != consensus_fen:
                effective_grid = reconciled_grid
                effective_fen = reconciled_fen
                moves = self.find_matching_legal_sequence(
                    reconciled_fen,
                    conf_grid=consensus_conf,
                    square_candidates=consensus_cands,
                    visual_occupancy=visual_occupancy,
                )
                if not moves and self._turn_ambiguous_after_resync:
                    orig_turn = self.board.turn
                    self.board.turn = not orig_turn
                    alt_moves = self.find_matching_legal_sequence(
                        reconciled_fen,
                        conf_grid=consensus_conf,
                        square_candidates=consensus_cands,
                        visual_occupancy=visual_occupancy,
                    )
                    if alt_moves:
                        moves = alt_moves
                    else:
                        self.board.turn = orig_turn
                if moves and not self._is_move_visually_supported(
                    moves,
                    square_candidates=consensus_cands,
                    square_changed=square_changed,
                    grid_score=grid_score,
                ):
                    moves = None

        if moves:
            # Reject if a moved square itself is flagged as straddling
            moved_sq_names = {
                chess.square_name(m.to_square) for m in moves
            } | {chess.square_name(m.from_square) for m in moves}
            active_straddle = any(
                any(sq in anom for sq in moved_sq_names) for anom in physical_anomalies
            )
            if active_straddle:
                self.active_anomalies = list(physical_anomalies)
                return self._build_state_dict("PHYSICAL ANOMALY")

            for mv in moves:
                self.board.push(mv)
                self.last_valid_move_uci = mv.uci()
            self.active_anomalies = []
            self._last_stable_obs_grid = [row[:] for row in consensus_grid]
            self._last_stable_obs_fen = consensus_fen
            self._saw_occlusion_since_sync = False
            self._divergent_fen = None
            self._divergent_streak = 0
            self._illegal_sig = None
            self._illegal_streak = 0
            self._turn_ambiguous_after_resync = False
            return self._build_state_dict("MOVE ACCEPTED")

        # Track sustained post-occlusion divergence (comparing active center rows 2..5 so back-rank
        # flicker doesn't reset the streak)
        center_sig = "/".join(effective_fen.split("/")[2:6])
        if center_sig == self._divergent_fen:
            self._divergent_streak += 1
        else:
            self._divergent_fen = center_sig
            self._divergent_streak = 1

        if self._should_force_resync(
            effective_grid,
            grid_score=grid_score,
            visual_occupancy=visual_occupancy,
            square_changed=square_changed,
        ) and self._force_resync_board(
            effective_grid,
            visual_occupancy=visual_occupancy,
            square_changed=square_changed,
        ):
            return self._build_state_dict("BOARD RESYNCED")

        if confirmed_physical:
            self.active_anomalies = list(confirmed_physical)
            return self._build_state_dict("PHYSICAL ANOMALY")

        # Confirm ambiguous multi-square noise over ILLEGAL_CONFIRM_FRAMES to avoid false alarms,
        # while flagging clear 1-piece illegal moves (Ke1->Ke3, out-of-turn, check) right away.
        curr_grid = _board_to_grid(self.board)
        filled_squares = sum(
            1
            for r in range(8)
            for c in range(8)
            if effective_grid[r][c] is not None and effective_grid[r][c] != curr_grid[r][c]
        )
        emptied_squares = sum(
            1
            for r in range(8)
            for c in range(8)
            if curr_grid[r][c] is not None and effective_grid[r][c] is None
        )
        # Pure piece dropouts (zero newly filled/changed destination squares) or spontaneous
        # piece reappearances (zero vacated origin squares) reflect sensor recovery, not illegal moves.
        is_clear_illegal = self._is_clear_illegal_move(effective_fen)
        if not is_clear_illegal and (filled_squares == 0 or emptied_squares == 0):
            return self._build_state_dict("STABILIZING")
        if (
            self._saw_occlusion_since_sync
            and not is_clear_illegal
            and self._divergent_streak < getattr(config, "RESYNC_STABLE_FRAMES", 4)
        ):
            return self._build_state_dict("STABILIZING")

        if effective_fen == self._illegal_sig:
            self._illegal_streak += 1
        else:
            self._illegal_sig = effective_fen
            self._illegal_streak = 1

        min_illegal = getattr(config, "ILLEGAL_CONFIRM_FRAMES", 2)
        if not is_clear_illegal and self._illegal_streak < min_illegal:
            return self._build_state_dict("STABILIZING")

        diagnostic_msg = self._diagnose_illegal_transition(effective_fen)
        self.active_anomalies = [diagnostic_msg]
        return self._build_state_dict("ILLEGAL MOVE DETECTED")
