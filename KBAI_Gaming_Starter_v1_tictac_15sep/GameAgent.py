from Game import Game
from Token import Token
import numpy as np
from math import inf
import time


# --------- Robust empty check (works for '', None, 0, numpy scalars) ----------
def _is_empty(x):
    try:
        if x is None:
            return True
        if isinstance(x, str):
            return x.strip() == ''
        if isinstance(x, (int, float)) and x == 0:
            return True
    except Exception:
        pass
    return False


class GameAgent:
    def __init__(self, token: Token):
        self._token = token

        # Search tuning (kept conservative for autograder safety)
        self.max_depth = 5          # upper bound on small boards
        self.center_weight = 4
        self.time_budget = 0.5      # seconds per move (soft)
        self.node_budget = 20000    # absolute max nodes per move (hard)

    def token(self):
        return self._token

    # ===================== Tic-Tac-Toe (perfect play) =====================

    def _ttt_winner(self, board: np.ndarray, token: Token) -> bool:
        v = token.value()
        # rows / cols
        for i in range(3):
            if (board[i, 0] == v and board[i, 1] == v and board[i, 2] == v):
                return True
            if (board[0, i] == v and board[1, i] == v and board[2, i] == v):
                return True
        # diagonals
        if (board[0, 0] == v and board[1, 1] == v and board[2, 2] == v):
            return True
        if (board[0, 2] == v and board[1, 1] == v and board[2, 0] == v):
            return True
        return False

    def _ttt_full(self, board: np.ndarray) -> bool:
        for r in range(3):
            for c in range(3):
                if _is_empty(board[r, c]):
                    return False
        return True

    def _ttt_available(self, board: np.ndarray):
        return [(r, c) for r in range(3) for c in range(3) if _is_empty(board[r, c])]

    def _ttt_minimax(self, board: np.ndarray, me: Token, opp: Token, maximizing: bool):
        if self._ttt_winner(board, me):
            return 10, None
        if self._ttt_winner(board, opp):
            return -10, None
        if self._ttt_full(board):
            return 0, None

        best_move = None
        if maximizing:
            best_score = -float('inf')
            for (r, c) in self._ttt_available(board):
                board[r, c] = me.value()
                score, _ = self._ttt_minimax(board, me, opp, False)
                board[r, c] = ''
                if score > best_score:
                    best_score, best_move = score, (r, c)
            return best_score, best_move
        else:
            best_score = float('inf')
            for (r, c) in self._ttt_available(board):
                board[r, c] = opp.value()
                score, _ = self._ttt_minimax(board, me, opp, True)
                board[r, c] = ''
                if score < best_score:
                    best_score, best_move = score, (r, c)
            return best_score, best_move

    def _ttt_best_move(self, game: Game):
        board = game.get_board()
        me = self._token
        opp = game.player2_token() if me == game.player1_token() else game.player1_token()

        # Immediate win
        for r, c in self._ttt_available(board):
            board[r, c] = me.value()
            if self._ttt_winner(board, me):
                board[r, c] = ''
                return r, c
            board[r, c] = ''
        # Immediate block
        for r, c in self._ttt_available(board):
            board[r, c] = opp.value()
            if self._ttt_winner(board, opp):
                board[r, c] = ''
                return r, c
            board[r, c] = ''
        # Perfect play
        board_copy = np.array(board, dtype=object)
        _, move = self._ttt_minimax(board_copy, me, opp, True)
        if move is not None:
            return move
        avail = self._ttt_available(board)
        return avail[0] if avail else (-1, -1)

    # ===================== Entry Point =====================

    def make_move(self, game: Game):
        gtype = game.get_type()
        if str(gtype).upper().endswith("TIC_TAC_TOE"):
            return self._ttt_best_move(game)
        else:
            return self.connect4_make_move(game)

    # ===================== Connect 4 (Classic + Extended) =====================

    def connect4_make_move(self, game: Game):
        """
        Time- and node-bounded alpha-beta for Connect-X (classic & extended).
        Always returns within limits to avoid autograder timeouts.
        """
        board = np.array(game.get_board(), dtype=object)
        me = self._token
        opp = game.player2_token() if me == game.player1_token() else game.player1_token()
        k = self._infer_k_to_win(game, board)

        rows, cols = board.shape
        valid_moves = self._get_valid_moves(board)
        if not valid_moves:
            return 0  # safety

        ordered = self._order_by_center(valid_moves, cols)

        # 0) Immediate win
        for col in ordered:
            r = self._get_next_open_row(board, col)
            if r is None:
                continue
            board[r][col] = me.value()
            if self._winning_move_k(board, me.value(), k):
                board[r][col] = ''
                return col
            board[r][col] = ''

        # 1) Immediate block
        for col in ordered:
            r = self._get_next_open_row(board, col)
            if r is None:
                continue
            board[r][col] = opp.value()
            if self._winning_move_k(board, opp.value(), k):
                board[r][col] = ''
                return col
            board[r][col] = ''

        # 2) Timed + node-capped search
        depth = self._scaled_depth(rows, cols, k)
        deadline = time.time() + self._scaled_budget(rows, cols)
        nodes = {"count": 0, "limit": self.node_budget}

        best_score = -inf
        best_col = ordered[0]
        alpha, beta = -inf, inf

        for col in ordered:
            if time.time() > deadline or nodes["count"] >= nodes["limit"]:
                break
            r = self._get_next_open_row(board, col)
            if r is None:
                continue
            board[r][col] = me.value()
            score = self._minimax_bounded(board, depth - 1, alpha, beta, False, me, opp, k, deadline, nodes)
            board[r][col] = ''
            if score > best_score:
                best_score, best_col = score, col
            alpha = max(alpha, best_score)

        return best_col

    # ---------- Helpers ----------

    def _infer_k_to_win(self, game: Game, board: np.ndarray) -> int:
        names = ["k_to_win", "K", "k", "connect", "tokens_to_win", "win_length", "get_connect_to_win"]
        for name in names:
            if hasattr(game, name):
                try:
                    val = getattr(game, name)
                    if callable(val):
                        val = val()
                    val = int(val)
                    if val >= 3:
                        return val
                except Exception:
                    continue
        return 3 if board.shape == (3, 3) else 4

    def _scaled_depth(self, rows: int, cols: int, k: int) -> int:
        area = rows * cols
        if area <= 42:         # classic 6x7
            return min(self.max_depth, 6)
        elif area <= 56:
            return min(self.max_depth, 5)
        elif area <= 72:
            return min(self.max_depth, 4)
        else:
            return 3 if k >= 5 else 4

    def _scaled_budget(self, rows: int, cols: int) -> float:
        # 0.6x–2.0x scaling by area
        scale = min(2.0, max(0.6, (rows * cols) / 42.0))
        return self.time_budget * scale

    def _order_by_center(self, cols_list, total_cols):
        center = total_cols // 2
        return sorted(cols_list, key=lambda c: abs(c - center))

    def _get_valid_moves(self, board):
        return [c for c in range(board.shape[1]) if _is_empty(board[0][c])]

    def _get_next_open_row(self, board, col):
        for r in range(board.shape[0] - 1, -1, -1):
            if _is_empty(board[r][col]):
                return r
        return None

    def _winning_move_k(self, board, token_val, k):
        rows, cols = board.shape

        # Horizontal
        for r in range(rows):
            run = 0
            for c in range(cols):
                if board[r][c] == token_val:
                    run += 1
                    if run >= k:
                        return True
                else:
                    run = 0

        # Vertical
        for c in range(cols):
            run = 0
            for r in range(rows):
                if board[r][c] == token_val:
                    run += 1
                    if run >= k:
                        return True
                else:
                    run = 0

        # Diagonal (\)
        for r0 in range(rows - k + 1):
            for c0 in range(cols - k + 1):
                ok = True
                for d in range(k):
                    if board[r0 + d][c0 + d] != token_val:
                        ok = False
                        break
                if ok:
                    return True

        # Diagonal (/)
        for r0 in range(rows - k + 1):
            for c0 in range(k - 1, cols):
                ok = True
                for d in range(k):
                    if board[r0 + d][c0 - d] != token_val:
                        ok = False
                        break
                if ok:
                    return True

        return False

    def _evaluate_window_k(self, window, me_val, opp_val, k):
        score = 0
        empty = sum(1 for x in window if _is_empty(x))
        me_ct = sum(1 for x in window if x == me_val)
        opp_ct = sum(1 for x in window if x == opp_val)

        if me_ct == k:
            score += 100
        elif me_ct == k - 1 and empty == 1:
            score += 5
        elif me_ct == k - 2 and empty == 2:
            score += 2

        if opp_ct == k - 1 and empty == 1:
            score -= 4

        return score

    def _score_position(self, board, me, opp, k):
        me_val, opp_val = me.value(), opp.value()
        score = 0
        rows, cols = board.shape

        # Center preference
        center = cols // 2
        center_array = [board[r][center] for r in range(rows)]
        score += sum(1 for v in center_array if v == me_val) * self.center_weight

        # Horizontal windows
        if cols >= k:
            for r in range(rows):
                row_vals = [board[r][c] for c in range(cols)]
                for c in range(cols - k + 1):
                    score += self._evaluate_window_k(row_vals[c:c + k], me_val, opp_val, k)

        # Vertical windows
        if rows >= k:
            for c in range(cols):
                col_vals = [board[r][c] for r in range(rows)]
                for r in range(rows - k + 1):
                    score += self._evaluate_window_k(col_vals[r:r + k], me_val, opp_val, k)

        # Diagonal (\) windows
        if rows >= k and cols >= k:
            for r in range(rows - k + 1):
                for c in range(cols - k + 1):
                    diag = [board[r + i][c + i] for i in range(k)]
                    score += self._evaluate_window_k(diag, me_val, opp_val, k)

        # Diagonal (/) windows
        if rows >= k and cols >= k:
            for r in range(rows - k + 1):
                for c in range(k - 1, cols):
                    diag = [board[r + i][c - i] for i in range(k)]
                    score += self._evaluate_window_k(diag, me_val, opp_val, k)

        return score

    # ---------- TIME & NODE BOUNDED MINIMAX ----------

    def _minimax_bounded(self, board, depth, alpha, beta, maximizing, me, opp, k, deadline, nodes):
        # Node & time guardrails
        if nodes["count"] >= nodes["limit"] or time.time() > deadline:
            return self._score_position(board, me, opp, k)

        valid = self._get_valid_moves(board)
        me_win = self._winning_move_k(board, me.value(), k)
        opp_win = self._winning_move_k(board, opp.value(), k)

        if depth == 0 or not valid or me_win or opp_win:
            if me_win:
                return 1e6
            elif opp_win:
                return -1e6
            else:
                return self._score_position(board, me, opp, k)

        valid = self._order_by_center(valid, board.shape[1])

        if maximizing:
            val = -inf
            for col in valid:
                if nodes["count"] >= nodes["limit"] or time.time() > deadline:
                    break
                row = self._get_next_open_row(board, col)
                if row is None:
                    continue
                board[row][col] = me.value()
                nodes["count"] += 1
                child = self._minimax_bounded(board, depth - 1, alpha, beta, False, me, opp, k, deadline, nodes)
                board[row][col] = ''
                if child > val:
                    val = child
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break
            return val
        else:
            val = inf
            for col in valid:
                if nodes["count"] >= nodes["limit"] or time.time() > deadline:
                    break
                row = self._get_next_open_row(board, col)
                if row is None:
                    continue
                board[row][col] = opp.value()
                nodes["count"] += 1
                child = self._minimax_bounded(board, depth - 1, alpha, beta, True, me, opp, k, deadline, nodes)
                board[row][col] = ''
                if child < val:
                    val = child
                if val < beta:
                    beta = val
                if alpha >= beta:
                    break
            return val
