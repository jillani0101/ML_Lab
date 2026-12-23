"""Small, bounded minimax search guided by the player's neural model."""
from dataclasses import dataclass
from time import monotonic

import chess
from chess_concepts import candidate_features, position_values
from neural_chess import features, forward, move_indices


@dataclass(frozen=True)
class SearchConfig:
    depth: int = 3
    own_moves: int = 3
    opponent_moves: int = 2
    seconds: float = 2.5
    max_nodes: int = 80
    style_weight: float = 0.15


class SearchLimit(Exception):
    pass


def evaluate(board, side):
    """Approximate position value in pawn units from side's perspective."""
    v = position_values(board, side)
    return (v[5] + .06 * v[0] + .08 * v[1] + .10 * v[2] +
            .10 * v[3] + .12 * v[4] + .03 * v[6] +
            .02 * v[7] + .30 * v[8])


def choose_move(board, model, config=SearchConfig()):
    if not (1 <= config.depth <= 4 and config.own_moves >= 1 and
            config.opponent_moves >= 1 and config.seconds > 0 and config.max_nodes > 0):
        raise ValueError("Invalid search limits.")
    if board.is_game_over(claim_draw=True):
        return None, {"depth": 0, "nodes": 0, "seconds": 0.0}
    board = board.copy(stack=True)
    root_side = board.turn
    started = monotonic()
    nodes = 0
    cache = {}

    def check_limit():
        nonlocal nodes
        if nodes >= config.max_nodes or monotonic() - started >= config.seconds:
            raise SearchLimit
        nodes += 1

    def ranked():
        # Cache rankings for repeated iterations. Include move counters in the key.
        key = board.fen()
        if key not in cache:
            moves, values = candidate_features(board)
            _, scores = forward(features(board), move_indices(moves), values, model)
            pairs = list(zip(moves, scores))
            # Keep an immediate mate in the candidate set even if its prior is low.
            mates = set()
            for move, value in zip(moves, values):
                if value[10]:
                    board.push(move)
                    try:
                        if board.is_checkmate():
                            mates.add(move)
                    finally:
                        board.pop()
            cache[key] = sorted(pairs, key=lambda pair: (pair[0] in mates, pair[1]), reverse=True)
        return cache[key]

    def terminal(ply):
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return (10000.0 - ply) * (1 if outcome.winner == root_side else -1)

    def search(depth, alpha, beta, ply):
        check_limit()
        result = terminal(ply)
        if result is not None:
            return result
        if depth == 0:
            return evaluate(board, root_side)
        maximizing = board.turn == root_side
        limit = config.own_moves if maximizing else config.opponent_moves
        choices = ranked()[:limit]
        value = float("-inf") if maximizing else float("inf")
        for move, _ in choices:
            board.push(move)
            try:
                child = search(depth - 1, alpha, beta, ply + 1)
            finally:
                board.pop()
            if maximizing:
                value = max(value, child)
                alpha = max(alpha, value)
            else:
                value = min(value, child)
                beta = min(beta, value)
            if beta <= alpha:
                break
        return value

    # Always have a legal fallback even if the budget expires early.
    root_ranked = ranked()
    best = root_ranked[0][0]
    completed = 0
    best_value = None
    # Iterative deepening retains the last fully completed result.
    for depth in range(1, config.depth + 1):
        try:
            check_limit()
            round_best, round_value = None, float("-inf")
            for move, prior in root_ranked[:config.own_moves]:
                board.push(move)
                try:
                    value = search(depth - 1, float("-inf"), float("inf"), 1)
                finally:
                    board.pop()
                # A small bounded preference for moves the player tends to choose.
                style = config.style_weight * max(-2.0, prior - root_ranked[0][1])
                value += style
                if value > round_value:
                    round_best, round_value = move, value
            best, best_value, completed = round_best, round_value, depth
        except SearchLimit:
            break
    return best, {"depth": completed, "nodes": nodes,
                  "seconds": monotonic() - started, "score": best_value}
