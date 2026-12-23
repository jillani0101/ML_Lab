"""Automatically calculate candidate-move chess features."""
import chess

from train_chess import features, predict, PROMOTIONS

NAMES = [
    "center control", "center occupation", "minor-piece development",
    "king pawn shield", "king pressure", "material balance",
    "attacked pieces", "defended pieces", "hanging material",
    "capture", "check", "castling", "promotion",
]
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9}
HOME = {
    chess.WHITE: chess.BB_B1 | chess.BB_C1 | chess.BB_F1 | chess.BB_G1,
    chess.BLACK: chess.BB_B8 | chess.BB_C8 | chess.BB_F8 | chess.BB_G8,
}
MINORS = {c: HOME[c] for c in (chess.WHITE, chess.BLACK)}


def position_values(board, side):
    other = not side
    center = sum(board.attackers_mask(side, s).bit_count() -
                 board.attackers_mask(other, s).bit_count()
                 for s in (chess.D4, chess.E4, chess.D5, chess.E5))
    center_occupied = ((board.occupied_co[side] & chess.BB_CENTER).bit_count() -
                       (board.occupied_co[other] & chess.BB_CENTER).bit_count())
    minors = board.knights | board.bishops
    development = ((minors & board.occupied_co[other] & MINORS[other]).bit_count() -
                   (minors & board.occupied_co[side] & MINORS[side]).bit_count())
    shields, pressure = {}, {}
    for color in (chess.WHITE, chess.BLACK):
        king = board.king(color)
        if king is None:
            shields[color] = pressure[color] = 0
            continue
        file, rank = chess.square_file(king), chess.square_rank(king)
        ahead = rank + (1 if color else -1)
        shields[color] = sum(
            board.piece_at(chess.square(f, ahead)) == chess.Piece(chess.PAWN, color)
            for f in range(max(0, file - 1), min(8, file + 2))
        ) if 0 <= ahead < 8 else 0
        ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
        pressure[color] = sum(bool(board.attackers_mask(not color, s))
                              for s in chess.scan_forward(ring))
    material = attacked = defended = hanging = 0
    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == side else -1
        for square in chess.scan_forward(board.occupied_co[color] & ~board.kings):
            piece = board.piece_type_at(square)
            value = VALUES[piece]
            material += sign * value
            enemy = bool(board.attackers_mask(not color, square))
            own = bool(board.attackers_mask(color, square))
            # Positive values favor attacking the opponent and defending our pieces.
            attacked -= sign * int(enemy)
            defended += sign * int(own)
            hanging -= sign * value * int(enemy and not own)
    return [center, center_occupied, development,
            shields[side] - shields[other], pressure[other] - pressure[side],
            material, attacked, defended, hanging]


def candidate_features(board):
    """Return legal moves and their before/after feature changes."""
    side = board.turn
    before = position_values(board, side)
    moves = list(board.legal_moves)
    values = []
    for move in moves:
        capture = board.is_capture(move)
        castle = board.is_castling(move)
        board.push(move)
        after = position_values(board, side)
        check = board.is_check()
        board.pop()
        values.append(tuple(a - b for a, b in zip(after, before)) +
                      (int(capture), int(check), int(castle), int(bool(move.promotion))))
    return moves, values


def base_scores(board, moves, weights):
    indices = [(m.from_square, 64 + m.to_square,
                128 + PROMOTIONS.index(m.promotion) if m.promotion else None)
               for m in moves]
    return predict(features(board), indices, weights)


def combined_scores(board, weights, concept_weights):
    moves, values = candidate_features(board)
    base = base_scores(board, moves, weights)
    scores = [s + sum(w * x for w, x in zip(concept_weights, v))
              for s, v in zip(base, values)]
    return moves, values, base, scores
