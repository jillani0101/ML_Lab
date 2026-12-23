"""Small neural move predictor using only the player's board features."""
import math
from operator import mul

from train_chess import features, PROMOTIONS
from chess_concepts import candidate_features, NAMES

INPUTS = 782
HIDDEN = 48
OUTPUTS = 132


def move_indices(moves):
    return [(m.from_square, 64 + m.to_square,
             128 + PROMOTIONS.index(m.promotion) if m.promotion else None)
            for m in moves]


def forward(active, indices, values, model):
    hidden = [max(0.0, sum(map(row.__getitem__, active)) + bias)
              for row, bias in zip(model["w1"], model["b1"])]
    classes = {i for move in indices for i in move if i is not None}
    logits = {i: sum(map(mul, model["w2"][i], hidden)) + model["b2"][i]
              for i in classes}
    concept = model["concept_weights"]
    scores = [sum(logits[i] for i in move if i is not None) +
              sum(w * v for w, v in zip(concept, row))
              for move, row in zip(indices, values)]
    return hidden, scores


def probabilities(scores):
    peak = max(scores)
    exp = [math.exp(s - peak) for s in scores]
    total = sum(exp)
    return [v / total for v in exp], peak + math.log(total)


def predict_board(board, model):
    moves, values = candidate_features(board)
    _, scores = forward(features(board), move_indices(moves), values, model)
    return moves, scores
