"""Train a linear chess move predictor using Python and python-chess."""
import csv
import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "baseline_run"
SEED = 42
EPOCHS = 5
PROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
N_FEATURES = 782


def features(board):
    """Indices of the occupied squares and other active board features."""
    active = [781]  # bias
    for square, piece in board.piece_map().items():
        plane = (0 if piece.color else 6) + piece.piece_type - 1
        active.append(plane * 64 + square)
    if board.turn:
        active.append(768)
    rights = [
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]
    active.extend(769 + i for i, right in enumerate(rights) if right)
    if board.ep_square is not None:
        active.append(773 + chess.square_file(board.ep_square))
    return active


def prepare(rows):
    examples = []
    for row in rows:
        board = chess.Board(row["fen_before_move"])
        moves = list(board.legal_moves)
        target = chess.Move.from_uci(row["move_uci"])
        if target not in moves:
            raise ValueError("Illegal target in " + row["game_id"])
        # Each move uses an origin score, a destination score, and optionally
        # a promotion score. The same board features feed all these scores.
        indices = [
            (m.from_square, 64 + m.to_square,
             128 + PROMOTIONS.index(m.promotion) if m.promotion else None)
            for m in moves
        ]
        examples.append((features(board), indices, moves.index(target),
                         [m.uci() for m in moves]))
    return examples


def predict(active, indices, weights):
    classes = {i for move in indices for i in move if i is not None}
    logits = {i: sum(map(weights[i].__getitem__, active)) for i in classes}
    return [sum(logits[i] for i in move if i is not None) for move in indices]


def evaluate(examples, weights, frequency):
    correct = top3 = baseline = 0
    total_loss = 0.0
    for active, indices, target, uci in examples:
        scores = predict(active, indices, weights)
        ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        correct += ranking[0] == target
        top3 += target in ranking[:3]
        baseline += max(range(len(uci)), key=lambda i: frequency[uci[i]]) == target
        peak = max(scores)
        total_loss += peak + math.log(sum(math.exp(s - peak) for s in scores)) - scores[target]
    n = len(examples)
    return {"positions": n, "top1": correct / n, "top3": top3 / n,
            "loss": total_loss / n, "frequency_baseline_top1": baseline / n}


def main():
    if RUN.exists():
        raise FileExistsError("Rename baseline_run before starting another run.")
    with (ROOT / "all_game_positions.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    games = sorted({r["game_id"] for r in rows})
    random.Random(SEED).shuffle(games)
    a, b = int(len(games) * .8), int(len(games) * .9)
    groups = {"train": set(games[:a]), "validation": set(games[a:b]), "test": set(games[b:])}
    splits = {name: [r for r in rows if r["game_id"] in ids] for name, ids in groups.items()}
    RUN.mkdir()
    for name, records in splits.items():
        with (RUN / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        print(name, len(groups[name]), "games,", len(records), "positions", flush=True)
    train, val, test = (prepare(splits[name]) for name in ("train", "validation", "test"))
    frequency = Counter(r["move_uci"] for r in splits["train"])
    weights = [[0.0] * N_FEATURES for _ in range(132)]
    rng = random.Random(SEED)
    best_loss = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(train)
        rate = .02 / math.sqrt(epoch)
        for active, indices, target, _ in train:
            scores = predict(active, indices, weights)
            peak = max(scores)
            exp = [math.exp(s - peak) for s in scores]
            denominator = sum(exp)
            gradient = {}
            for move, value in zip(indices, exp):
                probability = value / denominator
                for index in move:
                    if index is not None:
                        gradient[index] = gradient.get(index, 0.0) + probability
            for index in indices[target]:
                if index is not None:
                    gradient[index] -= 1.0
            for index, error in gradient.items():
                change = rate * error
                row = weights[index]
                for feature in active:
                    row[feature] -= change
        # Mild weight decay between epochs.
        for row in weights:
            for i in range(N_FEATURES):
                row[i] *= .995
        metrics = evaluate(val, weights, frequency)
        history.append({"epoch": epoch, **metrics})
        print(f"Epoch {epoch}: validation top-1 {metrics['top1']:.2%}, loss {metrics['loss']:.3f}", flush=True)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_epoch = epoch
            best_weights = [row[:] for row in weights]
    with gzip.open(RUN / "model.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"weights": best_weights, "features": N_FEATURES,
                   "promotions": PROMOTIONS}, f, separators=(",", ":"))
    report = {"seed": SEED, "best_epoch": best_epoch, "validation_history": history,
              "train": evaluate(train, best_weights, frequency),
              "validation": evaluate(val, best_weights, frequency),
              "test": evaluate(test, best_weights, frequency)}
    (RUN / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Held-out test:", report["test"], flush=True)
    print("Saved results in", RUN, flush=True)


if __name__ == "__main__":
    main()
