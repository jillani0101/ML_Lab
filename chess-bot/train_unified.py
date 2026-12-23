"""Train one model on all positions, with identical weights for every example."""
import copy
import csv
import gc
import gzip
import json
import math
import random
import time
from pathlib import Path

import chess
from chess_concepts import candidate_features, NAMES
from train_chess import features
from neural_chess import INPUTS, HIDDEN, OUTPUTS, move_indices
from train_neural import update, evaluate

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "unified_run"
SEED = 42
EPOCHS = 8


def split_games():
    with (ROOT / "unified_positions.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    games = sorted({row["game_id"] for row in rows})
    random.Random(SEED).shuffle(games)
    a, b = int(.8 * len(games)), int(.9 * len(games))
    groups = {"train": games[:a], "validation": games[a:b], "test": games[b:]}
    lookup = {game: split for split, ids in groups.items() for game in ids}
    splits = {name: [] for name in groups}
    for row in rows:
        splits[lookup[row["game_id"]]].append(row)
    return groups, splits


def prepare(rows, name):
    result = []
    started = time.monotonic()
    for n, row in enumerate(rows, 1):
        board = chess.Board(row["fen_before_move"])
        moves, values = candidate_features(board)
        target = chess.Move.from_uci(row["move_uci"])
        if target not in moves:
            raise ValueError("Illegal target in " + row["game_id"])
        result.append((features(board), move_indices(moves), values, moves.index(target)))
        if n % 10000 == 0:
            print(f"{name}: {n}/{len(rows)} prepared in {time.monotonic()-started:.0f}s", flush=True)
    print(f"{name}: {len(result)} positions ready", flush=True)
    return result


def new_model(rng):
    # Start fresh so the new held-out split has not been used for training.
    return {
        "w1": [[rng.uniform(-.12, .12) for _ in range(INPUTS)] for _ in range(HIDDEN)],
        "b1": [0.0] * HIDDEN,
        "w2": [[rng.uniform(-.06, .06) for _ in range(HIDDEN)] for _ in range(OUTPUTS)],
        "b2": [0.0] * OUTPUTS,
        "concept_weights": [0.0] * len(NAMES),
        "concept_names": NAMES,
    }


def main():
    if RUN.exists():
        raise FileExistsError("Rename unified_run before training again.")
    # Most prepared examples are plain lists and tuples. Avoid repeatedly
    # scanning the growing collection for cycles during preparation.
    gc.disable()
    try:
        groups, splits = split_games()
        for name in groups:
            print(name, len(groups[name]), "games,", len(splits[name]), "positions", flush=True)
        rng = random.Random(SEED)
        model = new_model(rng)
        train = prepare(splits["train"], "train")
        val = prepare(splits["validation"], "validation")
        best_loss, best_model, best_epoch = float("inf"), None, 0
        history = []
        for epoch in range(1, EPOCHS + 1):
            started = time.monotonic()
            rng.shuffle(train)
            rate = .006 / math.sqrt(1 + .2 * (epoch - 1))
            for example in train:
                update(example, model, rate)
            for layer in ("w1", "w2"):
                for row in model[layer]:
                    for i in range(len(row)):
                        row[i] *= .998
            metrics = evaluate(val, model)
            history.append({"epoch": epoch, **metrics})
            print(f"Epoch {epoch}: validation top-1 {metrics['top1']:.2%}, "
                  f"loss {metrics['loss']:.4f}, {time.monotonic()-started:.0f}s", flush=True)
            if metrics["loss"] < best_loss:
                best_loss, best_model, best_epoch = metrics["loss"], copy.deepcopy(model), epoch
        test = prepare(splits["test"], "test")
        report = {"seed": SEED, "best_epoch": best_epoch, "equal_example_weights": True,
                  "game_counts": {name: len(ids) for name, ids in groups.items()},
                  "validation_history": history, "validation": evaluate(val, best_model),
                  "test": evaluate(test, best_model)}
        RUN.mkdir()
        (RUN / "split_games.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
        with gzip.open(RUN / "model.json.gz", "wt", encoding="utf-8") as f:
            json.dump(best_model, f, separators=(",", ":"))
        (RUN / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Pooled test:", report["test"], flush=True)
        print("Saved to", RUN, flush=True)
    finally:
        gc.enable()


if __name__ == "__main__":
    main()
