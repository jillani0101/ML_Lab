"""Train the personalized neural chess model on the existing game split."""
import copy
import csv
import gzip
import json
import math
import random
import time
from pathlib import Path

import chess
from chess_concepts import candidate_features, NAMES
from train_chess import features
from neural_chess import INPUTS, HIDDEN, OUTPUTS, move_indices, forward, probabilities

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "neural_run"
SEED = 42
EPOCHS = 8


def prepare(name):
    with (ROOT / "baseline_run" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    examples = []
    started = time.monotonic()
    for n, row in enumerate(rows, 1):
        board = chess.Board(row["fen_before_move"])
        moves, values = candidate_features(board)
        target = chess.Move.from_uci(row["move_uci"])
        if target not in moves:
            raise ValueError("Illegal target in " + row["game_id"])
        examples.append((features(board), move_indices(moves), values, moves.index(target)))
        if n % 5000 == 0:
            print(f"{name}: {n}/{len(rows)} prepared in {time.monotonic()-started:.0f}s", flush=True)
    print(f"{name}: {len(examples)} positions ready", flush=True)
    return examples


def initialize(rng):
    with gzip.open(ROOT / "concept_run" / "model.json.gz", "rt", encoding="utf-8") as f:
        concepts = json.load(f)
    if concepts["concept_names"] != NAMES:
        raise ValueError("Concept feature names do not match.")
    return {
        "w1": [[rng.uniform(-.12, .12) for _ in range(INPUTS)] for _ in range(HIDDEN)],
        "b1": [0.0] * HIDDEN,
        "w2": [[rng.uniform(-.06, .06) for _ in range(HIDDEN)] for _ in range(OUTPUTS)],
        "b2": [0.0] * OUTPUTS,
        "concept_weights": concepts["concept_weights"][:],
        "concept_names": NAMES,
    }


def update(example, model, rate):
    active, indices, values, target = example
    hidden, scores = forward(active, indices, values, model)
    probs, _ = probabilities(scores)
    output_grad = {}
    concept_grad = [0.0] * len(NAMES)
    for j, (move, row, probability) in enumerate(zip(indices, values, probs)):
        error = probability - float(j == target)
        for index in move:
            if index is not None:
                output_grad[index] = output_grad.get(index, 0.0) + error
        for k, value in enumerate(row):
            concept_grad[k] += error * value
    # Calculate gradients for the hidden layer before updating output weights.
    dh = [0.0] * HIDDEN
    for index, error in output_grad.items():
        for k, weight in enumerate(model["w2"][index]):
            dh[k] += error * weight
    for index, error in output_grad.items():
        row = model["w2"][index]
        model["w2"][index] = [w - rate * error * h for w, h in zip(row, hidden)]
        model["b2"][index] -= rate * error
    for k in range(HIDDEN):
        if hidden[k] > 0:
            change = rate * dh[k]
            row = model["w1"][k]
            for feature in active:
                row[feature] -= change
            model["b1"][k] -= change
    for k, grad in enumerate(concept_grad):
        model["concept_weights"][k] -= rate * grad


def evaluate(examples, model):
    correct = top3 = 0
    loss = 0.0
    for active, indices, values, target in examples:
        _, scores = forward(active, indices, values, model)
        ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        correct += ranking[0] == target
        top3 += target in ranking[:3]
        _, logsum = probabilities(scores)
        loss += logsum - scores[target]
    n = len(examples)
    return {"positions": n, "top1": correct / n, "top3": top3 / n, "loss": loss / n}


def main():
    if RUN.exists():
        raise FileExistsError("Rename neural_run before starting another run.")
    rng = random.Random(SEED)
    model = initialize(rng)
    train, val = prepare("train"), prepare("validation")
    best_loss, best_model, best_epoch = float("inf"), None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(train)
        rate = .006 / math.sqrt(1 + .2 * (epoch - 1))
        started = time.monotonic()
        for example in train:
            update(example, model, rate)
        # Mild decay limits very large weights.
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
    test = prepare("test")
    with (ROOT / "concept_run" / "metrics.json").open(encoding="utf-8") as f:
        previous = json.load(f)["concept_test"]
    report = {"seed": SEED, "best_epoch": best_epoch, "validation_history": history,
              "previous_concept_test": previous, "train": evaluate(train, best_model),
              "validation": evaluate(val, best_model), "test": evaluate(test, best_model)}
    RUN.mkdir()
    with gzip.open(RUN / "model.json.gz", "wt", encoding="utf-8") as f:
        json.dump(best_model, f, separators=(",", ":"))
    (RUN / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Held-out neural test:", report["test"], flush=True)
    print("Previous concept test:", previous, flush=True)
    print("Saved to", RUN, flush=True)


if __name__ == "__main__":
    main()
