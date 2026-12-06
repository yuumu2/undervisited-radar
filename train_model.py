"""Train the shipped GBM from the competition kit's practice snapshots."""

import argparse
import json
import math
import random
from pathlib import Path

from main import (
    ELIGIBILITY_LIMIT,
    WEIGHTS_PATH,
    features,
    sigmoid,
    snapshot_drift,
    tree_value,
)

TREE_COUNT = 240
LEARNING_RATE = 0.10
MAX_DEPTH = 3
MIN_LEAF = 10
MIN_NODE = 24
SEED = 7
DEFAULT_KIT = (
    Path(__file__).resolve().parent.parent
    / "kit"
    / "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)


def load_practice(kit):
    examples = kit / "examples"
    rows = []
    labels = []
    for number in range(1, 13):
        case = f"p{number:02}"
        snapshot = json.loads((examples / "input" / f"{case}.in").read_text(encoding="utf-8"))
        reference = json.loads((examples / "reference" / f"{case}.out").read_text(encoding="utf-8"))
        games = snapshot["games"]
        drift = snapshot_drift(games)
        for game in games:
            if game["visits"] < ELIGIBILITY_LIMIT:
                rows.append(features(game, drift))
                labels.append(int(reference["outcomes"][game["id"]] >= 100_000))
    return rows, labels


def fit_tree(rows, residuals, indices, depth):
    count = len(indices)
    if depth == 0 or count < MIN_NODE:
        return {"value": sum(residuals[index] for index in indices) / max(1, count)}

    best_error = math.inf
    best_split = None
    for feature, column in enumerate(zip(*(rows[index] for index in indices))):
        values = sorted(set(column))
        stride = max(1, (len(values) - 1) // 12)
        indexed_values = list(zip(indices, column))
        for threshold in values[:-1:stride]:
            left = [index for index, value in indexed_values if value <= threshold]
            right = [index for index, value in indexed_values if value > threshold]
            if len(left) < MIN_LEAF or len(right) < MIN_LEAF:
                continue
            left_residuals = [residuals[index] for index in left]
            right_residuals = [residuals[index] for index in right]
            left_mean = sum(left_residuals) / len(left)
            right_mean = sum(right_residuals) / len(right)
            error = sum((value - left_mean) ** 2 for value in left_residuals)
            error += sum((value - right_mean) ** 2 for value in right_residuals)
            if error < best_error:
                best_error = error
                best_split = feature, threshold, left, right

    if best_split is None:
        return {"value": sum(residuals[index] for index in indices) / max(1, count)}
    feature, threshold, left, right = best_split
    return {
        "feature": feature,
        "threshold": threshold,
        "left": fit_tree(rows, residuals, left, depth - 1),
        "right": fit_tree(rows, residuals, right, depth - 1),
    }


def fit_model(rows, labels):
    count = len(labels)
    positive_rate = sum(labels) / count
    base = math.log(max(1e-6, positive_rate) / max(1e-6, 1 - positive_rate))
    scores = [base] * count
    rng = random.Random(SEED)
    trees = []
    for _ in range(TREE_COUNT):
        sample = [rng.randrange(count) for _ in range(count)]
        residuals = [
            label - sigmoid(max(-30, min(30, score)))
            for label, score in zip(labels, scores)
        ]
        tree = fit_tree(rows, residuals, sample, MAX_DEPTH)
        trees.append(tree)
        for index, row in enumerate(rows):
            scores[index] += LEARNING_RATE * tree_value(tree, row)
    return {"base": base, "lr": LEARNING_RATE, "trees": trees}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", nargs="?", type=Path, default=DEFAULT_KIT)
    args = parser.parse_args()
    rows, labels = load_practice(args.kit)
    model = fit_model(rows, labels)
    WEIGHTS_PATH.write_text(json.dumps(model, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Trained {len(model['trees'])} trees on {len(rows)} games ({sum(labels)} positives).")
    print(f"{WEIGHTS_PATH.name}: {WEIGHTS_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
