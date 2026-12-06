"""Fit and export the radar's boosted regression trees on the practice kit."""

import argparse
import json
import math
import random
from pathlib import Path

from main import (
    BREAKOUT_VISITS,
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
DEFAULT_KIT = Path(__file__).resolve().parent.parent / "kit" / (
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)


def practice_data(kit):
    rows, labels = [], []
    for number in range(1, 13):
        case = f"p{number:02d}"
        source = kit / "examples" / "input" / f"{case}.in"
        expected = kit / "examples" / "reference" / f"{case}.out"
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        reference = json.loads(expected.read_text(encoding="utf-8"))
        games = snapshot["games"]
        drift = snapshot_drift(games)
        for game in games:
            if game["visits"] < ELIGIBILITY_LIMIT:
                rows.append(features(game, drift))
                labels.append(float(reference["outcomes"][game["id"]] >= BREAKOUT_VISITS))
    return rows, labels


def fit_tree(columns, residuals, sample, depth):
    mean = sum(residuals[i] for i in sample) / len(sample)
    if depth == 0 or len(sample) < MIN_NODE:
        return {"value": mean}

    best = None
    least_error = math.inf
    for feature, values in enumerate(columns):
        distinct = sorted({values[i] for i in sample})
        stride = max(1, (len(distinct) - 1) // 12)
        for threshold in distinct[:-1:stride]:
            left = [i for i in sample if values[i] <= threshold]
            right = [i for i in sample if values[i] > threshold]
            if min(len(left), len(right)) < MIN_LEAF:
                continue
            left_mean = sum(residuals[i] for i in left) / len(left)
            right_mean = sum(residuals[i] for i in right) / len(right)
            error = sum((residuals[i] - left_mean) ** 2 for i in left)
            error += sum((residuals[i] - right_mean) ** 2 for i in right)
            if error < least_error:
                best = feature, threshold, left, right
                least_error = error

    if best is None:
        return {"value": mean}
    feature, threshold, left, right = best
    return {
        "feature": feature,
        "threshold": threshold,
        "left": fit_tree(columns, residuals, left, depth - 1),
        "right": fit_tree(columns, residuals, right, depth - 1),
    }


def fit_model(rows, labels):
    rng = random.Random(SEED)
    columns = list(zip(*rows))
    size = len(rows)
    prevalence = sum(labels) / size
    base = math.log(max(1e-6, prevalence) / max(1e-6, 1.0 - prevalence))
    logits = [base] * size
    trees = []
    for _ in range(TREE_COUNT):
        sample = [rng.randrange(size) for _ in range(size)]
        residuals = [label - sigmoid(logit) for label, logit in zip(labels, logits)]
        tree = fit_tree(columns, residuals, sample, MAX_DEPTH)
        trees.append(tree)
        for index, row in enumerate(rows):
            logits[index] += LEARNING_RATE * tree_value(tree, row)
    return {"base": base, "learning_rate": LEARNING_RATE, "trees": trees}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT)
    args = parser.parse_args()
    rows, labels = practice_data(args.kit)
    model = fit_model(rows, labels)
    WEIGHTS_PATH.write_text(json.dumps(model, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Trained {TREE_COUNT} trees on {len(rows)} games and saved {WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
