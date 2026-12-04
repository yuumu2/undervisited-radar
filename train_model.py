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

TREE_COUNT = 160
LEARNING_RATE = 0.12
MAX_DEPTH = 3
MIN_LEAF = 10
MIN_NODE = 24
THRESHOLD_COUNT = 13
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
    total = sum(residuals[index] for index in indices)
    node = {"value": total / count}
    if depth == MAX_DEPTH or count < MIN_NODE:
        return node

    # Maximizing the sum of squared child sums over child sizes minimizes SSE.
    best_gain = 0.0
    parent_fit = total * total / count
    for feature in range(len(rows[0])):
        ordered = sorted(indices, key=lambda index: rows[index][feature])
        values = [rows[index][feature] for index in ordered]
        candidates = [
            cut for cut in range(MIN_LEAF, count - MIN_LEAF + 1)
            if values[cut - 1] < values[cut]
        ]
        stride = max(1, len(candidates) // THRESHOLD_COUNT)
        left_total = 0.0
        start = 0
        for cut in candidates[::stride]:
            left_total += sum(residuals[ordered[pos]] for pos in range(start, cut))
            start = cut
            right_total = total - left_total
            gain = left_total**2 / cut + right_total**2 / (count - cut) - parent_fit
            if gain > best_gain:
                best_gain = gain
                threshold = (values[cut - 1] + values[cut]) / 2
                best_split = feature, threshold, ordered[:cut], ordered[cut:]

    if best_gain > 0:
        feature, threshold, left, right = best_split
        node = {
            "feature": feature,
            "threshold": threshold,
            "left": fit_tree(rows, residuals, left, depth + 1),
            "right": fit_tree(rows, residuals, right, depth + 1),
        }
    return node


def fit_model(rows, labels):
    count = len(labels)
    positives = sum(labels)
    base = math.log(positives / (count - positives))
    scores = [base] * count
    rng = random.Random(7)
    trees = []
    for _ in range(TREE_COUNT):
        residuals = [label - sigmoid(score) for label, score in zip(labels, scores)]
        sample = [rng.randrange(count) for _ in rows]
        tree = fit_tree(rows, residuals, sample, depth=0)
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
