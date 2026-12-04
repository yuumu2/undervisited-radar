"""Deterministic ranking of eligible Roblox games."""

import json
import math
import os
from pathlib import Path
from statistics import median

ELIGIBILITY_LIMIT = 25_000
WEIGHTS_PATH = Path(__file__).resolve().with_name("weights.json")


def snapshot_drift(games):
    first = last = 10
    for game in games:
        if game["visits"] >= ELIGIBILITY_LIMIT:
            daily = game["daily_visits"]
            first += sum(daily[:3])
            last += sum(daily[-3:])
    return math.log(last / first)


def features(game, drift):
    daily = game["daily_visits"]
    visits = game["visits"]
    age = game["days_since_release"]
    recent = daily[-3:]
    prior = daily[-6:-3]
    recent_mean = sum(recent) / len(recent)
    prior_mean = sum(prior) / max(len(prior), 1)
    nonzero = [count for count in daily if count > 0]
    middle = len(nonzero) // 2
    growth = 0.0
    if middle:
        early = median(nonzero[:middle])
        late = median(nonzero[middle:])
        growth = math.log(late / early) / (len(nonzero) / 2)
    base = median(nonzero[:-1] or nonzero or [0])
    favorites_share = 100 * game["favorites"] / max(visits, 1)

    return (
        math.log1p(visits),
        math.log1p(median(recent)),
        math.log1p(recent_mean),
        growth,
        math.log((recent_mean + 1) / (prior_mean + 1)),
        (daily[-1] + 1) / (base + 1),
        favorites_share,
        game["avg_session_min"],
        math.log(age),
        len(nonzero) / len(daily),
        float(age <= 4),
        growth * favorites_share,
        drift,
        math.log1p(median(daily)),
    )


def sigmoid(score):
    return 1 / (1 + math.exp(-score))


def tree_value(node, row):
    while "value" not in node:
        feature = node["feature"]
        branch = "left" if row[feature] <= node["threshold"] else "right"
        node = node[branch]
    return node["value"]


def choose_list(candidates):
    """Compare the expected numerator divided by the expected denominator."""
    limit = min(10, len(candidates))
    if limit == 0:
        return []

    # Keep exact masses below the cap and combine all larger counts at the cap.
    counts = [1.0] + [0.0] * limit
    for _, probability in candidates:
        counts[limit] += counts[limit - 1] * probability
        for count in range(limit - 1, 0, -1):
            counts[count] = (
                counts[count] * (1 - probability) + counts[count - 1] * probability
            )
        counts[0] *= 1 - probability

    weights = [1 / math.log2(rank + 1) for rank in range(1, limit + 1)]
    tails = [0.0] * limit
    tail = 0.0
    for index in range(limit - 1, -1, -1):
        tail += counts[index + 1]
        tails[index] = tail

    # At length zero the score is 1 exactly when there are zero breakouts.
    best_score = counts[0]
    best_length = 0
    numerator = 0.0
    denominator = sum(weight * tail for weight, tail in zip(weights, tails))
    for index, (_, probability) in enumerate(candidates[:limit]):
        weight = weights[index]
        numerator += probability * weight
        denominator += weight * (1 - tails[index])
        score = numerator / denominator
        if score > best_score:
            best_score = score
            best_length = index + 1
    return [game_id for game_id, _ in candidates[:best_length]]


def rank_games(games, model):
    drift = snapshot_drift(games)
    if drift < -0.07:
        return []

    candidates = []
    for game in games:
        if game["visits"] < ELIGIBILITY_LIMIT:
            row = features(game, drift)
            score = model["base"] + model["lr"] * sum(
                tree_value(tree, row) for tree in model["trees"]
            )
            candidates.append((game["id"], sigmoid(score)))
    candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
    return choose_list(candidates)


def main():
    model = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    input_dir = Path(os.environ.get("RADAR_INPUT_DIR") or "/input")
    output_dir = Path(os.environ.get("RADAR_OUTPUT_DIR") or "/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(input_dir.glob("*.in")):
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        ranked = rank_games(snapshot["games"], model)
        answer = output_dir / source.with_suffix(".out").name
        answer.write_text(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n",
                          encoding="utf-8")


if __name__ == "__main__":
    main()
