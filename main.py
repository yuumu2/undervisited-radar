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
    daily = [float(count) for count in game["daily_visits"]]
    visits = game["visits"]
    age = game["days_since_release"]
    days = len(daily)
    recent_median = median(daily[-3:])
    overall_median = median(daily)
    nonzero = [count for count in daily if count > 0]
    active_days = len(nonzero)
    base = median(daily[-4:-1] if days >= 4 else daily[:-1] or daily)
    if active_days >= 4:
        middle = active_days // 2
        growth_ratio = math.log(
            (median(nonzero[middle:]) + 1.0) / (median(nonzero[:middle]) + 1.0)
        )
        growth_rate = growth_ratio / max(1, active_days - middle)
    elif active_days >= 2:
        growth_rate = math.log((nonzero[-1] + 1.0) / (nonzero[0] + 1.0)) / (active_days - 1)
    else:
        growth_rate = 0.0

    recent_mean = sum(daily[-3:]) / 3.0
    if days >= 6:
        prior_mean = sum(daily[-6:-3]) / 3.0
    elif days >= 3:
        prior_mean = sum(daily[:3]) / 3.0
    else:
        prior_mean = recent_mean
    favorites_share = game["favorites"] / max(1, visits)
    required_log_multiple = math.log(100_000.0 / max(1.0, visits))
    pace_margin = growth_rate * 30.0 - required_log_multiple

    return (
        math.log(visits + 1),
        math.log(recent_median + 1.0),
        math.log(recent_mean + 1.0),
        growth_rate,
        math.log((recent_mean + 1.0) / (prior_mean + 1.0)),
        daily[-1] / max(1.0, base),
        favorites_share * 100,
        game["avg_session_min"],
        math.log(age),
        active_days / days,
        1.0 if age <= 4 else 0.0,
        growth_rate * favorites_share * 100,
        drift,
        math.log(max(1.0, overall_median) + 1.0),
        required_log_multiple,
        pace_margin,
        math.log(game["favorites"] + 1.0),
        math.log(sum(game["daily_visits"][-1:]) + 1.0),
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
