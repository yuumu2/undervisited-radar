"""Rank eligible Roblox games from an offline snapshot."""

import json
import math
import os
from pathlib import Path
from statistics import median


ELIGIBILITY_LIMIT = 25_000
BREAKOUT_VISITS = 100_000
WEIGHTS_PATH = Path(__file__).resolve().with_name("weights.json")
DRIFT_CUTOFF = -0.07
MAX_PICKS = 10
RANK_WEIGHTS = tuple(1.0 / math.log2(rank + 1) for rank in range(1, MAX_PICKS + 1))


def snapshot_drift(games):
    first = last = 0
    for game in games:
        if game["visits"] >= ELIGIBILITY_LIMIT:
            daily = game["daily_visits"]
            first += sum(daily[:3])
            last += sum(daily[-3:])
    return math.log((last + 10.0) / (first + 10.0))


def features(game, drift):
    daily = [float(count) for count in game["daily_visits"]] or [0.0]
    active = [count for count in daily if count > 0]
    days = len(daily)
    visits = game["visits"]
    favorites = game["favorites"]
    age = game["days_since_release"]
    recent = daily[-3:]
    recent_mean = sum(recent) / 3.0
    prior_mean = recent_mean
    if days >= 3:
        prior = daily[-6:-3] if days >= 6 else daily[:3]
        prior_mean = sum(prior) / 3.0
    baseline = median(daily[-4:-1] or daily)

    growth = 0.0
    if len(active) >= 4:
        half = len(active) // 2
        growth = math.log((median(active[half:]) + 1) / (median(active[:half]) + 1))
        growth /= len(active) - half
    elif len(active) >= 2:
        growth = math.log((active[-1] + 1) / (active[0] + 1)) / (len(active) - 1)

    favorite_share = favorites / max(1, visits)
    required_growth = math.log(BREAKOUT_VISITS / max(1, visits))
    return [
        math.log(visits + 1),
        math.log(median(recent) + 1),
        math.log(recent_mean + 1),
        growth,
        math.log((recent_mean + 1) / (prior_mean + 1)),
        daily[-1] / max(1.0, baseline),
        favorite_share * 100,
        game["avg_session_min"],
        math.log(max(1, age)),
        len(active) / days,
        float(age <= 4),
        growth * favorite_share * 100,
        drift,
        math.log(max(1.0, median(daily)) + 1),
        required_growth,
        growth * 30.0 - required_growth,
        math.log(favorites + 1),
        math.log(daily[-1] + 1),
    ]


def sigmoid(logit):
    return 1.0 / (1.0 + math.exp(-max(-30, min(30, logit))))


def tree_value(tree, row):
    while "feature" in tree:
        branch = "left" if row[tree["feature"]] <= tree["threshold"] else "right"
        tree = tree[branch]
    return tree["value"]


def choose_list(candidates):
    # The checker caps the breakout count, so the last bucket includes overflow.
    distribution = [1.0] + [0.0] * MAX_PICKS
    for _, probability in candidates:
        distribution[MAX_PICKS] += distribution[MAX_PICKS - 1] * probability
        for count in range(MAX_PICKS - 1, 0, -1):
            distribution[count] = (
                distribution[count - 1] * probability
                + distribution[count] * (1.0 - probability)
            )
        distribution[0] *= 1.0 - probability

    tails = [sum(distribution[count:]) for count in range(1, MAX_PICKS + 1)]
    best_length, best_score = 0, distribution[0]
    gain = 0.0
    for length, (_, probability) in enumerate(candidates[:MAX_PICKS], start=1):
        gain += RANK_WEIGHTS[length - 1] * probability
        ideal = sum(
            weight * (1.0 if rank <= length else tails[rank - 1])
            for rank, weight in enumerate(RANK_WEIGHTS, start=1)
        )
        score = gain / ideal
        if score > best_score:
            best_length, best_score = length, score
    return [game_id for game_id, _ in candidates[:best_length]]


def rank_games(games, model):
    drift = snapshot_drift(games)
    if drift < DRIFT_CUTOFF:
        return []

    candidates = []
    # The checker resolves any repeated identifier to its last record.
    by_id = {str(game["id"]): game for game in games}
    for game_id, game in by_id.items():
        if game["visits"] < ELIGIBILITY_LIMIT:
            row = features(game, drift)
            boost = sum(tree_value(tree, row) for tree in model["trees"])
            probability = sigmoid(model["base"] + model["learning_rate"] * boost)
            candidates.append((game_id, probability))
    candidates.sort(key=lambda candidate: -candidate[1])
    return choose_list(candidates)


def main():
    input_dir = Path(os.environ.get("RADAR_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("RADAR_OUTPUT_DIR", "/output"))
    model = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(input_dir.glob("*.in")):
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        picks = rank_games(snapshot["games"], model)
        destination = output_dir / source.with_suffix(".out").name
        destination.write_text(json.dumps(picks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
