# Undervisited Radar — ranking the next Roblox breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[View the competition on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

The entry ranks Roblox games with fewer than 25,000 visits by their predicted
probability of reaching 100,000 visits within 30 days. A gradient-boosted model
uses 14 features that capture traffic levels, trajectory, launch age, favorites
share, session length, and platform drift.

The drift gate compares established games' total visits in the last three days
with their total in the first three days. A log ratio below −0.07 triggers an
empty list. On other weeks, the entry ranks eligible games by predicted
probability, breaking ties by game ID. It uses a Poisson-binomial distribution
of the total breakout count to estimate the contest's rank-weighted score for
each list length from zero to ten and picks the length with the highest estimate.

## Train

Run the trainer with Python and the competition kit directory. It fits 160
depth-3 regression trees on logistic residuals using the 12 practice snapshots
and writes `weights.json` beside the scripts.

```sh
python3 train_model.py /path/to/competition-kit
```

Omit the kit argument to use the named competition kit under `../kit/`.

## Run

`main.py` uses only the Python standard library and the shipped `weights.json`.
For each `*.in` snapshot in `/input`, it writes a matching `*.out` file in
`/output` with a JSON object containing the `ranked` list.

```sh
python3 main.py
```

For a local batch, set the input and output directories.

```sh
RADAR_INPUT_DIR=./scratch/input RADAR_OUTPUT_DIR=./scratch/output python3 main.py
```
