# Undervisited Radar — ranking the next Roblox breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[View the competition on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

The entry ranks Roblox games with fewer than 25,000 visits by their predicted
probability of reaching 100,000 visits within 30 days. The model uses 18 features
covering traffic levels and growth, launch age, player engagement, and platform
drift. It estimates the growth still needed to reach 100,000 visits and compares
that requirement with the game's recent growth projected over 30 days.

The drift gate compares established games' total visits in the last three days
with their total in the first three days. A log ratio below −0.07 triggers an
empty list. On other weeks, the entry ranks eligible games by predicted
probability, breaking ties by game ID. It uses a Poisson-binomial distribution
of the total breakout count to estimate the contest's rank-weighted score for
each list length from zero to ten and picks the length with the highest estimate.

## Train

Run the trainer with Python and the competition kit directory. It fits 240
depth-3 trees to bootstrap samples of logistic residuals from the 12 practice
snapshots. Training uses a learning rate of 0.10 and writes `weights.json`
beside the scripts.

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
