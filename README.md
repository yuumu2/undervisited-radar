# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[View the competition on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

The radar ranks Roblox games with fewer than 25,000 visits by their estimated chance of reaching 100,000 total visits within 30 days. It writes a JSON array of up to ten distinct game IDs for each snapshot.

The model uses 240 depth-three trees trained with logistic loss and a learning rate of 0.10. Its 18 inputs describe visit levels, growth, engagement, game age, and overall snapshot activity. The ranking policy uses the predicted probabilities and the distribution of breakout counts to compare prefixes under the contest's discounted scoring rule.

To detect weeks with few breakout prospects, the solver measures activity among games with at least 25,000 visits. It adds ten visits to each of the first-three-day and last-three-day totals and takes the natural log of the last total divided by the first. A value below −0.07 yields an empty array.

## Run the solver

```sh
RADAR_INPUT_DIR=./input RADAR_OUTPUT_DIR=./output python3 main.py
```

The defaults are `/input` and `/output`. The solver reads each `*.in` file and writes a corresponding `*.out` file. It loads `weights.json` from the script's directory and runs offline using Python's standard library.

## Rebuild the weights

```sh
python3 train_model.py
```

Training uses the 12 practice snapshots and their 30-day outcomes from the kit under the repository's parent directory. Use `python3 train_model.py --kit /path/to/extracted-kit` to specify another kit location. Training resamples with a fixed seed and writes `weights.json` beside the scripts.
