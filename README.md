# Undervisited Radar — ranking the next Roblox breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yuumu2/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[View the competition on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads one snapshot of game records from `/input/<id>.in` and writes a ranked shortlist of at most 10 eligible games (under 25,000 visits) it expects to pass 100,000 visits within 30 days to `/output/<id>.out`. It fits each game's trajectory with robust level/growth features, discounts one-day spikes, weighs staying power (favorites share, session length), estimates the kind of week from platform drift, and sizes its list — sometimes empty — by expected score under the contest's DCG-style formula.
