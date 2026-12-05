[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/faaatopoa-byte/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/faaatopoa-byte/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads one JSON snapshot per test from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`: up to 10 game ids, all below 25,000 visits, ranked by how likely they are to pass 100,000 visits within the next 30 days. It uses only the Python standard library, makes no network requests, and writes identical bytes on repeated runs.

## How the model works

Each eligible game gets a mechanistic projection first. The program fits a log-linear trend to the game's non-spike days, which gives a baseline level and growth slope. It then grows that baseline for as many days as the game's staying power suggests (favorites per visit and average session length predict how long growth tends to last), and compares the projected 30-day total with the visits the game still needs. A one-day spike contributes only a small tail that shrinks as the spike ages, because in the training data spikes faded within days and exponential extrapolation of a spike was the single biggest trap. A launch slope fitted from one to three intervals is mostly noise in quiet and normal weeks, so the projection shrinks it toward zero in proportion to the evidence behind it; in viral weeks, where platform-wide growth makes launch slopes persist, the fitted slope is kept.

The projection feeds a ridge regression with 22 standardized features per game: baseline pace, slope, trend noise, spike size and age, favorites rate, session length, history length, launch interactions, and the platform drift of the whole snapshot. Drift is the median log ratio between the second and first halves of the daily series across established games. It separates the week types in the training data cleanly, from viral weeks near +0.2 down to no-breakout weeks below -0.14.

Predictions become probabilities through a Platt calibration that also conditions on drift. Games are ranked by prediction. The list length is chosen by a deterministic Monte Carlo (fixed seed, 4,000 draws) that estimates, for each length from 0 to 10, the chance of clearing the contest's 0.2, 0.4, and 0.6 score bars, then takes the best length. Two gates sit in front of the Monte Carlo: drift below -0.11 returns an empty list, and drift above 0.10 returns a full 10 picks. The empty list matters because a week with no breakouts scores 1 only for an empty answer and 0 for any pick.

## Validation

The model was fitted on the 12 public training snapshots (2,325 eligible games, 68 breakouts) and checked with leave-one-out cross-validation: fit on 11 snapshots, test on the held-out one, rotate through all 12.

Leave-one-out results on the training snapshots:

- Dev-style scoring at the 0.4 bar: 88 of 96 points, 11 of 12 snapshots passed.
- Hidden-style bars (0.2, 0.4, 0.6 counted separately): 32 of 36.
- No-breakout weeks: 3 of 3 answered with an empty list.
- The small ex1 example passes through a mechanistic fallback used for snapshots under 20 games, giving a projected dev total of 92 of 100.

These are training estimates, not a promise about the hidden set. Some breakouts in the training data were invisible at snapshot time (flat for 14 days, rising only afterward), and new launches carry high variance in both directions. Both set a floor on the error that no model reading the same snapshot can remove.

## Running it

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file in the input directory produces one `<id>.out` file. A malformed test file produces `{"ranked": []}` for that test instead of crashing the run.
