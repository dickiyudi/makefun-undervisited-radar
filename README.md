# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dickiyudi/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dickiyudi/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one Roblox snapshot and ranks the under-25,000-visit
games most likely to pass 100,000 visits within the next 30 days.

## How it works

1. **Score every eligible game** with a logistic model fitted offline on the
   12 public practice snapshots (2,325 eligible games, 68 breakouts).
   Features: recent level (spike-winsorised mean of the last 3 days),
   log-linear growth slope over the nonzero history, favorites share,
   session length, age, distance left to 100k, spike contamination, number
   of nonzero days, and recency (recent level vs 14-day mean).
2. **Pick the list length by expected DCG**: the ranked probabilities are
   turned into an expected score for every prefix length 0–10, and the best
   prefix wins. Short lists on quiet weeks, full 10 on viral weeks.
3. **Detect no-breakout weeks**: when the established games' drift, the
   mean growth of eligible games, and the hot-game count are all weak, the
   answer is an empty list (worth 1 point only when nothing broke out).

## Practice results

Scored with the kit checker on all 13 public examples (bar 0.4, ex1 bar 1.0):

| set | score | picks | breakouts |
|-----|-------|-------|-----------|
| ex1 | 1.00  | 1     | 1         |
| p01 | 0.32  | 5     | 2         |
| p02 | 0.64  | 4     | 2         |
| p03 | 0.59  | 4     | 3         |
| p04 | 0.43  | 6     | 5         |
| p05 | 0.55  | 5     | 4         |
| p06 | 0.69  | 7     | 7         |
| p07 | 0.50  | 8     | 15        |
| p08 | 0.87  | 10    | 14        |
| p09 | 0.58  | 10    | 16        |
| p10 | 1.00  | 0     | 0         |
| p11 | 1.00  | 0     | 0         |
| p12 | 1.00  | 0     | 0         |

Total DCG 9.17 across the 13 examples; 12 of 13 pass their bars
(92/100 dev points — only p01, a quiet week with 2 breakouts, falls
short at 0.32 vs the 0.4 bar). Leave-one-set-out re-fit: total DCG 8.03,
same 11 of 12 practice passes — the model is stable, not overfit to any
single week. Each run takes ~0.05 s as user `nobody` with cwd `/`, far
under the 2 s cap, and two runs are byte-identical.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # local test with explicit files
```

Pure Python 3 stdlib, deterministic, no network, well under the 2 s cap.
