[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar v3

Offline program that ranks Roblox games by breakout likelihood from a
snapshot of undervisited games (visits < 25,000), predicting which will
reach 100,000 visits within 30 days.

Logistic model over 21 growth features (dropmax 14-day slope, slope4,
7-day median basis, 30-day exponential projection), ridge 1.0; no-breakout
gate (2-of-3 drift checks); rank blend 0.6 model + 0.4 projection,
threshold p ≥ 0.20, cap 10; conditional newborn reserve in viral weeks
(platform 14-day drift ≥ 1.7): the last 2 picks are replaced by the top-2
newborns (age ≤ 7 days) by a composite of log session length, favorite
rate, and log first-day visits.

Stdlib only. Deterministic. `python3 main.py` reads one snapshot JSON from
`$MAKEFUN_INPUT_DIR` and writes `{"ranked": [...]}` to
`$MAKEFUN_OUTPUT_DIR`.
