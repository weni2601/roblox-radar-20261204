[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Offline program that ranks undervisited Roblox games by breakout
likelihood: the games under 25,000 total visits most likely to pass
100,000 visits within 30 days. Reads one snapshot JSON from
`/input/<id>.in`, writes `{"ranked": [...]}` (at most 10 ids) to
`/output/<id>.out`.

Method: a platform-drift gate answers `[]` in no-breakout weeks;
eligible games (visits < 25,000, age <= 60 days) are scored by a
logistic regression over spike-robust growth features — robust
log-slope over the last 7 days with the max day dropped, a 30-day
exponential projection with level decay, rising days, fit R²,
consistency, favourites ratio and session length. Picks with
probability >= 0.12, at most 10, likeliest first.

- `main.py` — Python 3.13, standard library only, deterministic.
- `weights.json` — logistic-regression weights fitted from the kit's
  12 public practice snapshots.

Dev grade (local, kit checker): 8/12 practice snapshots pass bar 0.4
plus ex1 — 68/100 estimated.
