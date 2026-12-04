#!/usr/bin/env python3
"""Undervisited Radar v3 - rank Roblox games most likely to pass 100k visits.

Method (from STUDY-V3 prose): drift gate -> eligible (visits < 25000,
age <= 60 days) -> logistic model over growth features -> rank blend
(model rank + projection rank) -> picks with p >= threshold, cap 10.
Python 3.13 stdlib only. Deterministic: no RNG, no clock, no network.
Reads one *.in from $MAKEFUN_INPUT_DIR (fallback /input), writes
{"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (fallback /output).
"""

import json
import math
import os
import sys

# All candidate features (the fit picks a subset per config; weights.json
# names the subset actually used). Definitions are in features().
FEATURES = [
    "slope", "r2", "log_med7", "log_pe", "rising", "consistency",
    "nonzero", "fav", "sess", "log_visits", "log_age", "log_need",
    "log_last3", "log_growth", "slope14", "r2_14", "smooth7",
    "nb_l3", "nb_rise", "log_spike", "slope4",
]


def _ols(xs, ys):
    """Least-squares slope + R^2 of ys against xs."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    if sst <= 0:
        return slope, 0.0
    sse = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - sse / sst
    return slope, (r2 if r2 > 0.0 else 0.0)


def _dropmax_slope(ys):
    """OLS log-slope after dropping the single maximum day (spike-robust).

    The dropped day keeps its original day index; ties drop the first max.
    """
    if len(ys) <= 2:
        return _ols(list(range(len(ys))), ys)[0]
    mi = max(range(len(ys)), key=lambda i: ys[i])
    xs = [i for i in range(len(ys)) if i != mi]
    vs = [ys[i] for i in range(len(ys)) if i != mi]
    return _ols(xs, vs)[0]


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return float(s[m]) if n % 2 else 0.5 * (s[m - 1] + s[m])


def _log1p(x):
    return math.log(x + 1.0)


def features(game):
    """Growth features for one game, from the snapshot record only."""
    dv = [float(v) for v in game.get("daily_visits", [])]
    n = len(dv)
    visits = float(game.get("visits", 0) or 0)
    age = float(game.get("days_since_release", 1) or 1)
    favs = float(game.get("favorites", 0) or 0)
    sess = float(game.get("avg_session_min", 0) or 0)
    last7 = dv[-7:] if n >= 7 else dv[:]
    last3 = dv[-3:] if n >= 3 else dv[:]
    last4 = dv[-4:] if n >= 4 else dv[:]
    first3 = dv[:3]
    med7 = _median(last7)
    mean3 = sum(last3) / len(last3) if last3 else 0.0
    # plain log-slopes over the last 7 / last 4 / all days
    ys7 = [_log1p(v) for v in last7]
    slope, r2 = _ols(list(range(len(ys7))), ys7)
    ys4 = [_log1p(v) for v in last4]
    slope4, _ = _ols(list(range(len(ys4))), ys4)
    ysn = [_log1p(v) for v in dv]
    slope14, r2_14 = _ols(list(range(n)), ysn)
    # 30-day exponential projection: basis = median of last 7 days,
    # daily log-rate = dropmax 14-day slope (spike-robust; the study's
    # pe-rank anchors identify this exact definition), growth decays
    # with a 30-day half-life
    pe_slope = _dropmax_slope(ysn)
    rate = math.exp(pe_slope) - 1.0
    factor = 1.0
    for t in range(1, 31):
        factor *= 1.0 + rate * (0.5 ** (t / 30.0))
    pe = med7 * factor
    log_pe = _log1p(pe)
    # rising days among the last 6 day-to-day diffs
    diffs = [last7[i + 1] - last7[i] for i in range(len(last7) - 1)]
    rising = (sum(1 for d in diffs if d > 0) / 6.0) if diffs else 0.0
    # consistency: share of last-7 days at >= half the last-3 mean
    consistency = (sum(1 for v in last7 if v >= 0.5 * mean3) / len(last7)) if last7 else 0.0
    nonzero = (sum(1 for v in dv if v > 0) / n) if n else 0.0
    if med7 > 0:
        smooth7 = sum(1 for v in last7 if 0.5 * med7 <= v <= 2.0 * med7) / len(last7)
    else:
        smooth7 = (sum(1 for v in last7 if v == 0) / len(last7)) if last7 else 0.0
    log_med7 = _log1p(med7)
    log_visits = _log1p(visits)
    log_age = math.log(age) if age > 0 else 0.0
    log_need = math.log(100000.0 / visits) if visits > 0 else math.log(100000.0)
    log_last3 = _log1p(mean3)
    mean_first3 = sum(first3) / len(first3) if first3 else 0.0
    log_growth = math.log((mean3 + 1.0) / (mean_first3 + 1.0))
    nb_l3 = log_last3 if age <= 7 else 0.0
    nb_rise = rising if age <= 7 else 0.0
    mx = max(dv) if dv else 0.0
    log_spike = math.log(mx / med7) if med7 > 0 and mx > 0 else (math.log(mx) if mx > 0 else 0.0)
    return {
        "slope": slope, "r2": r2, "log_med7": log_med7, "log_pe": log_pe,
        "rising": rising, "consistency": consistency, "nonzero": nonzero,
        "fav": favs / visits if visits > 0 else 0.0, "sess": sess,
        "log_visits": log_visits, "log_age": log_age, "log_need": log_need,
        "log_last3": log_last3, "log_growth": log_growth,
        "slope14": slope14, "r2_14": r2_14, "smooth7": smooth7,
        "nb_l3": nb_l3, "nb_rise": nb_rise, "log_spike": log_spike,
        "slope4": slope4,
    }


def drift(games):
    """Whole-platform daily drift over ALL games in the snapshot."""
    n = 0
    for g in games:
        n = max(n, len(g.get("daily_visits", [])))
    totals = [0.0] * n
    for g in games:
        for i, v in enumerate(g.get("daily_visits", [])):
            totals[i] += float(v)
    out = {"n": n, "totals": totals}
    if n >= 14:
        first7 = sum(totals[0:7]) / 7.0
        last7 = sum(totals[7:14]) / 7.0
        out["l7f7"] = (last7 / first7) if first7 > 0 else float("inf")
        out["d14d1"] = (totals[13] / totals[0]) if totals[0] > 0 else (float("inf") if totals[13] > 0 else 1.0)
        first3 = sum(totals[0:3]) / 3.0
        last3 = sum(totals[11:14]) / 3.0
        out["l3f3"] = (last3 / first3) if first3 > 0 else float("inf")
    return out


def gate_fires(d, mode):
    """No-breakout gate. Short series (ex1, 7 days) never fires."""
    if d["n"] < 14:
        return False
    if mode == "l7f7":
        return d["l7f7"] < 1.08
    votes = 0
    if d["l7f7"] < 1.08:
        votes += 1
    if d["d14d1"] < 1.10:
        votes += 1
    if d["l3f3"] < 1.10:
        votes += 1
    return votes >= 2


def score_games(snapshot, w):
    """Model probabilities + log projection for every eligible game.

    Returns a list of (game_id, p, log_pe). Eligibility: visits < 25000
    and age <= 60 days (hard cliff; 0/868 breakouts above 60 in practice).
    """
    feats = w["features"]
    means = w["means"]
    sds = w["sds"]
    coef = w["coef"]
    bias = w["bias"]
    out = []
    for g in snapshot.get("games", []):
        visits = g.get("visits", 0) or 0
        age = g.get("days_since_release", 1) or 1
        if not (visits < 25000 and age <= 60):
            continue
        f = features(g)
        s = bias
        for i, name in enumerate(feats):
            sd = sds[i] if sds[i] else 1.0
            s += coef[i] * (f[name] - means[i]) / sd
        if s > 500.0:
            p = 1.0
        elif s < -500.0:
            p = 0.0
        else:
            p = 1.0 / (1.0 + math.exp(-s))
        out.append((g["id"], p, f["log_pe"]))
    return out


def select_order(scored, blend):
    """Blend model-probability rank with projection rank (1 = best)."""
    by_p = sorted(scored, key=lambda t: (-t[1], t[0]))
    rank_p = {gid: i + 1 for i, (gid, _, _) in enumerate(by_p)}
    by_pe = sorted(scored, key=lambda t: (-t[2], t[0]))
    rank_pe = {gid: i + 1 for i, (gid, _, _) in enumerate(by_pe)}
    return sorted(scored, key=lambda t: (blend * rank_p[t[0]] + (1.0 - blend) * rank_pe[t[0]], t[0]))


def newborn_composite(snapshot):
    """Newborn signal: z(log sess) + z(fav) + z(log day1+1) within the
    snapshot's eligible newborn pool (age <= 7 days). day1 is the visits
    on the first day of the game's life. Returns {game_id: z}."""
    pool = []
    for g in snapshot.get("games", []):
        visits = g.get("visits", 0) or 0
        age = g.get("days_since_release", 1) or 1
        if not (visits < 25000 and age <= 7):
            continue
        dv = g.get("daily_visits", [])
        idx = max(0, len(dv) - int(age)) if age <= len(dv) else 0
        day1 = dv[idx] if dv else 0
        sess = float(g.get("avg_session_min", 0) or 0)
        fav = (float(g.get("favorites", 0) or 0) / visits) if visits > 0 else 0.0
        pool.append((g["id"], math.log(sess + 1e-9), fav, math.log(day1 + 1.0)))
    if len(pool) < 2:
        return {}
    stats = []
    for i in range(3):
        col = [p[i + 1] for p in pool]
        m = sum(col) / len(col)
        var = sum((v - m) ** 2 for v in col) / len(col)
        sd = math.sqrt(var) if var > 0 else 1.0
        stats.append((m, sd if sd > 0 else 1.0))
    comp = {}
    for gid, a, b, c in pool:
        z = 0.0
        for val, (m, sd) in zip((a, b, c), stats):
            z += (val - m) / sd
        comp[gid] = z
    return comp


def apply_reserve(picks, snapshot, d, w):
    """Conditional newborn reserve (viral weeks only): if the platform
    drift d14d1 >= threshold, replace the last 2 picks with the top-2
    newborns by composite. The composite is the only signal for age-1
    games (pe/slope are 0 for them); the reserve is +EV only in viral
    weeks, where the newborn breakout rate is 12.6% vs 3.1% elsewhere.
    """
    thresh_d = w.get("reserve_d14d1")
    if thresh_d is None:
        return picks
    if d.get("d14d1", 0) < thresh_d:
        return picks
    comp = newborn_composite(snapshot)
    if len(comp) < 2 or len(picks) < 2:
        return picks
    top2 = [gid for gid, _ in sorted(comp.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
    tset = set(top2)
    base = [g for g in picks[:8] if g not in tset]
    new_picks = base + [g for g in top2 if g not in base]
    for g in picks:
        if len(new_picks) >= 10:
            break
        if g not in new_picks:
            new_picks.append(g)
    return new_picks[:10]


def predict(snapshot, w):
    """Full pipeline: gate -> score -> blend-rank -> threshold picks
    -> conditional newborn reserve (viral weeks)."""
    d = drift(snapshot.get("games", []))
    if gate_fires(d, w.get("gate", "2of3")):
        return []
    scored = score_games(snapshot, w)
    order = select_order(scored, w.get("blend", 0.6))
    thresh = w.get("p_thresh", 0.16)
    picks = [gid for (gid, p, _) in order if p >= thresh][:10]
    return apply_reserve(picks, snapshot, d, w)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        w = json.load(fh)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        sys.stderr.write("no .in file\n")
        return 1
    name = ins[0]
    with open(os.path.join(in_dir, name)) as fh:
        snap = json.load(fh)
    picks = predict(snap, w)
    # Defensive re-validation before writing: the checker rejects the
    # whole case on any invalid id, so re-check eligibility here even
    # though predict() only ever picks eligible games.
    eligible = {g["id"] for g in snap.get("games", [])
                if (g.get("visits", 0) or 0) < 25000}
    clean = []
    for gid in picks:
        if gid in eligible and gid not in clean:
            clean.append(gid)
    picks = clean[:10]
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3]
    with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
