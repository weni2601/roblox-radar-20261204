#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games by breakout likelihood.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Python 3.13, standard library only, deterministic.

Method (from the research prose): a platform-drift gate answers [] in
no-breakout weeks; eligible games (visits < 25000, age <= 60 days) are
scored by a logistic regression over spike-robust growth features
(robust log-slope over the last 7 days with the max day dropped, a
30-day exponential projection with level decay, rising days, R^2,
consistency, favourites ratio, session length); picks with p >= 0.12,
at most 10, likeliest first. Weights live in weights.json (fitted from
the kit's 12 public practice snapshots).
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEATURES = ["pe", "rising", "age", "fav", "sess", "visits", "slope",
            "med7", "need", "r2", "cons", "nonzero"]


def load_weights():
    with open(HERE / "weights.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def game_features(g):
    """Spike-robust features for one game record."""
    d = [float(x) for x in g.get("daily_visits") or []]
    n = len(d)
    visits = float(g.get("visits", 0))
    age = float(g.get("days_since_release", 1))
    fav = float(g.get("favorites", 0)) / visits if visits > 0 else 0.0
    sess = float(g.get("avg_session_min", 0.0))
    # Robust log-slope over the last 7 days, max day dropped; R^2 of the fit.
    base = max(0, n - 7)
    idx = list(range(base, n))
    if len(idx) >= 3:
        jmax = max(idx, key=lambda i: d[i])
        idx = [i for i in idx if i != jmax]
    xs = [float(i - base) for i in idx]
    ys = [math.log(d[i] + 1.0) for i in idx]
    slope = 0.0
    r2 = 0.0
    if len(xs) >= 2:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0.0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            ss_tot = sum((y - my) ** 2 for y in ys)
            ss_res = sum((y - (my + slope * (x - mx))) ** 2
                         for x, y in zip(xs, ys))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # Median of the last 7 days (base daily rate); mean of the last 3.
    last7 = sorted(d[-7:]) if n else [0.0]
    m = len(last7)
    med7 = last7[m // 2] if m % 2 == 1 else 0.5 * (last7[m // 2 - 1] + last7[m // 2])
    mean3 = sum(d[-3:]) / min(3, n) if n else 0.0
    # 30-day exponential projection from the median base and robust slope,
    # with the level decaying at a ~30-day half-life.
    pe = 0.0
    for t in range(1, 31):
        pe += med7 * math.exp(slope * t) * (0.5 ** (t / 30.0))
    # Rising days among the last 6 diffs; consistency; non-zero days.
    diffs = [d[i + 1] - d[i] for i in range(max(0, n - 7), n - 1)]
    rising = sum(1 for x in diffs if x > 0)
    cons = (sum(1 for x in d[-7:] if x >= 0.5 * mean3) / min(7, n)
            if n and mean3 > 0 else 0.0)
    nonzero = (sum(1 for x in d[-7:] if x > 0) / min(7, n)) if n else 0.0
    need = 100000.0 / visits if visits > 0 else 1.0e9
    return {
        "pe": math.log10(max(pe, 1.0)),
        "rising": rising / 6.0,
        "age": math.log10(max(age, 1.0)),
        "fav": fav * 10.0,
        "sess": sess / 10.0,
        "visits": math.log10(max(visits, 1.0)),
        "slope": slope * 5.0,
        "med7": math.log10(max(med7, 1.0)),
        "need": math.log10(max(need, 1.0)),
        "r2": r2,
        "cons": cons,
        "nonzero": nonzero,
    }


def drift_gate(snapshot, thresh):
    """True when the week looks like a no-breakout week (answer []).

    All-games platform drift: mean(last 7 days) / mean(first 7 days).
    Undefined for short series (the brief's example): gate stays off.
    """
    games = snapshot.get("games") or []
    if not games:
        return True
    n = len(games[0].get("daily_visits") or [])
    if n < 14:
        return False
    totals = [0.0] * 14
    for g in games:
        dv = g.get("daily_visits") or []
        for i in range(14):
            totals[i] += float(dv[i])
    first = sum(totals[:7]) / 7.0
    last = sum(totals[7:]) / 7.0
    if first <= 0.0:
        return True
    return (last / first) < thresh


def rank(snapshot, model):
    weights = model["weights"]
    intercept = model["intercept"]
    p_thresh = float(os.environ.get("RADAR_P_THRESHOLD",
                                    model.get("p_threshold", 0.12)))
    gate_thresh = float(os.environ.get("RADAR_GATE",
                                      model.get("gate_threshold", 1.08)))
    age_max = model.get("age_max", 60)
    visits_max = model.get("visits_max", 25000)
    if drift_gate(snapshot, gate_thresh):
        return []
    scored = []
    for g in snapshot.get("games") or []:
        if g.get("visits", 0) >= visits_max:
            continue
        if g.get("days_since_release", 0) > age_max:
            continue
        f = game_features(g)
        z = intercept + sum(weights[name] * f[name] for name in FEATURES)
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        if p >= p_thresh:
            scored.append((p, str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:10]]


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    ins = sorted(in_dir.glob("*.in"))
    if not ins:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    in_path = ins[0]
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    model = load_weights()
    ranked = rank(snapshot, model)
    # Defensive re-validation: never write an invalid answer. rank() already
    # guarantees eligibility, uniqueness and the 10-pick cap; if anything
    # unexpected slipped through, drop it (an empty list is always valid)
    # instead of failing the test with a malformed answer.
    eligible = {str(g["id"]) for g in snapshot.get("games") or []
                if g.get("visits", 0) < model.get("visits_max", 25000)
                and g.get("days_since_release", 0) <= model.get("age_max", 60)}
    seen = set()
    valid = []
    for gid in ranked:
        if gid in eligible and gid not in seen:
            seen.add(gid)
            valid.append(gid)
    ranked = valid[:10]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (in_path.stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
