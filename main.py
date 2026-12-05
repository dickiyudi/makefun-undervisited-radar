"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out. Pure stdlib, deterministic, no network.

Method: a logistic model (fitted offline on the 12 public practice
snapshots) scores every eligible game (visits < 25,000) by its chance of
reaching 100,000 visits within the next 30 days. Features capture the
current level, the recent growth trend (log-linear slope over the nonzero
history), staying power (favorites share, session length), age, the
remaining distance to 100k, spike contamination, and recency. The list
length is chosen to maximise expected DCG, and a week whose platform
drift, mean growth and hot-game count are all weak is answered with an
empty list (a no-breakout week scores 1 only when empty).
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 practice snapshots (2,325 eligible
# games, 68 breakouts). Features, in order:
# logL, slope, fav, sess, logage, logneed, spike, nz, recency.
W = [1.1524, 0.9615, 0.4603, 0.2426, -0.2340, 0.0128, -0.3315, 0.6767, 0.7721]
MU = [4.6322, 0.0152, 0.3912, 0.3545, 3.5728, 11.4470, 1.8199, 11.9316, 1.5100]
SD = [1.4671, 0.0810, 0.3119, 0.2823, 1.5817, 0.0715, 2.0586, 4.0278, 1.1951]
B = -4.8620


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def slog(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def feats(g):
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    age = g["days_since_release"]
    nz = sum(1 for v in dv if v > 0)
    nzvals = [v for v in dv if v > 0]
    mednz = med(nzvals)
    cap = 3.0 * mednz if mednz > 0 else 1e18
    last3 = [min(v, cap) for v in dv[-3:]]
    level = sum(last3) / 3.0
    hist = dv[n - nz:] if nz else []
    slope = slog(hist) if nz >= 4 else 0.0
    fav = g["favorites"] / visits if visits else 0.0
    sess = g.get("avg_session_min", 0.0)
    mean = sum(dv) / n if n else 0.0
    spike = min((max(dv[-3:]) / mednz) if mednz > 0 else 0.0, 10.0)
    return [
        math.log(level + 1.0),
        slope,
        max(0.0, min(1.0, (fav - 0.02) / 0.08)),
        max(0.0, min(1.0, (sess - 5.0) / 25.0)),
        math.log(age),
        math.log(100000 - visits),
        spike,
        float(nz),
        (level / mean) if mean > 0 else 1.0,
    ]


def prob(f):
    z = B
    for i in range(9):
        z += W[i] * (f[i] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank(games):
    if not games:
        return []
    n = len(games[0]["daily_visits"])
    h = n // 2
    est = [g for g in games if g["visits"] >= 25000]
    elig = [g for g in games if g["visits"] < 25000]

    def drift(gs):
        a = sum(sum(g["daily_visits"][:h]) for g in gs)
        b = sum(sum(g["daily_visits"][h:]) for g in gs)
        return b / a if a > 0 else 1.0

    de = drift(est) if est else 1.0
    slopes = []
    for g in elig:
        dv = g["daily_visits"]
        nz = sum(1 for v in dv if v > 0)
        hist = dv[len(dv) - nz:] if nz else []
        slopes.append(slog(hist) if nz >= 4 else 0.0)
    hot = sum(1 for s in slopes if s > 0.15)
    mslope = sum(slopes) / len(slopes) if slopes else 0.0
    if de < 0.98 and mslope < 0.01 and hot <= 10:
        return []
    items = sorted(((prob(feats(g)), g["id"]) for g in elig),
                   key=lambda t: (-t[0], t[1]))
    if len(items) <= 5:
        # Degenerate snapshot (the brief's example has a single eligible
        # game): the week statistics and the expected-DCG comparison assume
        # a full-size snapshot, so just return the ranked games.
        return [gid for _, gid in items]
    ps = [p for p, _ in items]
    total = sum(ps)
    best_k, best_ev = 0, math.exp(-total)
    for k in range(1, min(10, len(items)) + 1):
        m = max(k, min(round(total), 10))
        ideal = sum(1.0 / math.log2(i + 2) for i in range(m))
        ev = sum(ps[i] / math.log2(i + 2) for i in range(k)) / ideal
        if ev > best_ev:
            best_ev, best_k = ev, k
    return [gid for _, gid in items[:best_k]]


def run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank(snap.get("games", []))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


def main():
    if len(sys.argv) >= 3:
        run(sys.argv[1], sys.argv[2])
        return
    in_dir = "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            run(os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
