"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out. Pure Python 3 stdlib, deterministic, no network.

Method: a logistic model fitted offline on the 12 public practice
snapshots (2,325 eligible games, 68 breakouts) scores every eligible
game (visits < 25,000) by its chance of reaching 100,000 visits within
the next 30 days. The nine features are: the recent level (mean of the
last 3 daily counts, winsorised against spikes), the log-linear growth
slope over the nonzero history, the favorites share, the session
length, the age, the distance left to 100k, the spike contamination,
the number of nonzero days, and recency (recent level vs 14-day mean).
The list length is chosen to maximise expected DCG, and a week whose
platform drift, mean growth and hot-game count are all weak is answered
with an empty list (a no-breakout week scores 1 only when empty).
"""

import json
import math
import os
import sys

# Logistic model, fitted on the 12 practice snapshots (unweighted fit,
# L2 = 0.1, features standardised by their training mean / std).
# Feature order: loglevel, slope, fav, sess, logage, logneed, spike, nz,
# recency.
W = [1.5228, 1.004, 0.531, 0.3267, -0.7905, -0.0724, -0.2854, 1.7945, 1.6819]
MU = [4.6322, 0.0152, 0.0513, 13.8626, 3.5728, 11.447, 1.8199, 11.9316, 1.51]
SD = [1.4671, 0.081, 0.025, 7.0572, 1.5817, 0.0715, 2.0586, 4.0278, 1.1951]
B = -5.9572


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def _log_slope(vals):
    """Least-squares slope of log(v + 1) against the day index."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _features(g):
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    nz_vals = [v for v in dv if v > 0]
    nz = len(nz_vals)
    med = _median(nz_vals)
    cap = 3.0 * med if med > 0 else float("inf")
    last3 = [min(v, cap) for v in dv[-3:]]
    level = sum(last3) / 3.0
    hist = dv[n - nz:] if nz else []
    slope = _log_slope(hist) if nz >= 4 else 0.0
    fav = g["favorites"] / visits if visits else 0.0
    fav = min(0.10, max(0.02, fav))
    sess = min(30.0, max(5.0, float(g.get("avg_session_min", 0.0))))
    mean = sum(dv) / n if n else 0.0
    spike = min(max(dv[-3:]) / med, 10.0) if med > 0 else 0.0
    return [
        math.log(level + 1.0),
        slope,
        fav,
        sess,
        math.log(max(1, g["days_since_release"])),
        math.log(max(1, 100000 - visits)),
        spike,
        float(nz),
        (level / mean) if mean > 0 else 1.0,
    ]


def _prob(f):
    z = B
    for wi, mi, si, x in zip(W, MU, SD, f):
        z += wi * (x - mi) / si
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _rank(games):
    if not games:
        return []
    est = [g for g in games if g["visits"] >= 25000]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []

    # Platform signals for the no-breakout-week rule.
    def _drift(gs):
        # Each game's own half-length, so snapshots with uneven series
        # still split every game into its first and second half.
        a = 0
        b = 0
        for g in gs:
            dv = g["daily_visits"]
            h = len(dv) // 2
            a += sum(dv[:h])
            b += sum(dv[h:])
        return b / a if a > 0 else 1.0

    drift_est = _drift(est) if est else 1.0
    slopes = []
    for g in elig:
        dv = g["daily_visits"]
        nz = sum(1 for v in dv if v > 0)
        hist = dv[len(dv) - nz:] if nz else []
        slopes.append(_log_slope(hist) if nz >= 4 else 0.0)
    hot = sum(1 for s in slopes if s > 0.15)
    mean_slope = sum(slopes) / len(slopes) if slopes else 0.0
    if drift_est < 0.98 and mean_slope < 0.01 and hot <= 10:
        return []

    scored = sorted(
        ((_prob(_features(g)), g["id"]) for g in elig),
        key=lambda t: (-t[0], t[1]),
    )
    if len(scored) <= 5:
        # Degenerate snapshot (the brief's example has a single eligible
        # game): the week statistics and the expected-DCG comparison
        # assume a full-size snapshot, so just return the ranked games.
        return [gid for _, gid in scored]
    probs = [p for p, _ in scored]
    total = sum(probs)
    t_hat = min(10, int(round(total)))
    best_k, best_ev = 0, math.exp(-total)
    for k in range(1, min(10, len(scored)) + 1):
        m = max(k, t_hat)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(m))
        ev = sum(probs[i] / math.log2(i + 2) for i in range(k)) / ideal
        if ev > best_ev:
            best_ev, best_k = ev, k
    return [gid for _, gid in scored[:best_k]]


def _run(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = _rank(snap.get("games", []))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


def main():
    if len(sys.argv) >= 3:
        _run(sys.argv[1], sys.argv[2])
        return
    in_dir = "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            _run(
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )


if __name__ == "__main__":
    main()
