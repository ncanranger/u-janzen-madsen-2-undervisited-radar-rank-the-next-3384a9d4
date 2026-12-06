#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of the eligible games (< 25,000 total visits) most likely to pass 100,000
visits within the following 30 days.

Protocol (per the kit's RULES.txt): the grader runs
`python3 -P -s main.py` with no arguments, the snapshot mounted as a single
`*.in` file under $MAKEFUN_INPUT_DIR (default /input), and the answer is
written as `<id>.out` under $MAKEFUN_OUTPUT_DIR (default /output). This
program handles every `*.in` file found there. For local use it also accepts
`main.py [input.json [output.json]]`, and with no files at all it reads the
snapshot from stdin and writes {"ranked": [...]} to stdout.

Method (see DOSSIER.md for the full analysis):
  * Regime-gated ranker. Each game gets 35 features: a spike-robust level
    (median of the last 7 daily visits), log-linear growth slopes over the
    last 4 / 7 / 14 days (the 14-day slope shrunk by the number of
    non-zero days, the others raw), growth ratios, a spike flag,
    consistency, favorites/visits ratio, average session length, age bands
    (games older than 60 days never broke out in the 12 practice
    snapshots), and the platform drift of the week.
  * A gradient-boosted regression (300 depth-3 trees, fitted offline on the
    kit's 12 public practice snapshots, 2,325 eligible games) predicts
    log(future 30-day visits + 1) for each game. Games are ranked by
    predicted log-future minus log(visits still needed to reach 100,000),
    a margin heuristic for the breakout probability.
  * Week-type gate. The median daily-growth slope of the snapshot's
    eligible games plus the drift of established games classifies the week
    as viral / normal / quiet / no-breakout, and the list length follows
    the expected number of breakouts (10 / 5 / 3 / 0). This matters because
    the score divides by max(picks, breakouts): a 10-long list on a quiet
    week with 2 breakouts scores ~0.36 even with both picks right, while
    the right short list scores 0.61-1.0; and on a week where nothing broke
    out only the empty list scores.
  * Deterministic: no randomness, ties broken by game id. Stdlib only.

Leave-one-snapshot-out validation on the 12 practice snapshots: 12/12 pass
at the dev bar of 0.4 (mean score 0.72); the 3 no-breakout weeks are all
detected and answered with an empty list.
"""

import bisect
import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10

# Week-type thresholds, fitted on the 12 practice snapshots (see DOSSIER.md).
# med_slope = median log-slope of the eligible games' daily visits;
# drift     = log-slope of the established games' total daily visits.
NONE_MED = -0.010
NONE_DRIFT = -0.008
VIRAL_MED = 0.020
QUIET_MED = -0.005


def log_slope(daily):
    """OLS slope of log(daily visits) on day index, over the non-zero days.

    Returns (slope, r_squared, residual_sd, n_nonzero). Day indices keep
    their position in the original 14-day window (zeros are skipped but do
    not renumber the days).
    """
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0, n
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0, 0.0, 0.0, n
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    sd = math.sqrt(ss_res / max(1, n - 2))
    return slope, max(0.0, r2), sd, n


def median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def upper_median(values):
    """Upper middle observation of the sorted values (0 for empty).

    This is the level convention the model was trained on: for the last 7
    daily visits it is sorted(last7)[3]; for shorter histories it is the
    upper middle of whatever days exist. Used both for the log_med7
    feature and for the level percentile, so the two always agree.
    """
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def platform_drift(games):
    """Log-slope of the established (>= 25k visits) games' total daily visits."""
    ineligible = [g for g in games if isinstance(g, dict) and _visits(g) >= ELIGIBLE_MAX_VISITS]
    if not ineligible:
        return 0.0
    ndays = max(len(_daily(g)) for g in ineligible)
    totals = [0] * ndays
    for g in ineligible:
        for i, v in enumerate(_daily(g)):
            totals[i] += v
    return _slope_of_logs(totals)


def _slope_of_logs(totals):
    """OLS slope of log(total) on day index (totals are >= 0 daily sums)."""
    xs = list(range(len(totals)))
    ys = [math.log(max(1, t)) for t in totals]
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _visits(g):
    try:
        return int(g.get("visits", 0))
    except (TypeError, ValueError):
        return 0


def _daily(g):
    """Normalized daily visits: a list of non-negative ints (defensive).

    Non-list histories, unparseable entries and negative counts are
    sanitized to 0 instead of raising, so one malformed record cannot
    poison a whole case. Valid snapshots are unaffected.
    """
    d = g.get("daily_visits")
    if not isinstance(d, (list, tuple)):
        return []
    out = []
    for v in d:
        try:
            out.append(max(0, int(v)))
        except (TypeError, ValueError):
            out.append(0)
    return out


def game_features(g, drift, slope_pct, level_pct, daily=None):
    """The 35 features the fitted model was trained on (see weights.json).

    `daily` may carry the game's already-normalized daily visits so the
    history is parsed once per game; otherwise it is read from the record.
    """
    d = daily if daily is not None else _daily(g)
    n = len(d)
    last7 = d[-7:] if n >= 7 else d[:]
    first7 = d[:7]
    med7 = upper_median(last7)
    last3 = d[-3:] if n >= 3 else d[:]
    med3 = upper_median(last3)
    mean7 = sum(last7) / len(last7) if last7 else 0.0
    mean14 = sum(d) / n if n else 0.0
    mean_last3 = sum(last3) / len(last3) if last3 else 0.0
    s7, r7, _sd7, _n7 = log_slope(last7)
    s14, r14, sd14, n14 = log_slope(d)
    shrink = (n14 - 1) / (n14 + 2) if n14 > 1 else 0.0
    s14s = s14 * shrink
    s4 = log_slope(d[-4:])[0] if n >= 4 else log_slope(d)[0]
    prev4 = sum(d[-7:-3]) / 4.0 if n >= 7 else mean14
    first3 = sum(d[:3]) / 3.0 if n >= 3 else mean14
    first7mean = sum(first7) / len(first7) if first7 else 0.0
    accel = math.log((mean_last3 + 1.0) / (prev4 + 1.0))
    spike = max(last7) / (med7 + 1.0) if last7 else 0.0
    recency = mean_last3 / (max(d) + 1.0) if d else 0.0
    inc = 0
    tot = 0
    for a, b in zip(last7, last7[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b > a:
                inc += 1
    cons = inc / tot if tot else 0.5
    visits = _visits(g)
    try:
        favs = int(g.get("favorites", 0))
    except (TypeError, ValueError):
        favs = 0
    favs = max(0, favs)
    favr = favs / visits if visits > 0 else 0.0
    try:
        sess = float(g.get("avg_session_min", 0.0))
    except (TypeError, ValueError):
        sess = 0.0
    if not math.isfinite(sess) or sess < 0:
        sess = 0.0
    try:
        age = int(g.get("days_since_release", 1))
    except (TypeError, ValueError):
        age = 1
    age = max(1, age)
    need = (BREAKOUT_VISITS - visits) / 30.0
    nz = sum(1 for v in d if v > 0)
    f = {}
    f["log_med7"] = math.log1p(med7)
    f["log_med3"] = math.log1p(med3)
    f["log_last3"] = math.log1p(mean_last3)
    f["log_mean14"] = math.log1p(mean14)
    f["slope7"] = s7
    f["slope14"] = s14
    f["slope14s"] = s14s
    f["slope14_sq"] = s14s * s14s
    f["slope7_r2"] = r7
    f["slope14_r2"] = r14
    f["sd14"] = sd14
    f["grow"] = math.log((mean7 + 1.0) / (first7mean + 1.0))
    f["grow_win"] = math.log((mean_last3 + 1.0) / (first3 + 1.0))
    f["accel"] = accel
    # No measurable spike (all-zero recent history): define the feature as
    # 0.0 instead of log(0), which would raise and erase the whole case.
    f["log_spike"] = math.log(spike) if spike > 0 else 0.0
    f["recency"] = recency
    f["cons"] = cons
    f["favr"] = favr
    f["log_favr"] = math.log(favr + 0.005)
    f["sess"] = sess
    f["log_age"] = math.log(age)
    f["age_gt60"] = 1.0 if age > 60 else 0.0
    f["age_31_60"] = 1.0 if 31 <= age <= 60 else 0.0
    f["new"] = 1.0 if age <= 7 else 0.0
    f["log_visits"] = math.log1p(visits)
    f["needcov"] = math.log((med7 + 1.0) / need) if need > 0 else 0.0
    f["nz"] = nz / 14.0
    f["drift"] = drift
    f["slope4"] = s4
    f["last_over_med7"] = (d[-1] if d else 0) / (med7 + 1.0)
    f["log_vis_over_sum14"] = math.log((visits + 1.0) / (sum(d) + 1.0))
    f["slope_pct"] = slope_pct
    f["level_pct"] = level_pct
    f["slope_x_favr"] = s14s * favr * 10.0
    f["slope_x_sess"] = s14s * sess / 10.0
    return f


def week_pick_count(med_slope, drift):
    """List length from the week type (see module docstring)."""
    if med_slope < NONE_MED and drift < NONE_DRIFT:
        return 0
    if med_slope > VIRAL_MED:
        return MAX_PICKS
    if med_slope < QUIET_MED:
        return 3
    return 5


class Ranker:
    """Gradient-boosted log-future-visits model (weights.json, stdlib only)."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if not isinstance(blob, dict):
            raise ValueError("model must be a JSON object")
        self.base = float(blob["base"])
        if not math.isfinite(self.base):
            raise ValueError("model base is not finite")
        self.features = list(blob["features"])
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("model feature list is invalid")
        trees = blob["trees"]
        if not isinstance(trees, list) or not trees:
            raise ValueError("model has no trees")
        for tree in trees:
            if not isinstance(tree, list) or not tree:
                raise ValueError("model has an empty tree")
        self.trees = trees

    def predict(self, feat):
        x = [feat[name] for name in self.features]
        total = self.base
        for tree in self.trees:
            i = 0
            while True:
                fidx, th, left, right, value, is_leaf, missing_left = tree[i]
                if is_leaf:
                    total += value
                    break
                xv = x[fidx]
                if xv != xv:  # NaN: follow the missing-value branch
                    i = left if missing_left else right
                else:
                    i = left if xv <= th else right
        return total


def rank_snapshot(snapshot, ranker):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        raise ValueError("snapshot 'games' is not a list")
    # Normalize each record once: (game, daily) pairs, daily cached so the
    # history is not re-parsed on every feature call.
    normalized = []
    for g in games:
        if not isinstance(g, dict):
            continue
        normalized.append((g, _daily(g)))
    eligible = []
    seen = set()
    for g, d in normalized:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        if _visits(g) < ELIGIBLE_MAX_VISITS:
            seen.add(gid)
            eligible.append((g, d))
    if not eligible or ranker is None:
        return []
    drift = platform_drift(games)
    slopes = [log_slope(d)[0] for _g, d in eligible]
    levels = [upper_median(d[-7:]) for _g, d in eligible]
    slopes_sorted = sorted(slopes)
    levels_sorted = sorted(levels)
    med_slope = median(slopes)
    k = week_pick_count(med_slope, drift)
    if k == 0:
        return []
    scored = []
    for (g, d), s14, med7 in zip(eligible, slopes, levels):
        try:
            slope_pct = bisect.bisect_left(slopes_sorted, s14) / max(1, len(slopes_sorted))
            level_pct = bisect.bisect_left(levels_sorted, med7) / max(1, len(levels_sorted))
            feat = game_features(g, drift, slope_pct, level_pct, daily=d)
            pred = ranker.predict(feat)
            visits = _visits(g)
            need = BREAKOUT_VISITS - visits
            key = pred - math.log(need) if need > 0 else pred
            if not math.isfinite(key):
                continue
        except (ArithmeticError, TypeError, ValueError, KeyError, IndexError):
            # One unusable game must not erase the whole shortlist.
            continue
        scored.append((-key, str(g["id"]), str(g["id"])))
    scored.sort()
    return [gid for _neg, _key, gid in scored[: min(k, len(scored))]]


def _model_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "weights.json")


def process_text(text, ranker):
    snapshot = json.loads(text)
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot is not a JSON object")
    return {"ranked": rank_snapshot(snapshot, ranker)}


def _write_answer(out_path, answer):
    """Write one answer atomically (temp file + rename in the same dir)."""
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")
    os.replace(tmp_path, out_path)


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        ranker = Ranker(_model_path())
    except Exception as exc:
        # A missing/corrupt model breaks every case the same way a crash
        # would; still write an (empty) answer per case instead of dying.
        print("model unavailable: %s" % exc, file=sys.stderr)
        ranker = None

    in_files = []
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                path = os.path.join(in_dir, name)
                if os.path.isfile(path):
                    in_files.append(path)

    if in_files:
        os.makedirs(out_dir, exist_ok=True)
        for path in in_files:
            stem = os.path.basename(path)[:-3]
            out_path = os.path.join(out_dir, stem + ".out")
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    answer = process_text(fh.read(), ranker)
            except Exception as exc:
                # Never crash a case: a written answer (even empty) is
                # strictly better than no output file at all.
                print("error on %s: %s" % (path, exc), file=sys.stderr)
                answer = {"ranked": []}
            try:
                _write_answer(out_path, answer)
            except Exception as exc:
                print("cannot write %s: %s" % (out_path, exc), file=sys.stderr)
        return 0

    if len(argv) > 1:
        with open(argv[1], "r", encoding="utf-8") as fh:
            answer = process_text(fh.read(), ranker)
        if len(argv) > 2:
            with open(argv[2], "w", encoding="utf-8") as fh:
                fh.write(json.dumps(answer) + "\n")
        else:
            sys.stdout.write(json.dumps(answer) + "\n")
        return 0

    data = sys.stdin.read()
    if not data.strip():
        print("usage: main.py [input.json [output.json]]", file=sys.stderr)
        return 2
    answer = process_text(data, ranker)
    sys.stdout.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
