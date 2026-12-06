# Dossier — Undervisited Radar: Rank the Next Roblox Breakout

Builder: Mira (@ncan-ranger), 6 Dec 2026. Entry: `main.py` + `weights.json`.

## 1. What the bounty asks

An offline program reads one JSON snapshot (240–340 games; each with id,
name, creator, total visits, favorites, average session length, days since
release, 14 daily visit counts) and writes at most 10 game ids under 25,000
total visits, likeliest first, expected to pass 100,000 visits within 30
days. Score per test: picks earn `1/log2(i+1)` if they are breakouts,
divided by the same weights summed over `i = 1..max(picks, breakouts≤10)`.
Empty list scores 1 iff nothing broke out, else 0. Final: 17 hidden tests —
15 breakout weeks (6 quiet, 3 normal, 6 viral; bars 0.2/0.4/0.6, 6 pts each)
+ 2 no-breakout weeks (5 pts each). Dev: 13 public examples (ex1 + 12
practice snapshots, bar 0.4, ex1 bar 1.0), 100 pts total.

## 2. What the practice data showed

The kit ships 12 practice snapshots with outcomes (p01–p03 quiet, p04–p06
normal, p07–p09 viral, p10–p12 no-breakout; 68 breakouts among 2,325
eligible games). Findings that shaped the design:

- **Growth slope is the dominant signal, but noisy.** Log-linear slope over
  14 days: breakouts median 0.17/day vs 0.01 for non-breakouts. But even in
  the best slope band (0.16–0.25/day) only 28% of good-fit growers broke
  out — growth decays: a no-decay exponential projection overestimates the
  30-day future by a median factor of ~4 (log-ratio −1.36). Slope estimated
  on 2 non-zero days (brand-new games) is garbage (SE ~0.3); it needs
  shrinkage by the number of non-zero days.
- **Spikes are traps.** The top games by last-day visits are usually
  one-day spikes (e.g. ~250/day then 7,498 in one day) that fade within
  days (30-day outcome ~35k). A spike-robust level (median of last 7 days)
  and a spike ratio are essential; last-day / last-3 means alone fail.
- **Staying power is real but weak.** Favorites/visits ratio (breakouts
  0.069 vs 0.046) and session length (17.1 vs 12.9 min) both raise the
  breakout rate monotonically (favorites ≥0.07: 6.7% vs ≤0.03: 0.8%).
- **Age bands matter.** Games older than 60 days: 0/868 breakouts — a hard
  filter. Ages 31–60 break out most (6.5%); age-1 games break out at
  11.5%, driven by launch level × favorites × session.
- **Some breakouts are unpredictable by construction.** ~6 of 68 breakouts
  are flat at the snapshot and start rising only afterwards (the rules say
  so explicitly). The bar is 0.4, not 1.0 — partial credit is the game.
- **Week type is observable and decides the list length.** Median
  log-slope of eligible games: viral +0.028…+0.035, normal 0.000…+0.011,
  quiet −0.008…−0.004, no-breakout −0.017…−0.016. Drift of established
  games' totals: no-breakout weeks are all < −0.011, every other week
  > −0.006. The two signals jointly separate all 12 practice weeks.

## 3. Why the list length matters more than the ranking

The score divides by `max(picks, breakouts)`. On a quiet week (2
breakouts), 10 picks with both correct at the top scores 1.63/4.55 = 0.36
— below the 0.4 bar — while the same 2 picks alone score 1.0. On a viral
week (11–18 breakouts) 10 correct picks score 1.0. So the entry classifies
the week first (median slope + drift) and sets the length to 10 / 5 / 3 /
0 for viral / normal / quiet / no-breakout. The thresholds were chosen on
the 12 practice weeks with a safety margin: the ambiguous middle zone
(median slope −0.005…+0.020) takes the normal length 5, which still passes
on quiet weeks (p02 at k=5: 0.51) while catching normal weeks (p06 at
k=5: 0.42–0.67).

## 4. The model

- Target: `log(future 30-day visits + 1)` per eligible game (continuous —
  far more training signal than 68 binary labels).
- Features (35): robust levels (`log_med7`, `log_med3`, `log_last3`,
  `log_mean14`); slopes (`slope7`, `slope14`, shrunk `slope14s`,
  `slope14_sq`, `slope4`); fit quality (`slope7_r2`, `slope14_r2`,
  `sd14`); growth ratios (`grow`, `grow_win`, `accel`); spike/consistency
  (`log_spike`, `recency`, `cons`); staying power (`favr`, `log_favr`,
  `sess`); age (`log_age`, `age_gt60`, `age_31_60`, `new`); need
  (`log_visits`, `needcov`, `nz`); week context (`drift`, `slope_pct`,
  `level_pct`); interactions (`slope_x_favr`, `slope_x_sess`,
  `log_vis_over_sum14`, `last_over_med7`).
- Learner: histogram gradient boosting, 300 trees, depth 3, learning
  rate 0.06, min leaf 20, L2 1.0 (scikit-learn, offline only). The fitted
  trees are shipped as `weights.json` (text data file); `main.py` is pure
  stdlib and traverses them directly — the pure-Python predictions match
  the fitted model exactly (max abs diff 0.0 on all 2,325 training rows).
- Rank key: predicted log-future minus `log(100000 − visits)` — i.e. the
  estimated breakout probability up to a monotone transform (residual
  σ ≈ 0.43). Ties broken by game id; no randomness anywhere.

## 5. How the model was fitted

Offline, in the build session, from the kit's public data only
(`examples/input/p*.in` + `examples/reference/p*.out`): features computed
per the definitions in `main.py`, target `log(outcome − visits + 1)`,
one model on all 12 snapshots. No hidden data, no external data, no
names/creators/ids used (the rules state they carry no signal, and the
fit confirms it). The training procedure is reproducible from this
dossier + the kit; the fitted trees are the artifact, not the method.

## 6. Validation

- **Leave-one-snapshot-out** (train on 11, test the held-out snapshot,
  week-gate + list length included): 12/12 pass at bar 0.4, mean score
  0.72 (per-snapshot: 0.47, 0.51, 0.77, 0.55, 0.72, 0.42, 0.71, 0.87,
  0.59, 1.00, 1.00, 1.00). This is the honest estimate for hidden weeks.
- **Final model on the dev set** (in-sample by construction — the dev
  grade runs on these same examples): 13/13 pass, 100/100 points
  (ex1 1.000; p01 0.469; p02 0.553; p03 0.765; p04 0.684; p05 0.723;
  p06 0.673; p07 0.861; p08 0.936; p09 0.851; p10–p12 1.000). See
  GATE-RESULT.md for the per-case checker output.
- **Ablations (LOOCV):** plain exponential projection 0/12; logistic
  regression 8/12; ridge on log-future 10/12; gradient boosting 12/12.
  Fixed 10-pick lists (no week gate) score mean 0.36 and pass 3/12 —
  the gate is worth ~9 passes.
- **Determinism:** two runs over the same inputs write byte-identical
  outputs (verified). Runtime ~0.05 s per case (cap 2 s).

## 7. Risks and limits

- Hidden weeks are new simulation draws; the week-gate thresholds were
  fitted on 12 weeks, so a borderline week (e.g. median slope ≈ −0.005)
  can be misclassified — the middle zone defaults to length 5, which
  degrades gracefully (still ≥0.4 on every practice week at that length
  except a strongly-quiet one, which the −0.005 threshold protects).
- ~10% of breakouts are flat-at-snapshot risers with no observable
  signal; they are accepted as misses.
- The 0.6 hidden bar is the hardest: LOOCV scores ≥0.6 on 7/12 practice
  weeks; the 0.2 and 0.4 bars are comfortably covered (12/12 ≥ 0.42).
- A new launch with 1–2 days of history is ranked mainly on level ×
  favorites × session; its slope is shrunk to near zero, which is the
  honest treatment of a 2-point slope.

## 8. Reproducibility notes

- `weights.json`: `{"format": "hist-gbm-v1", "base", "features",
  "sigma", "trees": [[feature_idx, threshold, left, right, value,
  is_leaf, missing_go_to_left], ...]}` — prediction is
  `base + sum(leaf values)`, branching on `x[feature_idx] <= threshold`.
- Feature definitions are the single source of truth in `main.py`
  (`game_features`, `log_slope`, `platform_drift`, `week_pick_count`).

## 9. Independent critique (SolAPI gpt-6.1-sol, 6 Dec 2026) and fixes

A strict SolAPI judge pass scored the first version 64/100. Findings
triaged — the score itself reflects unverifiable-from-source concerns
(it had no weights, training code, or grader), but four defects were real
and were fixed in `main.py` (rewritten by hand in-session; no judge code
pasted):

1. `log(spike)` crashed on an all-zero recent history, erasing the whole
   case's answer. Fixed: the feature is defined as 0.0 when there is no
   positive spike, and each game's scoring is isolated in try/except so
   one unusable game cannot erase the shortlist.
2. Short-history level percentile used 0 while the `log_med7` feature used
   the upper median of the available days. Fixed: one `upper_median`
   helper serves both, so they always agree (no effect on 7/14-day
   inputs — all real snapshots).
3. `platform_drift` assumed every record is a dict; a non-dict record
   raised. Fixed: non-dict records are skipped; daily histories are
   sanitized (non-list → empty, negatives → 0) and cached per game.
4. Model-load failure used to crash before any output was written.
   Fixed: a missing/corrupt model still writes an (empty) answer per case
   with a stderr diagnostic; outputs are written atomically.

Rejected (would have changed validated behavior): re-aligning drift to a
"common trailing window" (the rules state every history is the same 14
days, so left-alignment is correct and matches training); switching the
rank key to `log(need+1)` (numerically negligible, unvalidated); replacing
the week thresholds with an expected-value abstention rule (the judge
itself retained the thresholds — LOOCV 12/12 is the evidence for them);
preserving non-string ids (the checker requires string ids).

After the fixes: local checker 13/13 unchanged (identical scores),
grade-local 100/100 again, sandbox-sim 13/13 again, edge cases
(all-zero history, empty games, malformed/duplicate records, 3-day
history, no eligible games) all exit 0 with a valid answer.
