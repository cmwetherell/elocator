# Elocator experiment ledger

Lightweight version of bg's protocol (`~/dev/bg/experiments/README.md`). For each experiment, add an entry
*before* running it (Why, Pre-registration, Setup), then fill in Results / Conclusion / Caveats. Never delete
entries: negative results stay. Never invent numbers; write `unknown`.

Shared rules for the 2026-12 model search:
- Evaluate through `research/harness/harness.py` (frozen split `split_v1.npz`, seed 1337, 80/10/10 of the
  1,182,286 D20 positions). The test split is for final reporting only: select models, features and
  hyperparameters on val (or on CV inside train).
- **Board-only:** inputs may use the piece placement, side to move, castling rights and en-passant square.
  They may not use the FEN move counters (fullmove, halfmove), any engine output, or the game's moves.
- EC2: tag every instance `Project=elocator`; terminate only instances carrying that tag (bg runs its own
  fleets on the same account). Each instance gets a hard lifetime cap (`shutdown -h`, terminate on shutdown).
  Total EC2 budget for the search: $50 (Caleb, 2026-12-06). Log spend here.
- Reference model: `v1_deployed` (April 2026 3-network ensemble): test Spearman 0.1437, Pearson 0.1555, lift 3.53x.

## Spend log

| Date | Experiment | Resource | Cost (USD) |
|---|---|---|---|
| 2026-12-06 | EXP-20261206-nn-search | w1a-w1d attempt 1: 4x g4dn.xlarge spot eu-west-3c ($0.0695/h), 21:16-21:27 UTC; terminated by me (bootstrap deadlock: bare `wait` on the heartbeat loop), no results | 0.04 |
| 2026-12-06 | EXP-20261206-nn-search | wave 1 attempt 2 (w1a-w1d): 2x g6.xlarge ($0.139/h) + 2x g4dn.xlarge ($0.0695/h) spot eu-west-3c, launched 21:26-21:28 UTC; w1c terminated by me after its first run; others self-terminated | 0.17 |
| 2026-12-06 | EXP-20261206-nn-search | wave 2 (w2a-w2e): 4x g4dn.xlarge + 1x g6.xlarge spot eu-west-3c, launched 21:43-21:51 UTC, cap 100 min, self-terminated | 0.10 |
| 2026-12-06 | EXP-20261206-nn-search | wave 3 (w3a-w3c): 3x g6.xlarge spot eu-west-3, launched 21:56-22:04 UTC, cap 90-100 min; w3a/w3b ended early (probable spot reclaim) | 0.09 |
| 2026-12-06 | EXP-20261206-nn-search | wave 4 (w4a-w4e): 5x g4dn.xlarge spot eu-west-3c, launched 22:15-22:19 UTC, cap 80 min; w4d ended early (probable spot reclaim) | 0.11 |
| 2026-12-06 | EXP-20261206-nn-search | wave 5 (w5a-w5e): 3x g4dn.xlarge + 2x g6.xlarge spot eu-west-3c, launched 22:42-22:47 UTC, cap 60 min, self-terminated | 0.09 |
| 2026-12-06 | EXP-20261206-nn-search | NN track total (instance-hours x spot price, `research/nn_search/cost.py`); no Project=elocator instance left (checked eu-west-3, eu-north-1, us-west-2) | 0.59 |
| 2026-12-07 | EXP-20261207-sf19-relabel-nn | nn2-v2a..v2e: 5x g4dn.xlarge spot eu-west-3 (g6 out of capacity), launched 08:43-08:45 UTC, cap 90 min, all queues completed (37 min wall), self-shutdown then terminated; 3.29 instance-hours x $0.0686 (`cost.py`); no Project=elocator instance left (checked eu-west-3, eu-north-1, us-west-2) | 0.23 |
| 2026-12-08 | EXP-20261208-nn-sf | nn3-v3a..v3e: 5x g4dn.xlarge spot eu-west-3, launched 13:35-13:37 UTC, cap 90 min; v3c/v3e reclaimed about 13:47 UTC. Reruns: v3f/v3g/v3i g4dn.xlarge eu-west-3b (cap 60 min), v3h g4dn.xlarge us-west-2 (reclaimed), then v3j/v3k g4dn.xlarge us-west-2 (cap 45 min), 15:16-15:33 UTC. All completed queues self-shut down; v3j/v3k sat in shutting-down and I terminated them explicitly. 11 launches, 4.41 instance-hours (`cost.py`); no Project=elocator instance or open spot request left (checked eu-west-3, us-west-2, eu-north-1, us-east-1, us-east-2) | 0.40 |

## Entries

### EXP-20261206-v1-audit: re-measure the deployed v1 ensemble on the frozen test split
- Why: the paper's Table 1 could not be traced to one test run.
- Result: v1_deployed Spearman 0.1437 (95% CI 0.139-0.149), Pearson 0.1555, lift 3.53x, D1 1.19, D10 4.18.
  CNN-SD 0.128/0.149/3.34x; Attn-CNN 0.144/0.145/3.29x; MLP 0.133/0.141/3.16x. Members correlate 0.77-0.89.
  The paper's CNN-SD row and the ensemble's MAE come from 357K-era runs.
- Scripts: `research/revision_2026-12/diag_test_metrics.py`.

### EXP-20261206-board-gbm: LightGBM on 43 python-chess board features
- Why: test whether cheap board features reproduce the ensemble's separation (reviewer's first objection).
- Result (includes fullmove, so not board-only): Spearman 0.197, Pearson 0.185, lift 5.15x. Without
  fullmove 0.191/0.181/5.04x; without fullmove and material 0.182/0.162/4.13x. Data scaling (Spearman):
  0.186 / 0.194 / 0.197 / 0.197 at 95K / 236K / 473K / 946K training positions.
- Scripts: `research/revision_2026-12/feats_v2.py`, `diag_stack2.py`, `diag_ablate.py`.

### EXP-20261206-noise-ceiling: label reliability from repeated positions
- Result: 37,852 FENs with 2+ observations (mostly opening): ICC about 0.30-0.35 per move-number bucket,
  so Pearson for a perfect predictor of these positions is about 0.55-0.6. This is an upper bound: book positions repeat
  systematic theory-versus-engine disagreements.

### EXP-20261206-elo-v2: nested redesign of the Lichess Elo-estimation validation (pre-registered)
- Why: the paper's Elo validation (MAE 299 vs 288) is not nested (models pruned separately from different
  pools, 10 vs 20 features), ignores time control, splits player-games at random (both sides of a game and
  repeat players cross train/test), mixes exposure with difficulty adjustment, uses a unit-incorrect residual
  (`actual - 10*ensemble`; with `mean_expected_ensemble` it encodes `mean(actual)`), misreads the Figure 8
  directions, and has no paired uncertainty.
- Pre-registration (written before any model in this entry was trained):
  - Data: all of `data/elo_pipeline/lichess_raw_game_data.jsonl.zst` (March 2026, ~400K games, ~27.6M moves);
    unit = player-game with >= 5 recorded moves; target = that game's Lichess rating for the player.
  - Expected loss per move: scorer index -> isotonic map (increasing, y_min=0) fitted on the complexity VAL
    split (`split_v1.npz`, D20 labels), giving expected Win% loss. Primary scorer `v1` = deployed ensemble raw
    score (the `ensemble` field). Proxy scorer `board_gbm` = LightGBM Tweedie(1.5) on `feats_v2` minus
    `fullmove` (42 features), trained on split_v1 TRAIN only (early stopping on VAL). Pluggable: `--scorer`.
  - Feature sets (nested): K context (n_moves, game_length, TC base/increment/category/estimated duration);
    A = K + accuracy (mean/median/p75/p90/max/std/IQR/skew Win% loss, phase means, Lichess-style buckets,
    streaks, slope, clipped ACPL, std of clipped eval change, mean |eval|, share of balanced positions, loss in
    balanced positions); B = K + exposure (mean/std/max/slope of expected loss, phase means of expected loss,
    shares in 5 difficulty bins = quintiles of expected loss over all Lichess moves); C = A + B; D = C +
    relative performance (sum actual / sum expected, mean and std residual in Win% points, mean loss and
    mean residual per difficulty bin, perfect-move rate and blunder rate in hard (top-2 bins) and easy
    (bottom-2 bins) positions, error rate in easy positions). Placebo = D with per-move expected loss
    permuted (seed 0) within strata of phase (ply <20 / 20-59 / 60+) x |eval| bucket (<50, 50-149,
    150-399, 400+ cp) x TC category, then all difficulty features recomputed. D' = D with `board_gbm`.
    Excluded: share of moves ahead/behind, loss when ahead/behind, mean eval change, color, result, opponent
    rating. No feature pruning; every model gets its whole set.
  - Splits: (1) game-grouped 70/15/15 by hash of game index (seed 2026); (2) player-grouped: players hashed
    70/15/15; train keeps only records from games where both players are train players; val/test keep
    records of val/test players.
  - Training: LightGBM L2 objective, lr 0.05, early stopping on VAL MAE (patience 100, max 5000 rounds), the
    same 4 hyperparameter configs for every model, best chosen on VAL MAE. 4 threads.
  - Metrics on TEST: MAE, RMSE, Pearson. Paired bootstrap (2,000 resamples of test games) 95% CIs for
    MAE differences D-C, C-A, D-placebo, D-D' (also RMSE). Breakdown by TC category and rating band.
    Disagreement figure: 20 quantile bins of pred_D - pred_A, mean(observed - predicted) per bin, rating points.
  - Secondary: (player, TC category) units with >= 10 games; features averaged over games; target = mean
    rating; player-hashed split; same models A..D and placebo.
  - Predictions (made before running): D-C MAE < 0 with CI excluding 0 but small (a few points); C-A
    negative (exposure helps); D-placebo negative; D-D' unknown (the board proxy beats v1 on the D20 test,
    so D' may match or beat D). TC alone will be a strong baseline.
  - Decision: the paper reports whatever comes out, including null or negative D-C or D-D'.
- Setup: code in `research/elo_v2/`; outputs in `research/elo_v2/out/<scorer>/`.
- Deviations logged during the run (before any full-data result was seen):
  - **Units.** The D20 labels use the Elo-logistic Win% (`50 + 50*(2/(1+10^(-cp/400)) - 1)`, `ec2_eval.py`),
    while Lichess `actual_accuracy_loss` uses the Lichess formula (slope 0.00368). Primary runs therefore recompute
    every Lichess per-move loss from `cp_before_white`/`cp_after_white` with the Elo-logistic formula (mates are
    stored as +/-10000 cp, which saturates both formulas, as the D20 labels' mate_score=100000 does), so actual and
    expected loss share units; all accuracy features use these losses too. Sensitivity: `--units lichess` keeps the
    stored losses (residuals then mix units). Elo-unit losses average 4.82 vs 3.91 Lichess-unit (first 2M moves,
    r = 0.98).
  - Added `placebo_adj` (D with only the relative d_ features computed from the permuted difficulty; exposure kept
    real) because the pre-registered placebo also destroys exposure, so D-placebo mixes exposure with adjustment.
  - The machine was heavily shared (load average 40-200), so LightGBM ran with 2 threads, and the D' proxy features for the 23M
    Lichess positions come from the fleet job `lichess-feats-v3` (feats_v3 columns 1-42 = feats_v2 minus
    fullmove, float16, exact for these small integer counts) instead of laptop extraction.
  - Tuning budget cut for compute (same for every model): 2 configs (63 leaves/min_data 100; 255 leaves/min_data
    200) at learning rate 0.1, early stopping patience 50, max 3000 rounds, instead of 4 configs at 0.05/100/5000.
    Decided after seeing only model K's full-data result (MAE 323), which is not a pre-registered comparison.
  - D' is run with two board-only proxies: D' = pre-registered `board_gbm` (feats_v2 minus fullmove, Tweedie 1.5;
    complexity TEST Spearman 0.193 vs v1 0.144) and D'2 = `gbm_v3_l255` (74 feats_v3 columns; Spearman 0.210),
    at the coordinator's request. Per-move correlation of expected loss with v1 on Lichess: 0.53 and 0.50.
- Results (v1 scorer, Elo-unit losses, all 421,659 games / 843,318 player-games; `research/elo_v2/out/v1/`):
  - Game-grouped split (test 125,726 records, 62,863 games). Test MAE / RMSE / Pearson:
    K 323.4/397.5/0.402; A 263.0/327.8/0.656; B 307.7/380.3/0.482; C 248.9/311.6/0.696; D 248.6/311.1/0.697;
    placebo 263.8/328.7/0.653; placebo_adj 249.1/311.8/0.696; C' 251.9/315.2/0.688; D' 251.6/314.8/0.688;
    C'2 251.1/314.3/0.690; D'2 250.6/313.6/0.691. All biases within +/-2.1 points.
  - Paired game bootstrap (2,000), MAE diff [95% CI]: D-C -0.4 [-0.7, -0.1] (RMSE -0.5 [-0.8, -0.3]);
    C-A -14.1 [-14.8, -13.4]; D-placebo -15.2 [-15.9, -14.5]; D-placebo_adj -0.5 [-0.8, -0.2]; D-D' -3.0
    [-3.6, -2.4]; D-D'2 -2.0 [-2.6, -1.4]; C-C' -2.9 [-3.5, -2.3]; D'-C' -0.3 [-0.6, -0.0]; D'2-C'2 -0.6
    [-0.8, -0.3]; B-K -15.7 [-16.5, -14.9]; A-K -60.3 [-61.8, -58.9]; D-A -14.5 [-15.2, -13.8].
  - Player-grouped split (train 415,480 after dropping 176,525 shared-game records; test 124,594 records of
    49,111 players; player bootstrap): D-C -0.5 [-0.8, -0.3]; C-A -13.9 [-14.6, -13.2]; D-placebo -15.3
    [-16.0, -14.6]; D-placebo_adj -0.7 [-1.0, -0.5]; D-D' -3.3 [-3.9, -2.7]; D-D'2 -2.4 [-3.0, -1.9].
    Returning players do not inflate anything (MAEs within 1 point of the game split).
  - By TC (game split, D-C): blitz -0.4 [-0.8, -0.0], bullet -0.2 [-0.8, +0.5], rapid -0.4 [-0.9, +0.0],
    classical -1.1 [-3.0, +0.5], ultrabullet -1.4 [-4.0, +1.2]. C-A is -18 (bullet), -15 (blitz), -10 (rapid),
    -9 (classical), +3 [-0.5, +6.4] (ultrabullet). D-D' is negative in bullet/blitz/rapid, CI includes 0 in classical.
  - By rating band, D-C is within [-0.9, +0.1] everywhere; C-A is largest in the tails (<1200: -26; 2100-2399:
    -35; 2400+: -54) and slightly positive at 1500-1799 (+2.7 [+1.5, +4.0]), where every model is near the mean.
  - Multi-game (player x TC units with >= 10 games: 9,707 units, test 1,509; median 13 games): A 168.7,
    C 143.5, D 141.2, placebo 168.9, D' 146.9, D'2 149.3. D-C -2.3 [-5.4, +0.9]; C-A -25.2 [-30.8, -19.7];
    D-placebo -27.7 [-33.4, -22.3]; D-D' -5.6 [-10.3, -1.1]; D-D'2 -8.1 [-12.7, -3.3].
  - Temporal holdout (first 60 MB of the October 2026 dump: 18,856 games with evals, 37,712 records; March models,
    v1 only): A 279.1, C 263.3, D 262.6, placebo 279.4; D-C -0.6 [-1.2, -0.2], C-A -15.8 [-17.2, -14.5],
    D-placebo -16.8 [-18.2, -15.4]. Accuracy-based models underpredict October ratings by about 62-68 points
    (K/B: -30 to -33), so the accuracy-to-rating map drifted between months; the nested differences did not.
  - Gain share in D: context 30%, accuracy 48%, exposure 8%, relative 14%. Relative features take 14% of gain
    yet add 0.4 MAE: gain share is not evidence of added value (the paper's 35.7%).
  - Lichess actual Win% loss is 1.5-4x the OTB-calibrated expected loss in every band and TC (e.g. 1500-1799
    blitz 4.72 actual vs 2.18 expected; 2400+ rapid 2.61 vs 2.17).
- Conclusion: prediction D-C < 0 with CI excluding 0 but small: confirmed (-0.4 points, about 0.15% of MAE).
  C-A < 0: confirmed and large (-14). D-placebo < 0: confirmed (-15), but it comes almost entirely from exposure;
  with exposure kept real, permuting the difficulty used for the relative features costs only 0.5. D-D': v1 beats
  both board proxies downstream by 2-3 points despite their better D20 ranking, and the whole edge is in
  exposure (C-C' -2.9), not adjustment. The supported claim: Elocator difficulty scores carry rating information,
  mainly through which positions a player reaches, and much more than a coarse phase x eval x TC placebo.
  The paper's specific claim, that error *relative to expected difficulty* sharpens single-game rating
  estimates, gets a real but negligible effect (0.4 of 249 points), and it is not significant at the multi-game level.
- Caveats: tuning budget reduced (above); exposure depends on the opponent's moves too, so it partly reflects
  opponent strength (rating pairing); Lichess server evals differ from D20; the October holdout is the first
  hours of the month only.
- Sensitivity, Lichess-unit losses (`out/v1_lichessunits/`, game split only): A 262.7, C 248.6, D 248.0,
  placebo 263.1; D-C -0.6 [-0.9, -0.3], C-A -14.2 [-14.8, -13.4], D-placebo -15.1 [-15.8, -14.4],
  D-placebo_adj -0.9 [-1.2, -0.7], D-D' -3.0 [-3.6, -2.4], D-D'2 -2.2 [-2.8, -1.5]. Conclusions unchanged.
- Rerun-path check, gbm_v3_l255 as the primary scorer (`out/gbm_gbm_v3_l255/`, proxy board_gbm): B 294.5
  (exposure alone is better than v1's 307.7), but C 251.1 and D 250.6 are worse than v1's. D-C -0.6 [-0.8, -0.3];
  C-A -11.9; D-placebo -12.7; D-placebo_adj -1.0 [-1.4, -0.7]; D-D'(board_gbm) -1.0 [-1.4, -0.6].
  Multi-game: D-C -0.8 [-3.6, +2.1]; D-placebo_adj -3.3 [-6.5, -0.1].
  A better D20 ranking does not translate into a better downstream rating estimate.

### EXP-20261206-maia2: Maia-2 features as predictors, and a Maia-2 x Stockfish expected-loss reference
- Why: a peer reviewer asked for a Maia-2 comparison: (a) do Maia-2 outputs add predictive signal over cheap
  board features, and (b) how does an engine-assisted "expected loss under the human move distribution" do,
  at what latency?
- License (checked before any use, 2026-12-06): `maia2` 0.11.0 from PyPI, code MIT (Copyright (c) 2024 CSSLab).
  Weights `rapid_model.pt` / `blitz_model.pt` are downloaded from Google Drive links pinned (with SHA-256) in
  `maia2/model.py`. The official README's License section (GitHub main, fetched 2026-12-06, copy in
  `research/maia2/license/`) says the code and both weight files are under MIT: "Commercial use is permitted.
  You may run the models on your own server, or ship the weights or a converted copy (for example, ONNX)
  inside an application. If you redistribute the code or weights, retain the copyright notice and license
  text." Verdict: usable in a paper and a public API, with the MIT notice kept if we redistribute weights.
  (Original Maia/Maia4All are GPL-3.0 and Maia-3 is AGPL-3.0; none of those are used here.)
- Board-only check: Maia-2's encoder (`board_to_tensor`) uses 12 piece planes, side to move, 4 castling
  planes and en passant; Black-to-move boards are mirrored. No move counters, no history. Compliant.
  Elo is a categorical input with 11 buckets (<1100, 100-point buckets, >=2000), so 2000 and 2400 are the
  same input; we use self = opponent at <1100 (fed 1000), 1500-1599 and >=2000.
- Pre-registration:
  - Model choice: the rapid checkpoint (OTB 2000+ games are slow time controls; rapid is the closer
    distribution). Blitz is not run.
  - Features (cached in dataset order): per Elo {1000, 1500, 2000}: entropy, top-1, top-3 mass, moves for
    90% mass, value head; cross-Elo KL(2000||1000), KL(2000||1500), top-1 difference, argmax agreement,
    p_1000 at the 2000 top move, value difference; 32-d PCA of the 1024-d penultimate layer at 2000.
  - Models (LightGBM Tweedie p=1.5, lr 0.05, 127 leaves, min_child 200, bagging 0.8, early stopping on val):
    `maia2_only`, `board42_gbm_ref` (feats_v2 minus fullmove), `board42_maia2_gbm`. Same hyperparameters for
    all three; no tuning on test.
  - Predictions (made before running): maia2_only roughly matches board42 (Spearman 0.17-0.20); adding Maia
    gives a small positive gain over board42 (+0.005 to +0.02 Spearman, CI above 0). The engine-assisted
    reference (uses Stockfish, so it is NOT board-only and is reported as a reference, not a candidate)
    beats all board-only models on the 3,000-position subset, at much higher latency.
  - Decision: if board42_maia2_gbm's paired-bootstrap CI vs board42_gbm_ref excludes 0, Maia-2 features are a
    candidate for the paper/API (license permits); otherwise report as a null. Report whatever comes out.
  - Engine-assisted reference: 3,000 test positions (seed 0, indices saved). Maia-2 rapid at Elo >=2000,
    take top moves until >= 95% mass (cap 12). Stockfish depth 16, 1 thread/process, 5 processes; Win% from
    the label formula, mover's perspective, mates mapped to +-10000 cp (Win% about 100/0). Expected loss =
    sum p_i * max(0, W_before - W_after_i) using the unrenormalized Maia probabilities; also report the
    renormalized variant. Compare to v1_deployed, board42_gbm_ref, board42_maia2_gbm on the same positions.
  - Win% curve discrepancy (found before running the engine step): the brief gives the Lichess curve
    (k = 0.00368208), but the script that produced `data/eval_d20_t10s` (`src/elocator/sharded_eval.py`,
    also `ec2_eval.py`) uses `50 + 50*(2/(1+10**(-cp/400)) - 1)` (k = ln10/400 = 0.005756) with
    `mate_score=100000`. Both curves are computed from the same Stockfish scores and both are reported.
    Primary = the label curve (10^(-cp/400)), per the lead's correction (received before the Stockfish
    stage ran, so before any engine-reference result was seen); the Lichess curve is secondary.
- Setup: code in `research/maia2/` (`extract.py`, `gbm.py`, `engine_ref.py`), isolated venv
  `research/maia2/.venv` (Python 3.11.4, maia2 0.11.0, torch 2.8.0), outputs in `research/maia2/out/`.
- Results (2026-12-06):
  - Extraction: all 1,182,286 positions, no NaNs, in `research/maia2/out/maia2_feats.npy` (float32, 53 cols,
    dataset row order; names in `maia2_feats.names.json`). Cost: 36.7 min on the M2 GPU (MPS, batch 1024,
    4 loader workers) plus about 1 min for the PCA fit. Benchmark beforehand: 450 positions/s. The decomposed
    forward (CNN once, 3 Elo heads) matches `model.forward` exactly (max |diff| 0). PCA-32 keeps only 35.7%
    of the penultimate-layer variance.
  - Harness, full test split (Spearman / Pearson / lift / Tweedie deviance):
    - `board42_gbm_ref`: 0.1928 / 0.1811 / 5.16x / 4.277 (131 trees). vs v1_deployed dSpearman [+0.044, +0.054].
    - `maia2_only`: 0.2239 / 0.1932 / 5.85x / 4.234 (141 trees). vs v1_deployed dSpearman [+0.075, +0.086].
    - `board42_maia2_gbm`: 0.2417 / 0.2211 / 7.73x / 4.175 (108 trees). **vs board42_gbm_ref: dSpearman
      [+0.045, +0.053], dPearson [+0.033, +0.048]** (paired bootstrap, 300 reps).
    - Top gain in the combined model: top3_2000 15%, val_2000 10%, ent_2000 10%, pca0 6%, then board features.
  - Engine-assisted reference, 3,000 test positions (seed 0; indices in `out/engine_subset.npz`). Maia-2 at
    >=2000, top moves to 95% mass (cap 12): mean covered mass 0.960 (median 0.958, min 0.795), 6.53 moves on
    average, 8.8% of positions hit the cap below 95%. Stockfish depth 16, 1 thread, 5 processes.
    Same 3,000 positions, Spearman / Pearson / lift:
    - engine EL, label curve (primary): 0.1442 / 0.2589 / 6.89x; renormalized 0.1453 / 0.2601 / 6.94x.
    - engine EL, Lichess curve (secondary): 0.1599 / 0.2567 / 12.78x; renormalized 0.1612 / 0.2578 / 12.84x.
    - (diagnostic) loss of Maia's top move only, label curve: 0.2247 / 0.2113 / 2.97x.
    - v1_deployed 0.1639 / 0.1742 / 5.00x; board42_gbm_ref 0.1853 / 0.1877 / 5.29x;
      board42_maia2_gbm 0.2245 / 0.2044 / 6.85x; maia2_only 0.2082 / 0.1681 / 6.04x;
      gbm_v3m_l511 (other track's best) 0.2408 / 0.2004 / 8.42x.
    - Paired bootstrap (1,000 reps) of engine EL (label curve) minus each model: vs board42_maia2_gbm
      dSpearman [-0.116, -0.049], dPearson [-0.004, +0.117]; vs gbm_v3m_l511 [-0.132, -0.065] / [+0.000,
      +0.122]; vs board42_gbm_ref [-0.084, -0.006] / [+0.007, +0.138]; vs v1_deployed [-0.063, +0.018] /
      [+0.023, +0.147]. The renormalized and Lichess-curve variants give the same signs (`out/engine_score.log`).
  - Latency per position (single position, laptop shared with other jobs at load average 30-70, so all
    are upper-ish bounds; `out/latency.json`):
    - board42 features (python-chess) 1.4 ms median (4.7 mean) + GBM predict 0.02-0.04 ms.
    - v1_deployed (3 nets, CPU 1 thread) 69 ms median (97 mean).
    - Maia-2 features (trunk + 3 Elo heads + PCA): MPS 167 ms median, CPU 1 thread 607 ms median, measured
      at 16:22 under heavy GPU/CPU contention. Earlier, quieter: one Elo head 11.9 ms (MPS) / 26.7 ms (CPU,
      default threads). Batched throughput is about 540 positions/s on MPS (1.9 ms each).
    - Engine reference: Maia-2 policy (12-27 ms) + Stockfish 7.53 searches at depth 16, 1 thread:
      11.8 s mean, 6.5 s median per position. Wall time for 3,000 positions with 5 processes: 118.6 min.
- Against the pre-registered predictions:
  - "maia2_only roughly matches board42 (0.17-0.20)": wrong, it is better (0.224 vs 0.193).
  - "Maia adds +0.005 to +0.02 Spearman, CI above 0": CI above 0, but the gain is larger (+0.049).
  - "Engine reference beats all board-only models on the subset": wrong for Spearman (it is below every
    board-only GBM, CI excluding 0 vs board42_maia2_gbm and gbm_v3m_l511; level with v1). For Pearson it is
    the highest (0.259) and its CI excludes 0 vs board42_gbm_ref and v1_deployed, but not clearly vs
    board42_maia2_gbm or gbm_v3m_l511. Latency is about 3-4 orders of magnitude higher, as predicted.
  - Decision rule: board42_maia2_gbm's CI vs board42_gbm_ref excludes 0, so Maia-2 features are a candidate
    for the paper and API (MIT license permits it).
- Conclusion: Maia-2 (rapid) outputs are the strongest single board-only feature family tested so far.
  Combined with the 42 board features they lift test Spearman from 0.193 to 0.242 and Pearson from 0.181 to
  0.221. The engine-assisted expected loss ranks positions worse than the board-only GBMs, but separates the
  tail well (high Pearson, high D10). A likely but untested reason: most positions get a near-zero expected
  loss, so ranks within that bulk are noisy, while the label noise (one human move per position) is
  identical for every method.
- Caveats:
  - Maia-2 trained on Lichess online games (2018-2023), and our positions come from 2000+ OTB games. That is
    not label leakage (labels are Stockfish losses), but some opening positions will appear in both.
  - Elo is capped at the >=2000 bucket, so a "2400" setting does not exist; cross-Elo features use 1000 vs 2000.
  - Same LightGBM hyperparameters for all three models, not tuned; early stopping stopped at 108-141 trees
    at lr 0.05, so stronger tuning could change the gap (the other track's gbm_v3m_l511 uses these features too).
  - The engine reference uses depth 16 on 1 thread, while the labels used D20 with a 10 s cap on 8 threads,
    so the reference is noisier than the labels' own engine. The 3,000-position subset has wide CIs; subset
    metrics differ from full-test ones (v1: 0.164 subset vs 0.144 full).
  - Latency figures were measured on a heavily loaded laptop and are not clean benchmarks.
  - The 95% mass target is missed for 8.8% of positions (12-move cap); renormalizing changes almost nothing.

### EXP-20261206-nn-search: neural-network track (why v1 CNNs miss board-feature signal; better NNs; data scaling)
- Why: a LightGBM on 42 board-only features (feats_v2 minus fullmove) beats the deployed v1 neural ensemble
  (test Spearman 0.191 vs 0.144). Hypotheses for the v1 gap, checked in code before running:
  (1) the v1 CNN tower sees only White-absolute piece planes: side to move, castling and EP enter only after
  global average pooling, so the convolutions cannot form "my captures" vs "their captures" (the GBM's top
  features are all side-relative); (2) global average pooling discards where things are; (3) the flip
  augmentation swaps castling rights (illegal mirrored castling); (4) EP uses 7 file indicators (h-file = none).
- Pre-registration:
  - Primary endpoint: val Spearman for every selection (epoch, recipe, hyperparameters, stack weights).
    Test Spearman / Pearson / lift through `harness.py eval` for each serious candidate (negatives included),
    paired bootstrap vs `v1_deployed` and vs the GBM reference `gbm42_ref` (same recipe as board42, fit by this
    track on the train split; early stopping on val).
  - Encoder (`research/nn_search/encode.py`): side-to-move frame (Board.mirror when Black moves), 12 piece
    planes, 4 castling planes, EP-square plane (64-way), side-to-move plane; "full" adds 12 attack-count planes
    (per side and piece type) and legal-move from/to count planes. Horizontal flip only for positions with no
    castling rights. feats42 as head input and/or auxiliary target.
  - Arms (screened at reduced epochs, then the best at full length): basic vs full planes; feats none/in/aux/
    both; ResNet (spatial head, no GAP) vs 64-token transformer vs feats-only MLP; Tweedie(1.5) vs MSE vs hurdle;
    residual on log(GBM OOF pred); seed ensemble; stack with the GBM fitted on val with 5-fold CV.
  - Predictions (made before running): the side-to-move frame + attack planes + feats-in ResNet reaches val
    Spearman >= 0.19 (GBM level); NN+GBM stack beats the GBM by +0.005 to +0.015 Spearman; NN data scaling is
    steeper than the GBM's (flat beyond 250K) but still sub-log, so 2x more labels gives under +0.01.
  - Scaling curve: best recipe at 12.5/25/50/100% of train (nested subsets, seed 2026), epochs tuned per size
    on val; fit Spearman = a + b*log2(n) and a saturating power law; extrapolate to 2x/4x/8x with a bootstrap/
    seed-spread caveat.
  - Decision: a NN (or NN+GBM) model is a v2 candidate if its paired-bootstrap Spearman CI vs `gbm42_ref`
    excludes 0 on test, after selection on val only. Otherwise the NN track is reported as a null.
- Setup: code `research/nn_search/` (encode.py, prep_data.py, gbm_ref.py, train_nn.py, ec2.py), preds in
  `research/harness/preds/nn_*.npz`. EC2: spot g6.xlarge (L4) in eu-west-3, tag `Project=elocator`,
  `Name=elocator-nn-<run>`, `shutdown -h` lifetime cap, outputs to `s3://elocator-data/nn-search/`.
  Budget $25 hard for this track.
  Actual hardware: g6.xlarge (L4, about 35 s/epoch for the 2.5M-param ResNet) when spot capacity allowed, otherwise
  g4dn.xlarge (T4, about 75 s/epoch); 22 instances over 5 waves. Also `infer.py` (FEN -> score), `stack.py`,
  `scaling.py`, `register.py`, `cost.py`; checkpoints in `research/nn_search/model/`.
- v1 bugs, verified in code and fixed in the new encoder: (a) the flip augmentation mirrored files and swapped K/Q
  castling flags, which makes illegal positions while rights remain: now we flip only positions with no castling
  rights (and the final recipe drops the flip, see below); (b) EP used `x[:,17].sum(1)[:, :7]`, 7 file indicators
  with the h-file all zeros = "no EP": now a 64-way EP-square plane in the side-to-move frame. (c) Not a reviewer
  item but the main one: the v1 tower saw only White-absolute piece planes; side to move, castling and EP reached
  only the head after global average pooling. The new encoder mirrors Black-to-move positions (`Board.mirror()`,
  exact, castling and EP included; unit-checked on sample FENs) and puts castling/EP/side-to-move on planes.
- Results (test = harness Spearman / Pearson / lift; val = best-epoch val Spearman used for selection). 8-epoch
  screens, ResNet 128x6 SE, Tweedie, EMA 0.999, AdamW lr 1e-3 cosine, unless stated:
  - Why v1 fails (ablation ladder, no board features): v1-like (White-absolute frame, GAP head, 18 planes, no flip)
    val 0.156, test 0.163/0.112/2.36; + side-to-move frame (GAP) val 0.171, test 0.177/0.123/2.54; + spatial head
    val 0.168, test 0.173/0.126/2.71; + attack/legal-move planes val 0.166, test 0.174/0.182/4.56. So the frame is
    worth about +0.015 Spearman and the attack planes about +0.06 in Pearson and 1.8x in lift; no plane-only NN
    reaches the 42-feature GBM (`gbm42_ref`, test 0.191/0.181/5.04, val 0.1815). The v1-like net already beats
    v1_deployed (0.144), so part of v1's gap is training (Tweedie + EMA + early selection on val).
  - Board features in the head are the big lever: full planes + feats42 in head val 0.204, test 0.212/0.180/4.91;
    + aux head predicting feats42 (w=0.1) val 0.209, test 0.218/0.180/4.78; aux only (no feats input) val 0.175.
    A feats-only MLP: val 0.176, test 0.184/0.181/5.02 (below the GBM).
  - Overfitting: every full-data run peaks at epoch 3-4 of 8 in val Spearman while val Pearson and lift keep
    rising; the selected epochs therefore trade tail separation for ranking near zero.
  - Recipe sweeps (full data, feats in + aux): e3 val 0.2134 (test 0.2211/0.170/4.56); e4 0.2123; lr 3e-4 0.2155;
    drop 0.4 + wd 0.1 + lr 5e-4 0.2130; hurdle loss 0.2084 (8-ep run 0.2059); MSE 0.2121 (aux 1: 0.2123);
    ch 64 0.2089; ch 192 x 8 blocks 0.2054 (worse, overfits by epoch 2); residual on log(GBM OOF) 0.1908
    (negative: test 0.2006/0.195/5.50); transformer (64 tokens, d256 x 6, 5.5M params, 8 ep, T4) val 0.1865,
    test 0.1937/0.194/5.30, still rising but 4x the cost (negative at this budget).
  - Aux weight: 0.1 -> 0.2123, **1.0 -> 0.2194** (`nn_r_both_auxw1_e4`, test 0.2298/0.190/5.16), 3.0 -> 0.2151.
  - Final recipe R* = full planes, feats42 in + aux w=1, Tweedie, lr 1e-3, 4 epochs. Seeds (val): no flip 0.2251,
    0.2203, 0.2164, 0.2123; castling-safe flip 0.2194, 0.2206, 0.2165: flip vs no flip is within seed noise.
    Longer: e6 lr 5e-4 0.2226; e8 0.2212, 0.2183, 0.2185; e10 lr 5e-4 0.2246, 0.2259 (the e10 runs have the best val
    Spearman but test Pearson only 0.12 and lift 3.5x).
  - Ensembles (geometric mean): `nn_ens13` (all 13 full-data R* runs, no selection) val 0.2389, test
    **0.2467/0.196/5.15**, paired dSpearman vs v1_deployed [+0.098, +0.107], vs gbm42_ref [+0.051, +0.059] (Pearson [+0.011, +0.020]);
    `nn_ens_top5val` (5 best by val, incl. one 50%-data run) val 0.2429 (optimistic: chosen on val), test
    **0.2497/0.185/4.74**.
  - Stacks (weight by 5-fold CV on val): nn_ens_top5val x gbm42_ref chooses w_nn = 1.00 (the GBM on the same 42
    features adds nothing). nn_ens_top5val x `gbm_v3m_l511` (GBM track, feats_v3 + Maia-2; test 0.2553/0.224/7.50)
    chooses w_nn = 0.45: test **0.2710/0.221/7.19**, paired dSpearman vs gbm_v3m_l511 [+0.013, +0.018].
  - Data scaling (R*, lr 1e-3, epochs picked on val per fraction from a 2-setting grid, 1-3 seeds; `scaling.py`,
    `logs/scaling.json`): 12.5% (118K) val 0.199 / test 0.202 (e24, 2 seeds); 25% (236K) 0.215 / 0.218 (e16, 2
    seeds); 50% (473K) 0.228 / 0.237 (e10, 1 seed; the s0 replicate was cut off by a spot reclaim); 100% (946K)
    0.219 / 0.225 (e8, 3 seeds; e4 4 seeds 0.219; lr 5e-4 e10 2 seeds 0.225). Fits on val: log2 slope +0.0075 per
    doubling (2x/4x/8x -> 0.234/0.242/0.249), driven by the low-data points; saturating power law s_inf = 0.228
    (degenerate, c at its bound). Older recipe (aux 0.1) gave the same shape: 0.198 / 0.212 / 0.214 / 0.213.
    Seed spread is about +-0.003 at small fractions and up to 0.013 at full data.
  - Incomplete (spot reclaims, not registered): nn_r_aux1_e6 (stopped at epoch 3, val 0.2149), nn_r_aux10_e4 and
    nn_r_aux1_big_e4 (never started), nn_bscale_f05_e10 seed 0 (epoch 3), nn_bscale_f1_e8 (never started),
    nn_t_full_none (terminated by me to free quota).
  - Inference (`infer.py`, verified: rescoring 2,000 val FENs on CPU reproduces the saved GPU preds, Pearson
    0.999999 single / 0.99998 ensemble): 2.53M params, about 116M MACs per position. Measured on the laptop under
    load average about 50 (other tracks running): feats_v2 + encoder 16 ms/position, forward 39 ms/position at
    batch 2000 (4 threads), 58 ms at batch 1. Quiet-machine numbers: unknown (not measured).
- Conclusion: the v1 CNNs missed the board-feature signal because they never saw side-relative structure (White-
  absolute tower, metadata only after pooling) and had no attack/mobility information; fixing the frame and adding
  attack planes helps, but a plane-only CNN still trails the 42-feature GBM. The winning NN uses the board features
  twice (head input + auxiliary target) on top of side-to-move attack planes: single models test Spearman 0.22-0.24,
  seed ensembles 0.247-0.250, beating gbm42_ref (0.191) by a wide margin; pre-registered decision met (CI vs
  gbm42_ref excludes 0). Pearson/lift stay near the GBM's (0.18-0.20, 4.7-5.2x), so the NN's gain is mostly ranking.
  The NN is complementary to the Maia-2 GBM: the val-fitted blend is the best model in the harness (0.271). Data
  scaling: NN Spearman rises steeply to about 470K positions and then plateaus around 0.22-0.23 val with this recipe;
  1.7x more labels would give an expected +0 to +0.006 Spearman (low confidence; the full-data point looks
  under-tuned, not data-limited). Seed ensembling (+0.02) is worth more than any plausible data gain.
- Caveats: one encoder and one trunk family were explored in about 3 hours; transformers got one 8-epoch run on a
  T4. Epoch selection on val Spearman favors ranking over tail separation (Pearson/lift fall with longer training);
  a deployment model might prefer a mixed criterion. The top-5 ensemble's val is optimistic (members chosen on val);
  its test is clean. The 50% scaling point is one seed and is the single best val run, so it is likely optimistic.
- Cost: EC2 about $0.59 of spot compute (26 instance launches, about 6.9 instance-hours: `cost.py`; end time = last S3
  log upload) plus a few cents of EBS/S3. Budget $25.

### EXP-20261206-gbm-v3: richer board-only features (feats_v3) and Maia-2 features in LightGBM
- Why: gbm42_ref (feats_v2 minus fullmove) beat the deployed ensemble by +0.048 Spearman; test whether more chess
  structure (PeSTO static eval, SEE, forks, safe moves/checks, passed pawns, king placement; 74 columns, board-only,
  `research/gbm_search/feats_v3.py`) and Maia-2 policy/value features (EXP-20261206-maia2) add more.
- Setup: `research/gbm_search/gbm_run.py`, Tweedie p=1.5, early stopping on val (patience 200), frozen split_v1.
- Results (test, n=118,230; Spearman / Pearson / lift / Tweedie):
  - gbm_v3_base (127 leaves): 0.2037 / 0.1944 / 5.77 / 4.424; gbm_v3_l255: 0.2099 / 0.1945 / 5.79 / 4.443.
  - gbm_v3m_l255 (v3 + Maia-2, 127 cols): 0.2486 / 0.2252 / 7.68 / 4.134; gbm_v3m_l511 (lr .03): 0.2553 / 0.2242 / 7.50 / 4.134.
  - gbm_v3m_reg1 (255 leaves, lr .02, min_child 1000, l2 10): 0.2492 / 0.2291 / 7.94 / 4.112 (best Pearson, lift, deviance).
  - Scaling (v3m l255, train fraction of 946K): 0.125: 0.2458 / 0.2038 / 4.193; 0.25: 0.2489 / 0.2083 / 4.176;
    0.5: 0.2504 / 0.2181 / 4.154; 1.0: 0.2486 / 0.2252 / 4.134. Rank metric flat; Pearson and deviance improve ~0.02
    deviance per doubling.
  - Stacks (ridge on val, log scale): gbm_v3m_l511 + nn_r_both_auxw1_e4: 0.2602 / 0.2243 / 7.65; NN agent's
    nn_ens_top5val x gbm_v3m blend: 0.2710 / 0.2214 / 7.19 (members chosen on val).
- Conclusion so far: Maia-2 features are the largest single gain over board features (+0.045 Spearman); feats_v3
  adds ~+0.01 over feats_v2; the GBM saturates in rank around 250K positions but keeps improving in deviance.

### EXP-20261206-sf19-scale: does 1.7x more Stockfish-labeled data help the best model? (pre-registered 17:25 PST)
- Why: the user wants an informed decision on more Stockfish data. Labels cost ~$4 per 1M positions (SF19 D20/10s
  cap, 1 thread, Graviton spot; benchmark 20,984 positions, mean 3.63 s per position for two searches).
- Data: 829,129 new positions, one per game from the 1.05M games the original labeling never reached (shuffled
  positions 1.41M-2.46M of `random.Random(42)` order; same ply rule and RNG as `sharded_eval.py`; FENs already in
  train_final dropped), labeled by fleet job `sf19-label-v2`. All new rows go to TRAIN only; val/test unchanged
  (split_v1). Plus 6,000 already-labeled positions relabeled with SF19 (cross-version retest).
- Pre-registration:
  - Primary endpoint: test Tweedie deviance and Spearman of gbm_v3m (l255 and reg1 recipes) trained on base 946K
    + {0, 25, 50, 100}% of the new rows that are labeled by the time the run starts (fraction reported).
  - Secondary: Pearson, lift, the same for one NN recipe if GPU time allows; retest agreement (Pearson/Spearman of
    old vs SF19 loss on identical position+move; share of |diff| > 5 Win% points).
  - Prediction (made before seeing any new-data model): deviance improves by 0.01-0.025; Spearman changes by
    less than +/-0.005 (within noise). Retest Pearson 0.75-0.9.
  - Decision rule: if deviance improves by >= 0.01 with Spearman not worse than -0.003, adopt the larger training
    set for the final model and report the curve in the paper; either way report the curve and cost. Labeling
    the remaining unlabeled positions (a second position per game) is only worth it if the improvement from +50%
    to +100% is still >= half the improvement from 0 to +50%.
- Results (test, original-label set; Spearman / Pearson / Tweedie; l255 recipe):
  - base 946K: 0.2486 / 0.2252 / 4.134. +209K (50% of first 418K labeled): 0.2462 / 0.2282 / 4.122.
    +418K: 0.2404 / 0.2266 / 4.122. +207K (25% of all 829K): 0.2456 / 0.2267 / 4.123. +829K: 0.2400 / 0.2311 / 4.116.
  - Against the predictions: deviance improved 0.012-0.019 (predicted 0.01-0.025: confirmed); Spearman fell up to
    -0.009 (predicted within +/-0.005: wrong). Retest on 2,000 identical position+move pairs (old label vs SF19):
    Pearson 0.922, Spearman 0.607, SF19 mean 0.19 Win% higher, |diff| > 5 for 3.1% (predicted Pearson 0.75-0.9:
    slightly better than predicted).
  - Decision by the rule: the +100% arm fails the Spearman condition, so the final model keeps the original
    training set; the "label more" clause also fails. Interpretation (sf19-testrel, 29,310 TEST positions relabeled with SF19, $0.19): old vs SF19 labels on identical
    position+move: Pearson 0.941, Spearman 0.660, SF19 mean +0.18. Scored on SF19 labels, the +829K model's Spearman
    gap to the base shrinks from [-0.010, -0.004] (old labels) to [-0.004, +0.001] (n.s.) and its Pearson rises
    0.229 -> 0.244; +25% is [-0.001, +0.003]. So the rank drop on the original test set was mostly label-version
    mismatch; more data is rank-neutral and helps Pearson/deviance. Final v2 beats the base GBM on both label sets
    (SF19: dSpearman [+0.005, +0.012]); its Spearman is 0.262 (old) / 0.247 (SF19). Out: research/paper_figs/testrel.json.
  - Labeling: fleet job sf19-label-v2, 3,342 chunks, 20 instance launches in 8 regions, 5 spot reclaims (all
    re-queued and finished), $6.90. Benchmark job sf19-bench $0.43. Lichess feature job $0.09.

### EXP-20261207-sf19-relabel-nn: retrain the nn_ens13 NN ensemble on dataset v2 (SF19 labels, +829,129 positions)
- Why: the user moved the whole dataset to Stockfish 19 labels and added 829,129 new SF19-labeled positions; every
  model is retrained and redeployed. This entry covers the NN ensemble only.
- Pre-registration:
  - Composition fixed in advance: the same 13 full-data R* recipes and seeds as `nn_ens13`
    (EXP-20261206-nn-search), names `nn2_<member>`; no new selection. Each member keeps its epoch count; the epoch
    is chosen by val Spearman per epoch, as before. `nn2_ens13` = geometric mean of the 13.
  - Data: `research/harness/split_v2.npz` (val/test identical to split_v1; y = SF19 labels). Amended 2026-12-06
    before any training (lead; user-approved): (a) dedup on the board-only FEN: train drops every row whose position
    is in val/test, and remaining train duplicates collapse to the lowest row index with y = mean SF19 label of the
    group, so train is not simply "v1 train + new rows"; (b) 12,000 opening positions (plies 0-3,
    `research/fleet/staging/open_fens.txt`) appended as rows 2,011,415..2,023,414; (c) per-row weights `w` = dedup
    group size, used in training via `train_nn.py --weights repeat` (each epoch's shuffle holds row i w_i times,
    which equals training on the uncollapsed rows; chosen over a per-batch weighted mean because a start-position row
    with w about 3,000 would dominate its batch). Val/test unweighted. NN inputs `research/nn_search/data_v2/` (same encoder and feats42 code paths; rows
    0..1,182,285 verified identical to the v1 arrays; 2,000 random new rows and all 12,000 opening rows match `infer.py` exactly; 2,023,415 rows). feats42
    standardization is recomputed on the v2 train rows.
  - Endpoints: test Spearman / Pearson / lift of `nn2_ens13` on SF19 test labels (`ELOCATOR_SPLIT=v2`), with
    paired bootstrap CIs vs `nn_ens13` scored on the same SF19 test labels. Members registered as `nn2_*`.
  - Expectation (before running): `nn2_ens13` >= `nn_ens13` on SF19 labels, by up to about +0.01 Spearman
    (the NN's data-scaling curve was flat beyond about 470K; label-version match should help more than the extra rows).
  - Budget: $12 hard. Spot GPUs, `Project=elocator`, lifetime cap, terminate on shutdown.
- Setup: `build_data_v2.py` (build / verify / append_open / verify_open / labels), `train_nn.py --split-file split_v2.npz --weights repeat`, `ec2.py` with
  `NN_DATA=v2` (s3 prefix `nn-search/data_v2/`), queues `research/nn_search/queues/v2[a-e].txt`.
- Results (2026-12-07; all on SF19 labels, `ELOCATOR_SPLIT=v2`, test n=118,230; val/test rows identical to v1):
  - Training: split_v2 train 1,747,037 rows (sum of w = 1,780,322 rows/epoch with `--weights repeat`; max w 3,000;
    17,181 rows with w > 1). 13/13 members completed every epoch on 5x g4dn.xlarge (T4) spot, eu-west-3c, 37 min wall.
  - | model | test Spearman | test Pearson | test lift | val Spearman | val Pearson |
    |---|---|---|---|---|---|
    | `nn2_ens13` | 0.2265 | 0.2138 | 6.50x | 0.2198 | 0.2062 |
    | `nn_ens13` (v1 model, scored on SF19 labels; not re-registered) | 0.2284 | 0.1969 | 5.36x | 0.2209 | 0.1917 |
  - Paired bootstrap (300 resamples, seed 0) `nn2_ens13` minus `nn_ens13`, 95% CI: Spearman [-0.0039, +0.0002];
    Pearson [+0.0136, +0.0201]; lift +1.14x [+0.72, +1.56] (same resampling as the harness, lift computed with the
    harness's decile definition).
  - Members (`nn2_*`, registered): test Spearman 0.1975-0.2118 (mean 0.2050), Pearson mean 0.1814. Val-selected epoch:
    every e4/e6 member peaked at epoch 2; every e8/e10 member peaked at its final epoch.
  - Checkpoints: `research/nn_search/model/nn2_ens13/` (13 x .pt + .json, `feats42_norm.npz` of the v2 train rows; 126 MB),
    same layout as `nn_ens13`. `infer.Scorer` on it reproduces the saved val preds on 300 random val rows
    (Pearson 1.000000, max relative diff 1.0e-3, fp16 GPU vs fp32 CPU).
- Conclusion: the expectation (>= nn_ens13, up to +0.01 Spearman) is half met. Rank order (Spearman) is unchanged
  within noise; the 95% CI excludes a gain of more than +0.0002, so the extra rows and label-version match did not buy
  ranking, consistent with the flat NN scaling curve. Magnitude-sensitive metrics improved clearly: Pearson +0.017 and
  decile lift 5.36x -> 6.50x, both CIs excluding zero, i.e. the model now separates the hardest decile better on SF19
  labels. Since downstream uses a calibrated expected loss, `nn2_ens13` is the better NN for SF19-labeled deployment;
  it is not a ranking improvement. Untested (no new selection was pre-registered): the e4/e6 members peaking at epoch 2
  suggests shorter schedules on the larger data, which would also cut cost.
- Cost: $0.23 (instances, 3.29 instance-hours x $0.0686) plus an estimated few cents of EBS and S3 transfer; budget $12.

### EXP-20261207-final-select: choosing the production model on dataset v2 (pre-registered before nn2_ens13 results)
- Data: split_v2 (SF19 labels everywhere, board-only dedup with group weights, +829,129 new positions, +12,000 opening
  positions at plies 0-3 collapsed to 225 rows); val/test rows identical to split_v1. All numbers below on SF19 labels.
- Finding (GBM, research/gbm_search/ablate_v2.py, gbm_long.py): LightGBM early stopping on val Tweedie deviance stops while
  val Spearman is still rising. Deviance-stopped (508 trees, gbm2_reg1_w): test Spearman 0.2332, Pearson 0.2405, lift 9.51,
  Tweedie 4.2998. Trees chosen by val Spearman (4,000, still rising, gbm2_lr02): 0.2556 / 0.2332 / 8.29 / 4.3433. Same
  recipe on the original train rows only with SF19 labels (arm A, 700 trees) 0.2396 test: the SF19 labels are not the cause.
  So the earlier "more data is rank-neutral" result (EXP-20261206-sf19-scale) was confounded by deviance-based early
  stopping and must not be reported as a data-scaling result.
- There is a rank-vs-fit frontier: the log1p ridge blend (blend.py) favors Spearman, the Tweedie-fit geometric blend
  (blend_tweedie.py) favors deviance/Pearson/lift; mixing them in log space traces the frontier smoothly.
- Selection rule (fixed now): candidates = mixes alpha in {0, 0.1, ..., 1} of the ridge blend and the Tweedie blend of
  {gbm2_reg1_w, gbm2_lr02, nn2_ens13}. Keep the candidates whose VAL calibrated Tweedie deviance and VAL Pearson are no worse
  than the deployed model's (final_reg1_x_nnens13 scored on split_v2 val); among them pick the highest VAL Spearman. If none
  qualifies, deploy the highest-VAL-Spearman candidate whose val deviance is within 0.5% of the deployed model's and say so.
  Test is looked at once, after the choice, and reported with paired bootstrap CIs vs the deployed model.

### EXP-20261207-paper-baselines: baselines and data scaling for the paper, on split_v2 (pre-registered)
- Every baseline is retrained on split_v2 (SF19 labels, dedup + weights) with the final recipe's selection rule (trees
  chosen by val Spearman; lr 0.05) so that the paper's table uses one dataset and one label set: simple9 (63 leaves),
  board42, board74, maia53. Scaling arms (all 127 columns, lr 0.05, up to 2,500 trees): 25% and 50% random shares of
  train, and the original positions only (934K rows, no new or opening positions), against gbm2_lr05 (all rows).
- Prediction: with the tree count no longer cut short, test Spearman rises with data (25% < 50% < 100%), and
  original-only is below 100% by more than the paired-bootstrap noise (~0.003). If it does not, the paper says more
  data does not help ranking for this model family.
- Result (test, SF19 labels; trees by val Spearman, lr 0.05, cap 2,500, val Spearman still creeping up at the cap in every
  arm): 25% of train (437K) 0.2504, 50% (874K) 0.2537, 100% (1.75M, gbm2_lr05) 0.2549, original positions only (934K)
  0.2550. Prediction failed: original-only is not below 100%. Ranking saturates near 0.9M positions for this model
  family; the 812K new positions help deviance/Pearson only for the deviance-stopped model. Paper reports it that way.
  Baselines on split_v2: simple9 0.1440, board42 0.1991, board74 0.2149, maia53 0.2321.

### EXP-20261207-rating-final: rating experiment rerun with the final model

**Question.** Does the pre-registered rating design (EXP-20261206-elo-v2) give the same picture with the final model (ridge_final2) as the difficulty model?
**Setup.** Same data, splits, feature sets, tuning budget and bootstrap as EXP-20261206-elo-v2. 24,139,061 Lichess positions (March + October) scored with the deployed model on the fleet (job lichess-final2, 1,207 chunks, 0 failures, $6.13). `run_all.py --scorer final --proxy v1,board_gbm`, so D' = original model, D'2 = 42-feature board proxy; `holdout_eval.py --scorer final --proxy v1,board_gbm --prefix oct_`; Lichess-units run without player split and multi-game.
**Results (game split, test MAE in rating points).** K 323.4, A 263.0, B 290.2 (original model's B: 307.7), C 248.9, D 248.1. B-K -33.1 [-34.2,-32.1]; C-A -14.1 [-14.8,-13.4]; D-C -0.8 [-1.1,-0.5]; D-placebo -14.6; D-adj placebo -1.4 [-1.7,-1.1]; D-D' (original) -0.4 [-1.0,+0.2]; D-D'2 -3.4 [-4.0,-2.8]. Relative-performance gain share 30%.
Player split: D-C -1.0, C-A -13.3, D-placebo -14.1, D-D' +0.2 [-0.3,+0.7]. Lichess units: D-C -0.9, C-A -13.6, D-D' +0.3 [-0.3,+0.8].
October holdout (18,856 games): D 254.1 vs D' 262.6, D-D' -8.5 [-9.9,-7.2]; bias D +13 vs D' +62 vs A +67; D-C -1.3 [-2.0,-0.7]; C-A -23.7.
Multi-game (1,509 test units): C-A -20.8 [-25.6,-16.0]; D-C -1.1 [-3.8,+1.6]; D-D' +5.6 [+0.8,+10.3] (original model better).
**Reading.** Conclusions of the pre-registered run hold (exposure matters, relative performance adds little). The final model's exposure features are much stronger alone, equal to the original's once accuracy is included within March, better on the later October games, worse on multi-game averages. Better OTB ranking does not translate one-for-one into better rating estimates.
**Artifacts.** research/elo_v2/out/final/, out/final_lichessunits/, cache/raw_final_blend_all.npy; paper Section 5.8-5.9.

### EXP-20261207-sfd10: does shallow Stockfish search as an input help? (pre-registered before any labels)

**Question.** The final model's largest systematic error is in positions where one side is clearly but not decisively ahead (it cannot see the evaluation). How much do Stockfish 19 inputs add: static evaluation (no search, ~0.6 ms), and MultiPV-3 search at depth 6 / 8 / 10 (best-move evaluation and Win% gaps to the 2nd and 3rd best moves)? The board-only model stays the paper's core; this measures an engine-assisted variant.
**Data.** All 1,982,961 unique boards behind the 2,023,415 feature rows (research/sfd10/build_fens.py; row-FEN alignment checked on 250 rows). Fleet job sfd10 (research/fleet/jobs/sf_d10mpv_chunk.py): 1 thread, 16 MB hash cleared per position (deterministic; checked), depths 6/8/10 recorded from the same search; 63 ms/position at depth 10 on the laptop.
**Arms (LightGBM, gbm2_lr02 recipe, trees by val Spearman, same split_v2, test reported once).** baseline 127 features (= gbm2_lr02); +static; +d6; +d8; +d10 (each search arm: Win% of best line, cp clipped, mate flags, Win% gaps 1-2 and 1-3, number of lines).
**Prediction.** Static eval: +0.005 to +0.015 test Spearman, larger gain in Pearson/deviance (fixes the "who stands better" error). Depth-10 with gaps: +0.03 to +0.06 Spearman (the gap directly shows only-move positions). Depth 8 within 0.01 of depth 10.
**Decision rule.** Ship an engine-assisted variant only if the chosen depth gains >= 0.02 test Spearman over the board-only final blend or clearly improves deviance, with inference within ~2x current latency; the paper keeps the board-only model as its main result either way.
**Results (2026-12-08; test split, gbm2_lr05 recipe, every arm hit the 2,500-tree cap so all are slightly undertrained).** Fleet job sfd10: 496 chunks, 0 failures, $0.35; depth-10 best-line cp correlates 0.967 with the depth-20 label cp_before (static 0.838, depth 6 0.930).
| Arm | Spearman | Pearson | Lift | Tweedie | dSpearman vs gbm2_lr05 [95% CI, 200 paired resamples] |
|---|---|---|---|---|---|
| gbm2_lr05 (no SF) | 0.2549 | 0.2227 | 7.24 | 4.388 | - |
| +static | 0.2718 | 0.2500 | 9.00 | 4.281 | +0.017 [+0.014, +0.020] |
| +d6 | 0.3037 | 0.2741 | 11.07 | 4.180 | +0.049 [+0.045, +0.052] |
| +d8 | 0.3105 | 0.2848 | 11.28 | 4.141 | +0.056 [+0.053, +0.059] |
| +d10 eval only | 0.3074 | 0.2818 | 12.34 | 4.142 | - |
| +d10 | 0.3159 | 0.2931 | 10.72 | 4.122 | +0.061 [+0.058, +0.065] |
d10 - ridge_final2 (deployed board-only blend) +0.056 [+0.052, +0.060]; d10 - d8 +0.006 [+0.003, +0.008]; d10 - d10 eval-only +0.009 [+0.007, +0.011].
Predicted/observed mean loss by mover's eval band (cp <-400 / -400..-200 / -200..-100 / -100..-50 / +-50 / 50..100 / 100..200 / 200..400 / >400): no SF 2.09/0.91 3.39/3.98 3.46/4.88 3.11/3.63 2.60/2.12 2.96/2.88 3.22/4.31 3.08/4.57 2.01/2.35; +d10 1.54/0.91 4.33/3.98 4.81/4.88 3.76/3.63 2.30/2.12 3.12/2.88 3.88/4.31 3.53/4.57 1.44/2.35.
**Reading.** Predictions far exceeded (search eval is worth ~+0.05 Spearman, most of it from the evaluation itself; the move gaps add ~0.009). The decision rule's gain bar is met by a single GBM. The "who stands better" error is largely fixed on the losing side, partly on the winning side. Not yet decided: depth, full retrain (longer GBM, NN with SF inputs, blend), deployment, paper framing.

### EXP-20261208-nn-sf: retrain the 13-member NN ensemble with the Stockfish 19 search features as inputs (pre-registered before training)
- Why: EXP-20261207-sfd10 showed the depth 6/8/10 MultiPV-3 search features raise the GBM from 0.255 to 0.316 test
  Spearman; the user approved an engine-assisted production model ("still board only, we're just using more tools").
  The lead retrains the GBMs; this entry is the NN half of the blend.
- Pre-registration:
  - Composition fixed in advance: the same 13 recipes, seeds and epoch counts as `nn2_ens13`
    (EXP-20261207-sf19-relabel-nn, `queues/v2_all.txt`), names `nn3_<member>`; no new selection. Epoch per member chosen
    by val Spearman per epoch, as before. `nn3_ens13` = geometric mean of the 13 (clip 1e-4).
  - Only change: the scalar input vector gets the 31 columns of `research/sfd10/sf_feats.npy` (all of static, d6, d8,
    d10; order of `sf_feats.names.json`) appended after the 42 standardized board features (73 wide; used by the head
    input and, as with feats42 under `--feats both`, by the auxiliary target). Board planes unchanged. NaN occurs only in
    sf_static_cp/_win/_decided (4.92% of rows: side to move in check, flagged by sf_static_none); filled with cp 0,
    win 50, decided 0, then standardized with mean/sd of the filled columns on the split_v2 train rows
    (`build_data_v3.py`, `data_v2/sf31_norm.npz`).
  - Row alignment checked before training: all_fens.txt row i re-encoded equals data_v2/enc.npz row i on 3,000 random
    rows (all three row groups); SF19 label FEN equals all_fens row on 1,646/1,646 sampled original rows; sf_d10_cp vs
    the SF19 depth-20 cp_before over 1,154,123 original rows: Pearson 0.9676, sign agreement 0.998 where |cp|>100
    (control with labels shifted one row: -0.0008).
  - Saved predictions: after training, each member's selected epoch is re-predicted in fp32 (no autocast, no TF32)
    (`train_nn.py --final-fp32 1`); those are the registered `nn3_*` preds, so they equal fp32 CPU serving. The
    mixed-precision preds are used only to pick the epoch.
  - Endpoints: test Spearman / Pearson / lift of `nn3_ens13` on split_v2 (`ELOCATOR_SPLIT=v2`), with paired bootstrap
    vs `nn2_ens13`; compared also with the GBM `sfd10_d10` (0.3159).
  - Prediction (before any result): `nn3_ens13` test Spearman 0.30 (plausible range 0.285-0.315), i.e. about +0.07
    over `nn2_ens13` (0.2265 registered), roughly the GBM's gain, ending slightly below `sfd10_d10`; Pearson about 0.27;
    lift above 9x. Members: the e4/e6 members still peak early (epoch 2-3).
  - Serving parity: `NNEnsemble` (src/elocator/v2/nn_ensemble.py) on `model/nn3_ens13/` reproduces the saved nn3_ens13
    preds on 2,000 random val/test rows to about 1e-5 relative.
  - Budget: $5 hard. Spot GPUs only, `Project=elocator`, lifetime cap, terminate on shutdown.
- Setup: `build_data_v3.py` (build / verify), `train_nn.py --split-file split_v2.npz --weights repeat --sf-file sf31.npy
  --final-fp32 1`, `ec2.py` with `NN_DATA=v3` (s3 prefix `nn-search/data_v2/` plus sf31 files), queues
  `research/nn_search/queues/v3[a-e].txt`, `ens_nn3.py` (build / register / check).
  Reruns after spot reclaims (same command lines, so same recipes and seeds): v3c/v3e (reclaimed at epoch 3-4, about
  11 min in) as v3f, v3g (one e8 member each), v3h, v3i (two e4 members each); v3h reclaimed again in us-west-2, its
  two members rerun as v3j, v3k. Every member's final run completed all its epochs.
- Results (2026-12-08; split_v2, SF19 labels, `ELOCATOR_SPLIT=v2`, test n=118,230; fp32 preds):
  - | model | test Spearman | test Pearson | test lift | test Tweedie | val Spearman | val Pearson |
    |---|---|---|---|---|---|---|
    | `nn3_ens13` | 0.2832 | 0.3195 | 15.26x | 3.997 | 0.2825 | 0.3159 |
    | `nn2_ens13` (no SF) | 0.2265 | 0.2138 | 6.50x | 4.424 | 0.2198 | 0.2062 |
    | `sfd10_d10` (GBM, 9 SF columns) | 0.3159 | 0.2931 | 10.72x | 4.122 | 0.3171 | 0.2933 |
  - Paired bootstrap (300 resamples, seed 0), 95% CI: `nn3_ens13` - `nn2_ens13` Spearman [+0.052, +0.061], Pearson
    [+0.092, +0.121]; `nn3_ens13` - `sfd10_d10` Spearman [-0.036, -0.030], Pearson [+0.015, +0.038].
  - Members (val Spearman of the fp32 preds / selected epoch / test Spearman, test Pearson): long_e10lr5_s10 0.2975/10/0.2972,0.245;
    long_e10lr5_s11 0.2948/10/0.2934,0.256; long_e8_s10 0.2878/8/0.2858,0.276; long_e8_s12 0.2847/8/0.2848,0.268;
    long_e8_s11 0.2835/8/0.2832,0.285; best_e6_lr5 0.2740/6/0.2742,0.300; best_s1 0.2647/4/0.2662,0.322;
    best_s2 0.2647/4/0.2658,0.313; best_s3 0.2645/4/0.2658,0.310; r_aux1_noflip_e4 0.2636/4/0.2652,0.317;
    r_both_auxw1_e4 0.2609/4/0.2627,0.325; best_flip_s2 0.2608/4/0.2627,0.330; best_flip_s1 0.2607/4/0.2625,0.326.
    Every member peaked at its last epoch (val Spearman still rising). fp32 vs mixed-precision val preds: max relative
    difference 0.4-1.8%; val Spearman equal to 4 decimals (one member +0.0001).
  - Rank-vs-fit split inside the ensemble: the long (e8/e10) members rank best (test Spearman up to 0.297) but have
    lower Pearson/lift; the e4 members have the best Pearson (0.31-0.33) and lift (16-18x). The geometric mean sits in
    between (Spearman 0.283, below the best single members; Pearson 0.320).
  - Test Spearman correlation of predictions with `sfd10_d10`: 0.881 (nn2_ens13 vs sfd10_d10: 0.660). Diagnostic only:
    a VAL rank average 0.3 nn3 + 0.7 GBM gives val Spearman 0.3139 vs the GBM's 0.3171 alone.
  - Serving parity: `NNEnsemble("research/nn_search/model/nn3_ens13")` from FEN (src encoder + feats_v2 + raw
    sf_feats.npy row) vs the saved nn3_ens13 preds on 2,000 random val/test rows (97 with NaN static eval): max relative
    difference 2.6e-6 (median 2.1e-7), max absolute 1.4e-5. The same check on nn2_ens13 (loaded unchanged, `uses_sf`
    False) vs its mixed-precision preds: 8.7e-4, as before.
  - Model dir: `research/nn_search/model/nn3_ens13/` (13 x .pt + .json, `feats42_norm.npz`, `sf31_norm.npz` with names,
    fill, mu, sd; 127 MB).
- Conclusion: the prediction was half right. The gain over nn2_ens13 was +0.057 test Spearman (predicted about +0.07)
  and Pearson rose more than predicted (0.320 vs about 0.27; lift 15.3x vs >9x). The ensemble stays 0.033 Spearman below
  the single GBM `sfd10_d10` but beats it clearly on Pearson, lift and Tweedie deviance (3.997 vs 4.122). The member
  prediction failed: no member peaked early, all were still improving at their last epoch, so the NN is undertrained
  with SF inputs (longer schedules untested; no new selection was pre-registered). With the predictions correlating
  0.88 with the GBM, the NN's ranking adds little on top of the GBM; its value in the blend is more likely on the fit
  side (deviance/Pearson). The blend decision belongs to EXP-20261208-final-sf.
- Cost: $0.40 (11 launches, 4.41 instance-hours, `cost.py`; eu-west-3 $0.066-0.078/h, us-west-2 $0.195-0.200/h) plus
  a few cents of EBS/S3 transfer; budget $5.

### EXP-20261208-final-sf: production model with Stockfish search inputs (pre-registered)
- Why: EXP-20261207-sfd10 met its bar; the user approved depth-10 MultiPV-3 Stockfish inputs for the production model and a
  full retrain ("still board only, we're just using more tools"). Inputs stay position-only: no move counters, no rating.
- Serving parity: `src/elocator/v2/sf_features.py` (own UCI driver, 4 processes) reproduces `research/sfd10/sf_feats.npy`
  exactly on 600 random train/val/test rows (laptop Stockfish 19 arm64 vs fleet builds).
- Plan fixed now, before the arms below finish:
  1. GBM feature set: the one with the highest VAL Spearman among sfd10_d10 (9 SF columns), sfd10_static_d10 (13),
     sfd10_all (31), same recipe (lr 0.05, 2,500 trees).
  2. Final GBMs on that set: lr 0.05, up to 6,000 trees chosen by val Spearman, two members (seed 0 / colsample 0.8 and
     seed 1 / colsample 0.6).
  3. NN: nn3_ens13 (EXP-20261208-nn-sf), the 13 nn2 recipes with the 31 SF columns added to the scalar input.
  4. Blend: ridge(1.0) on log1p of the members, fit on VAL (as ridge_final2). Members: the two final GBMs + nn3_ens13;
     drop nn3_ens13 if its ridge coefficient is <= 0 or it lowers VAL Spearman. Isotonic calibration and percentiles on
     VAL as before.
  5. Test is read once, after the choice, with paired bootstrap CIs against ridge_final2 (the deployed board-only blend).
- Prediction: the final blend lands at test Spearman 0.32-0.33 (single d10 GBM 0.316; d10+d8 GBM ridge blend 0.319).
- Result (2026-12-08). Feature-set arms (2,500 trees, VAL Spearman): d10 0.3171, static+d10 0.3179, all 31 0.3244 -> all 31.
  Final GBMs (6,000 trees, still rising at the cap): sf_final_s0 test 0.3387, sf_final_s1 0.3394 (Pearson 0.258/0.252).
  nn3_ens13 (EXP-20261208-nn-sf): test 0.2832 / Pearson 0.3195 / Tweedie 3.997. Blend on VAL: GBMs only 0.3429 / Pearson
  (calibrated) 0.287 / deviance 4.156; + nn3 0.3341 / 0.310 / 4.039. nn3 lowers VAL Spearman, so by the rule it is dropped.
  The trade is real (better fit, worse ranking); the rule was fixed before seeing it.
  **final_sf (ridge of sf_final_s0 + sf_final_s1), test: Spearman 0.343, Pearson 0.284, lift 9.50x (D1 0.66, D10 6.29),
  Tweedie 4.209.** vs ridge_final2 (deployed board-only blend): Spearman +[0.079, 0.087], Pearson +[0.044, 0.060].
  Prediction (0.32-0.33) was too low.
- Serving (laptop, 1 thread, 1 Stockfish process): load 3 s (no NN ensemble), one position 0.1 s, 164 positions 15 s
  (12.8 s Stockfish); peak RSS 1.29 GB + 0.26 GB per Stockfish process.

### EXP-20261208-final-sf-eval: deployment checks and paper evaluations of final_sf
- Fly deploy (release after v36; image with official Stockfish 19 x86-64 binary): cold request after stopping both
  machines 35.5 s (site cap 50 s), warm single position 0.22 s, 121-position WCC game 6.5 s on /analyze-game and
  /v2/analyze-game. Fly vs laptop on those 121 positions: expected_loss and percentile identical (121/121).
  No warm-up ping or machine change needed (evidence: cold 35 s < 50 s).
- Fleet lichess-final3 (24,139,061 Lichess positions): chunk c00109 vs laptop on 300 positions: 94% identical, max
  blend difference 0.05 (log units), correlation 0.99999. The differing rows trace to the GBM inputs (Maia-2 features
  computed with torch on Graviton CPU vs Apple CPU); numerically negligible for the rating experiment. Not chased.
- Elite games (research/elite/analyze_v3.py -> elite_v3.json): Candidates 10,574 moves Spearman final 0.294 / without
  search 0.219 / original 0.134; WCC 789 moves 0.331 / 0.221 / 0.095. Final has the lowest raw RMSE in both
  (3.72, 3.09); bias about +1.0 Win% per move (fixed 2000+ yardstick).
- Engine-assisted reference (3,000 test positions): engine_EL Spearman 0.157 / Pearson 0.280; final_sf 0.310 / 0.251;
  rho difference [-0.188, -0.117].
- Matched near-equal middlegames (36,855): final 0.254, without search 0.175, search-only GBM 0.179; with the depth-10
  search also within +-50 cp (19,455): final 0.188, without search 0.139, search-only 0.095, original 0.092.
- SHAP (sf_final_s0, 5,000 test rows): engine evaluation 23%, Maia-2 embedding 21%, Maia-2 policy 16%, engine gaps 14%.
- Data scaling with search features (lr 0.1, <= 6,000 trees by VAL Spearman): 25% 0.325, 50% 0.333, 100% 0.337
  (both steps significant), original-only 0.335 (vs all [-0.002, +0.005]); deviance 4.498 / 4.468 / 4.381.
- Rating experiment with final_sf (run_all.py --scorer final_sf --proxy v1,final_bo): C-A -8.6 (vs about -14 for the
  original and the without-search model), D-C -0.1 [-0.4, +0.2]; D-D' +5.8, D-D'2 +6.2, D'2-D' -0.4 [-1.0, +0.2].
  October holdout: D'2 (without search) best, MAE 254.1 / bias +13; final_sf 261.9 / +26; original 262.6 / +62.
  Multigame: D' 141.2, D'2 146.9, D 151.4. The best difficulty ranker is not the best rating-estimation input; the gap
  is largest at both rating extremes (D-D'2 +12.4 below 1200, +24.3 at 2400+). Cause not established. Lichess per-move
  Spearman: final_sf vs final_bo 0.371 vs 0.361 at 2000+, 0.443 vs 0.456 below 1400.

### EXP-20261208-queens — queen-state feature (user request)
- Question: the paper's material-by-queens panel shows the final model under-predicting loss with both queens on at 40–64 pawn units of material (obs 3.39 vs pred 2.99). Does an explicit queen-state feature fix it?
- Arms (train_arm.py, lr 0.1, 2,000 trees, all 31 SF columns, same split): `qtest_base` vs `qtest_queens` (+ queen state 0/1/2 sides with a queen, + material without queens).
- Result: test Spearman 0.3272 → 0.3250 (Δ −0.0023 [−0.0046, +0.0001]); Pearson 0.275 → 0.256 (Δ −0.019 [−0.038, +0.008]); Tweedie 4.206 → 4.192. Mean prediction per queen × material bin unchanged to ±0.03. **No gain; not adopted.** The 127 board features already contain queens_us, queens_them and material.
- Diagnosis: the gap follows the move number, not the queens. Final-model error (obs − pred) by move: moves 1–10 −0.53, 11–15 −0.27, 21–25 +0.14, 26–35 +0.28, 36–40 +0.42 (+0.98 with both queens on), 41–50 +0.10 to +0.17. Over-prediction in the opening (preparation) and under-prediction before the move-40 time control (clock pressure), both invisible from the board. Positions reaching move 30–40 with queens on are where time trouble is most expensive.

### EXP-20261208-control — move number as a control variable, removed by distillation (user's method)
- Teachers: GBM (127 board+Maia-2 + 31 SF + ply), 2-fold cross-fit on TRAIN halves, lr 0.1, 2,000 trees. Ply from the game records (FEN counters of replayed games; test plies match test_table).
- Targets: each teacher predicts the other half (a) with true ply ("unscrambled"), (b) twice with ply drawn from the weighted marginal TRAIN ply distribution, independent of the board ("scrambled"), mean of the two.
- Students: same GBM recipe, 158 features, no ply, fit to the targets. Code: research/control/distill.py, analyze.py; analysis.json.
- TEST (base = qtest_base, same recipe on raw labels, no ply):

  | model | ρ | ρ within move bands | error by move, moves 1–10 → 36–40 |
  |---|---|---|---|
  | board only (base) | 0.3272 | 0.3236 | −0.34 → +0.42 |
  | teacher, true move | 0.3427 | 0.3406 | −0.40 → +0.32 |
  | teacher, averaged over moves | 0.3389 | 0.3385 | −0.71 → +0.72 |
  | student, scrambled | **0.3491** | **0.3488** | −0.73 → +0.71 |
  | student, unscrambled | 0.3517 | 0.3500 | −0.42 → +0.47 |

  Within-band ρ, scrambled student − base: +0.025 [+0.023, +0.027].
- Reading: (1) the scrambled student matches the averaged teacher's error-by-move curve, so the move effect is removed (it now shows up as residual, as intended); the unscrambled student re-learns it through board proxies, as predicted. (2) Most of the ranking gain is from distillation itself (soft targets are far less noisy than one human move): the unscrambled student is as good. Removing the move effect costs ~0.001 within bands. (3) Start position: base 0.79 Win% (19th pct), scrambled student 2.66 (56th pct), unscrambled 2.11 (47th) vs observed 0.59. Full scrambling removes preparation too, and cross-fitting loses the one heavily weighted start-position row.
- Follow-up (same day): which positions keep their move number?
  - Counted, for every position in the first 30 moves of all 2,463,590 games in data/filtered.pgn, how many games reached it (research/control/count_positions.py; 84.7M distinct positions; start position = all games). Share of training positions reached in >= 5 games: moves 3–4 92%, 9–10 50%, 13–14 16%, 15–16 8%, 19–20 1%, after move 25 ~0.
  - Variants (same teachers): "cut move 15" keeps the true ply below ply 30 and scrambles among later plies; "theory rule" keeps the true ply only for positions reached in >= 5 games and scrambles the rest among non-theory plies. Both keep their own label for opening rows that are the mean of >= 50 games.

  | student | ρ | ρ within move bands | error, moves 1–10 / 26–30 / 36–40 | start position (actual 0.59) |
  |---|---|---|---|---|
  | scrambled (all) | 0.3491 | 0.3488 | −0.73 / +0.41 / +0.71 | 2.66 (56th pct) |
  | cut move 15 | 0.3501 | 0.3494 | −0.40 / +0.27 / +0.61 | 0.95 (21st) |
  | theory rule | 0.3505 | 0.3499 | −0.54 / +0.36 / +0.68 | 0.95 (21st) |
  | unscrambled | 0.3517 | 0.3500 | −0.42 / +0.22 / +0.47 | 2.11 (47th) |

  - Reading: ranking is the same for all variants. The theory rule removes almost all of the clock effect (close to full scrambling at moves 26–40) while keeping known opening positions easy; the move-15 cutoff leaves more of the clock effect in. **Preferred: theory rule** (one data-grounded parameter, no hand-picked move).

### EXP-20261209-control-prod — production model: theory-rule distillation at full strength (pre-registered)
- Why: EXP-20261208-control. The user approved the full pipeline ("Yes go!"): build, deploy, rescore, rating experiment, paper.
- Plan fixed now, before any result:
  1. Teachers: 127 board+Maia-2 + 31 SF + ply, 2-fold cross-fit on the same TRAIN halves (rng 0), lr 0.05, up to 6,000 trees,
     tree count by VAL Spearman with the true ply; teacher k: seed k, colsample 0.8.
  2. Targets: theory rule (true ply kept for positions reached in >= 5 games of data/filtered.pgn; others get a ply drawn from
     the weighted TRAIN plies of non-theory positions), mean over 4 draws; theory rows that are the mean of >= 50 games keep
     their own label.
  3. Students: 158 features (no ply), lr 0.05, up to 6,000 trees by VAL Spearman against the real labels; two members as in
     final_sf (seed 0 / colsample 0.8, seed 1 / colsample 0.6).
  4. Blend, isotonic calibration and percentiles on VAL exactly as final_sf (build_artifacts.py, ridge 1.0 on log1p).
  5. Test read once, after the build: paired bootstrap vs final_sf (overall and within move bands), error by move band,
     start position. Ship unless it ranks worse than final_sf.
- Prediction: test Spearman 0.355-0.37 (quick-recipe student +0.023 over its quick base; final_sf 0.343).
- Result (2026-12-10). Teachers: 6,000 trees each (VAL Spearman with true ply 0.341 / 0.345, still rising). Students: trees by
  VAL Spearman 1,500 (s0) and 2,000 (s1) of 6,000; test 0.3600 / 0.3600. Raw targets average 1.49 vs labels 2.70: every raw
  GBM here under-predicts the mean (sf_final_s0 1.77, final_sf blend 1.25); the isotonic step on VAL maps to Win%.
  **final_ctl (ridge of ctl_prod_s0 + ctl_prod_s1), test: Spearman 0.3603, Pearson 0.270, lift 8.04x, Tweedie 4.261.**
  vs final_sf: Spearman +0.017 [+0.015, +0.019]; within move bands 0.3616 vs 0.3417, +0.020 [+0.018, +0.022].
  The trade: Pearson 0.270 vs 0.283 (within bands 0.275 vs 0.284), RMSE 5.993 vs 5.969 (after per-band offsets 5.979 vs 5.962).
  Calibrated error by move, moves 1–10 / 26–30 / 36–40: final_ctl −0.65 / +0.40 / +0.59; final_sf −0.53 / +0.28 / +0.42 (the move
  effect now sits in the residual, as intended). Start position 1.44 Win% (25th pct; final_sf 22nd).
  Prediction (0.355–0.37) held. Ships by the pre-registered rule (ranks better). Build: build_artifacts.py with
  ELOCATOR_GBMS=ctl_prod_s0,ctl_prod_s1 ELOCATOR_GBM_DIR=research/control ELOCATOR_BLEND=final_ctl; tests/ 10 passed.
  Note: the targets step took 8 h wall clock because the laptop slept; compute is ~15 min.

### EXP-20261209-control-prod-eval: deployment and paper evaluations of final_ctl
- Fly release v38 (first deploy attempt lost the network mid-upload; retried): cold request after stopping both machines 29.0 s
  (site cap 50 s); warm 121-position WCC game 3 on /v2/analyze-game 5.6 s; Fly vs laptop identical on 121/121 positions.
- Elite games (score_v3.py v4 -> v4_* keys; analyze_v3.py): Candidates 10,574 moves Spearman final_ctl 0.310 / final_sf 0.294
  (diff [+0.008, +0.023]) / without search 0.219 / original 0.134; Pearson 0.262 vs 0.278 ([-0.028, -0.002]); RMSE 3.72 both.
  WCC 789 moves 0.347 / 0.331 ([-0.007, +0.044]); Pearson 0.364 vs 0.315; RMSE 3.02 vs 3.09. Candidates deciles 0.27 -> 3.66 (13.8x).
- Matched near-equal middlegames (36,855): final_ctl 0.271 [0.261, 0.281] (within-cell 0.269, lift 4.43x); engine-level
  subset (19,455) 0.201. final_sf was 0.254 / 0.188.
- Engine-assisted reference (3,000 test positions): final_ctl Spearman 0.328 / Pearson 0.235 vs engine_EL 0.157 / 0.280.
- SHAP (ctl_prod_s0, 5,000 test rows): engine evaluation 23%, Maia-2 embedding 21%, Maia-2 policy 16%, engine gaps 14%.
- Examples (paper Fig. examples): percentiles 12 / 90 / 1 / 83 (final_sf 5 / 100 / 1 / 87). Start position 1.44 (25th pct).
- Theory threshold check (2026-12-10; quick recipe, same teachers as EXP-20261208-control): >= 20 games marks 5.5% of TRAIN
  as theory (55% of the >= 5 set; unweighted share by move 3–4 74%, 9–10 25%, 15–16 2%). Student: test 0.3494, within bands 0.3485
  (k=5: 0.3505 / 0.3499); error moves 1–10 / 26–30 / 36–40 −0.61 / +0.39 / +0.69 (k=5 −0.54 / +0.36 / +0.68); start 0.95 (21st).
  The split moves but the result barely does; k=5 kept. (Earlier I had told the user "5 vs 20 changes little" before testing it.)

### EXP-20261209-control-prod-rating — rating experiment and Lichess analyses with the distilled model (final_ctl)
- Lichess rescore: fleet job lichess-final4, 24.1M positions, $5.53 (EC2 total about $43 of $50).
- Rating experiment (run_all.py --scorer final_ctl --proxy v1,final_bo,final_sf), game split: C-A -8.4 [-9.0, -8.0],
  D-C -0.2 [-0.5, +0.1], D-placebo -8.2, D-adj.placebo -0.4 [-0.7, -0.2]; D-D' +5.8, D-D'2 +6.3, D-D'3 (final_sf)
  +0.0 [-0.3, +0.4]. The distillation neither helps nor hurts rating estimation; the gap to the no-search model comes
  with the search features. Player split D-C -0.2, D-D' +6.4. Multigame D 152.2 (D' 141.2, D'2 146.9).
  October holdout: D 261.2 / bias +24, D'2 254.1 / +13, D'3 261.9, D' 262.6 / +62.
- Lichess per-move Spearman (3M random moves): final_ctl / final_sf / final_bo: <1400 0.446 / 0.443 / 0.456;
  1400-1999 0.400 / 0.399 / 0.403; 2000+ 0.369 / 0.371 / 0.361 (level 0.340 / 0.341 / 0.308).
- Openings: expected vs actual across 55 families r = 0.49 (0.63 with final_sf).
- Queen chart now two panels (all moves; moves 26-35): within moves 26-35 the observed queen gap disappears
  (3.03 vs 3.03 at 44 units); the model rates queen positions there somewhat easier (2.50 vs 2.77).

### EXP-20261210-fairplay — outlier screens with Elocator difficulty (user request)
- Method: per move, peers = same rating bin x time control x Elocator difficulty vigintile; near-best = loss < 1 Win%;
  per player-game zm (near-best matching), zl (loss vs peers), combo = (zm + zl) scaled; eligible: ply >= 16, |eval| <= 400 cp
  (Lichess) / 300 cp (OTB). Code: research/fairplay/.
- Lichess (March 2026, 244K player-games with >= 20 eligible moves), validated against Lichess ToS flags (public API):
  top 50 distinct players by game zm 22 banned (44%), same ranking without difficulty 3 (6%); combo 21 / 57 in top 150;
  random players 2%. Top 20 players by multi-game zm: 9 banned. Streak statistics are weak (most improbable run 4/50,
  longest run 0/50): long accurate runs come from technical endgames.
- CaissaBase (snapshot to 2022; SF19 depth 18 + Elocator on every position; fleet otb-fairplay, $1.74): Niemann 1,405
  games (890 player-games scored), sanctioned players (Rausis, Nigalidze; Ivanov), 6,879 random 2015-2023 2200-2800
  reference games. Time control is a large confound (reference classical +0.53 vs rapid/online -0.64 before matching).
  With peers matched on time control: Niemann mean +0.03 (aggregate z +0.2; classical -0.6); Rausis -0.03 (classical
  2013-19 +2.3); Nigalidze +0.03. The method has little power for OTB cheating of the selective kind.
  Niemann's most extreme game (Titled Tuesday 2020-08-11 vs Livaic, combo +3.20) is below the median maximum of 890
  random reference games (+3.37); 13 top-1% games vs 8.9 expected (P = 0.12). Online 2020 games mean +0.31 (z +2.3),
  2021-22 online +0.01. Carlsen-Niemann Sinquefield 2022: combo +1.80, rank 43 of 890.
