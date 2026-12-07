# Elocator paper revision: plan (2026-12-06)

Goal: post to arXiv tonight, with corrected numbers, sharper discussion and, if it earns it, a better model.
The scripts and outputs for every number below are in this folder (`diag_*.py`, `out/`, `out_*.log`).

## 1. What the paper gets right

- A clear, useful framing: the xG analogy and the difficulty-aware evaluation idea, which generalizes beyond chess.
- Real scale: 1.18M D20-labeled OTB positions and 800K Lichess player-games.
- Validation that convinces: the blunder-rate-by-rating figure (monotonic in every bracket) and the
  queen-by-material interaction. The double lift chart's bootstrap CIs are a good touch.
- It is a deployed system with live use (pawnalyze, the Candidates 2026, WCC 2026), which is rare for this kind of paper.

## 2. What a reviewer will hit (found today)

Errors (must fix):
1. **Table 1 does not reproduce.** On the fixed test split (seed 1337, n=118,230) the deployed ensemble gets
   Spearman **0.144** (95% CI 0.139-0.149), Pearson 0.156, lift **3.53x** (D1 1.19, D10 4.18).
   The paper says 0.155 / 0.155 / 3.97x (D10 4.66). The CNN-SD row (2.95x, 0.107, 0.132, 2.92) repeats the
   **357K-era** CNN's numbers; on the real test set CNN-SD is 0.128 / 0.149 / 3.34x. The ensemble MAE (2.38) is
   also the 357K-era number, and MAE is meaningless for a min-max-normalized ensemble anyway.
2. "Blunder = 3.7% win equity, about 1 pawn": by the paper's own formula, 1 pawn from equal is 9.1%, so 3.7% is
   about 40 cp. That is below Lichess's *inaccuracy* line (10%), so "blunder" is the wrong word.
3. The text on the legal-move chart ("flat between 5 and 30") does not match the figure (a dip at about 10, and the start position at 20).
4. "1,182,286 unique position-move pairs": the dedup is by FEN, so these are unique positions (1.41M evaluated,
   228K repeats dropped).
5. Appendix table: `mean_expected_ensemble`, `std_complexity` and `max_complexity` come from the ensemble but lack the star.
6. The date (April 2026).

Weaknesses (should fix):
7. **No baselines for the complexity model.** A LightGBM on 9 trivial board counts (legal moves, captures,
   material and so on; 300K train) gets **Spearman 0.161**, which beats the ensemble's 0.144, though it loses on
   Pearson (0.130) and lift (2.85x). Single features such as `n_pieces` (0.131) and `material` (0.133) nearly match the MLP.
   A reviewer will run this in five minutes. We must report it, and ideally beat it.
8. **No noise ceiling.** The model's r of about 0.15 reads as weak with no ceiling. From the 37,852 positions
   seen 2+ times: ICC is about 0.30-0.35 at every move-number bucket we can measure, so a perfect model would
   reach Pearson of about 0.55-0.6. That is an upper bound inflated by opening theory (players repeat book moves
   that Stockfish dislikes). It is still the right framing: single-move labels are noisy, and there is headroom.
9. **The Elo experiment has confounds:**
   - Model A has 20 features against Model B's 10, each pruned on its own, so the comparison is not nested.
   - Time control is in the records but not used as a feature; it is the biggest confounder of rating and error rate.
   - The split is random over player-games, so the same player appears in train and test.
   - The two kinds of complexity signal are not separated: *exposure* (which positions you reach, a style/strength
     signal) and *difficulty adjustment* (error relative to expected), which is the paper's actual claim.
   - There is no comparison with a simple difficulty proxy, such as the board-feature GBM.
10. Related work is missing the most relevant prior paper: **Anderson, Kleinberg & Mullainathan (KDD 2016),
    "Assessing human error against a benchmark of perfection"**, which studies blunder rate against
    difficulty and skill (our Figure 9 story). It also lacks Maia-2 (Tang et al., NeurIPS 2024) and Regan's later work.
11. The paper never says the Spearman/Pearson split is driven by the zero-inflated labels (42% ~0), nor why
    lift is the operational metric.
12. "Prospective applications" now has real deployments (the Candidates 2026 analysis, WCC 2026 live). These
    deserve a short case study instead.

## 3. Should we improve the model first?

The evidence says yes, and that the cheap route is **inputs and features, not more Stockfish data**:
- Stacking [3 NN preds + 9 board counts], trained on the val split only, gives Spearman 0.167, Pearson 0.159 and
  lift 3.76x. It beats the deployed ensemble on all three, after about 5 minutes of work.
- The NN members agree with each other at 0.77-0.89, so the ensemble adds little diversity. The board-count GBM
  is a different kind of predictor.
- **Result (14:00): a LightGBM on 43 board-only features (`feats_v2.py`, python-chess, no engine) beats the
  deployed neural ensemble on every metric.** Test split: Spearman **0.197** vs 0.144, Pearson **0.185** vs
  0.156, lift **5.15x** vs 3.53x (D1 0.88, D10 4.53). Stacking the NN members on top adds little
  (Spearman 0.203, lift 4.80x). Paired bootstrap of stack minus deployed: Spearman +0.056 to +0.063, Pearson +0.023 to +0.033.
- It does not depend on move number, which the NN encodings never see: without it the model scores
  0.191 / 0.181 / 5.04x. Without move number *and* all material features it still scores 0.182 / 0.162 / 4.13x.
  So tactical and mobility features (captures, threats, opponent mobility, checks) carry signal the NNs did not learn.
  Top gain: mat_diff 18%, fullmove 13%, n_legal 7%, mat_them 6%, n_captures 6%, them_captures 4%, them_mobility 4%.
- **Data-scaling curve (GBM):** Spearman 0.186 / 0.194 / 0.197 / 0.197 at 95K / 236K / 473K / 946K training
  positions. It is flat beyond about 250K, so **more Stockfish labels would not help this model: skip fleet labeling.**
- Adding move number and mat_diff to the NN members (stacked on val) reaches only 0.169, so the NNs alone are not the way forward.

**Updated recommendation (14:00):** v2 = the board-feature GBM, optionally stacked with the NN members; it
passes the gate below by a wide margin. This changes the paper's story: from "a neural ensemble" to
"interpretable board features beat CNNs on noisy single-move labels; the score is explainable by chess
concepts (SHAP)". Caleb decides the framing. The remaining test is option B (Maia-2), which could add learned
features on top. Two caveats to handle: partial FENs get padded with move number 1 in the API (impute or
drop `fullmove`; dropping it costs about 0.003 Spearman), and the GBM's percentile calibration must be redone on val.

Options, roughly by value per hour:
- **A. Stacked v2 (today, about 2-3 h):** 43 board features, a GBM trained on train, then a stacker over
  [NN members + GBM] trained on val. Board-only inference stays (python-chess plus a tiny GBM), so nothing
  changes about the "no engine at inference" claim.
- **B. Maia-2 features (today, about 1-2 h to test):** policy entropy, top-move probability and value at about
  2000-2200, from `pip install maia2`. This is the approach that won the puzzle-difficulty cup, and reviewers will ask why we didn't try it.
- **C. NN v2 with richer input planes** (attack maps, as Lc0/Stockfish do), trained on an EC2 GPU. Probably
  better than A in the end, but not reliably doable today; save it for arXiv v2.
- **D. More labels via the spot fleet** (every ply of the 1.18M games at about D14-16 single-thread, roughly
  90M positions for an estimated $50-150). Only worth it if the scaling curve is still climbing at 100%.
  Note that `sharded_eval.py` imports `bg/train/ec2_fleet.py`, which bg retired, so this needs a port of
  bg's `fleet.py` patterns (S3 chunk queue, `plan` by $/work, lifetime cap + `sweep`, clean-commit pinning).

**Promotion gate (pre-registered, judged as a whole as in bg):** on the test split, the paired bootstrap of
(new - deployed) must exclude 0 for Spearman, with Pearson and lift no worse. The chess-intuition figures must
still make sense, and inference must stay at least 100 positions/s on CPU.

**The deployment constraint is WCC 2026 (live through 11-12 Dec), which uses the live API.** Any new model goes in as a
versioned endpoint (`/v2/complexity`). v1 stays the default until the match ends, and the paper names the
model version it reports.

**Cascade if the model changes:** recalibrate the percentiles; rescore the 21.8M OTB positions (figures) and
27.6M Lichess moves (Elo features); rerun the Elo models and regenerate every figure. On the M2 laptop that is
about 3+ h each, so the rescoring should run on one big spot CPU instance (about $5-15). Elo features can
also be computed on a 150K-game subsample if time gets short.

## 4. Today's schedule (PST)

| When | Work |
|---|---|
| 13:00-15:30 | Model v2 experiments (A, B, scaling curve) in parallel with paper text fixes 1-6 and related work |
| 15:30 | **Model decision** (gate above) |
| 15:30-18:30 | Elo experiment redesign (nested, time control, player-grouped split, exposure vs adjustment ablation, simple-proxy baseline, multi-game aggregation); rescoring if the model changed; regenerate figures |
| 18:30-20:30 | Fold in the AI reviewers' feedback, new sections (baselines + noise ceiling, case study), final read |
| 20:30-21:30 | arXiv package: compile clean, `.bbl` included, check the figures, metadata, submit |

The work streams are independent: paper text, Elo redesign and model v2 can run in parallel (subagents).

## 5. Open questions for Caleb

1. Do you already have an arXiv account with endorsement for cs.LG / cs.AI? First-time submitters need one,
   and it can take time to get.
2. If v2 passes the gate, should it ship as `/v2/complexity` now (with pawnalyze on v1 until the WCC ends)?
3. EC2 budget for rescoring and any GPU training (my estimate: under $20 without fleet labeling).
4. Is a shallow Stockfish search at inference acceptable? My recommendation is no: keep the board-only claim
   and report engine features only as an upper-bound baseline, if at all.
