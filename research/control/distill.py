"""EXP-20261208-control: move number as a control variable, removed by distillation (the user's method).
  teacher k  : GBM on 127 board+Maia-2 + 31 SF + ply, trained on half k of TRAIN (2-fold cross-fit).
  targets    : each teacher predicts the OTHER half twice with ply drawn from the marginal TRAIN ply distribution
               (scrambled, independent of the board) -> mean = soft target; also the unscrambled prediction (control).
  student X  : GBM on the 158 features WITHOUT ply, fit to the scrambled (scr) or unscrambled (unscr) targets.
  eval       : test metrics for base / teacher (true ply, reference ply, marginalized) / students.
    ELOCATOR_SPLIT=v2 python3 distill.py teacher 0|1 | targets | student scr|unscr | eval"""
import sys, json, time
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
R = Path(__file__).resolve().parents[2]; D = Path(__file__).parent
sys.path.insert(0, str(R / "research/harness")); import harness
tr, va, te, y = harness.load_split(); w = np.load(harness.SPLIT_EVAL)["w"]; tr = np.sort(tr)
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); S = np.load(R / "research/sfd10/sf_feats.npy", mmap_mode="r")
PLY = np.load(D / "ply.npy")
half = np.random.default_rng(0).permutation(len(tr)) % 2; H = [tr[half == 0], tr[half == 1]]
X = lambda idx: np.concatenate([np.asarray(F[idx]), np.asarray(S[idx])], 1)
draw = lambda n, seed: np.random.default_rng(seed).choice(PLY[tr], n, p=w[tr] / w[tr].sum()).astype(np.float32)
P = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.1, num_leaves=255, min_child_samples=1000, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, n_estimators=2000, verbose=-1, n_jobs=4, random_state=0)
withp = lambda Xb, p: np.concatenate([Xb, p[:, None]], 1)
st = sys.argv[1]; t0 = time.time()
if st == "teacher":
    k = int(sys.argv[2]); idx = H[k]
    g = lgb.LGBMRegressor(**P).fit(withp(X(idx), PLY[idx].astype(np.float32)), y[idx], sample_weight=w[idx])
    g.booster_.save_model(str(D / f"teacher{k}.txt"))
elif st == "targets":
    T = [lgb.Booster(model_file=str(D / f"teacher{k}.txt")) for k in (0, 1)]
    scr = np.zeros(len(y)); uns = np.zeros(len(y))
    for k in (0, 1):
        idx = H[1 - k]; Xb = X(idx)
        uns[idx] = T[k].predict(withp(Xb, PLY[idx].astype(np.float32)))
        scr[idx] = np.mean([T[k].predict(withp(Xb, draw(len(idx), 10 * k + j))) for j in range(2)], 0)
    np.savez(D / "targets.npz", scr=scr, uns=uns)
elif st == "targets_partial":
    # Partial scramble: keep the true ply below CUT (preparation stays in the score); rows at or above CUT get a ply drawn
    # from the weighted TRAIN plies at or above CUT (the clock effect is removed). Rows that are already the mean of >= 50 games
    # and below CUT keep their own label (low-noise; cross-fitting would otherwise never let a teacher see them).
    CUT = 30; Tm = [lgb.Booster(model_file=str(D / f"teacher{k}.txt")) for k in (0, 1)]
    late = tr[PLY[tr] >= CUT]; pool = PLY[late]; pw = w[late] / w[late].sum()
    par = np.zeros(len(y))
    for k in (0, 1):
        idx = H[1 - k]; Xb = X(idx); out = []
        for j in range(2):
            p = PLY[idx].astype(np.float32).copy(); lm = PLY[idx] >= CUT
            p[lm] = np.random.default_rng(50 + 10 * k + j).choice(pool, lm.sum(), p=pw)
            out.append(Tm[k].predict(withp(Xb, p)))
        par[idx] = np.mean(out, 0)
    keep = tr[(w[tr] >= 50) & (PLY[tr] < CUT)]; par[keep] = y[keep]
    np.savez(D / "targets_partial.npz", par=par); print("kept own label:", len(keep))
elif st == "targets_book":
    # Per-position rule: keep the true ply for positions reached in >= BOOK games of data/filtered.pgn (opening theory);
    # every other position gets a ply drawn from the weighted TRAIN plies of non-theory positions. Same own-label rule as partial.
    BOOK = int(sys.argv[2]) if len(sys.argv) > 2 else 5; GR = np.load(D / "games_reached.npy"); Tm = [lgb.Booster(model_file=str(D / f"teacher{k}.txt")) for k in (0, 1)]
    nb = tr[GR[tr] < BOOK]; pool = PLY[nb]; pw = w[nb] / w[nb].sum(); bk = np.zeros(len(y))
    for k in (0, 1):
        idx = H[1 - k]; Xb = X(idx); out = []
        for j in range(2):
            p = PLY[idx].astype(np.float32).copy(); sm = GR[idx] < BOOK
            p[sm] = np.random.default_rng(70 + 10 * k + j).choice(pool, sm.sum(), p=pw)
            out.append(Tm[k].predict(withp(Xb, p)))
        bk[idx] = np.mean(out, 0)
    keep = tr[(w[tr] >= 50) & (GR[tr] >= BOOK)]; bk[keep] = y[keep]
    np.savez(D / ("targets_book.npz" if BOOK == 5 else f"targets_book{BOOK}.npz"), book=bk); print("theory rows in TRAIN:", int((GR[tr] >= BOOK).sum()), "kept own label:", len(keep))
elif st == "student":
    kind = sys.argv[2]
    tg = np.load(D / f"targets_{kind}.npz")["book"] if kind.startswith("book") else np.load(D / "targets_partial.npz")["par"] if kind == "par" else np.load(D / "targets.npz")["scr" if kind == "scr" else "uns"]
    if kind == "par" or kind.startswith("book"): P["n_jobs"] = 8
    g = lgb.LGBMRegressor(**P).fit(X(tr), tg[tr], sample_weight=w[tr])
    g.booster_.save_model(str(D / f"student_{kind}.txt"))
    np.savez(R / f"research/harness/preds/ctl_student_{kind}.npz", val=g.predict(X(va)), test=g.predict(X(te)))
    harness.evaluate(f"ctl_student_{kind}", notes=f"EXP-20261208-control student on {kind} teacher targets (2-fold cross-fit, ply teacher), 158 feats no ply, lr 0.1, 2000 trees")
elif st == "eval":
    T = [lgb.Booster(model_file=str(D / f"teacher{k}.txt")) for k in (0, 1)]
    tp = lambda Xb, p: np.mean([t.predict(withp(Xb, p)) for t in T], 0)
    out = {}
    for nm, idx in (("val", va), ("test", te)):
        Xb = X(idx); ref = np.full(len(idx), float(np.median(PLY[tr])), np.float32)
        out[nm] = dict(true=tp(Xb, PLY[idx].astype(np.float32)), ref=tp(Xb, ref), marg=np.mean([tp(Xb, draw(len(idx), 100 + j)) for j in range(6)], 0))
    for v in ("true", "ref", "marg"):
        np.savez(R / f"research/harness/preds/ctl_teacher_{v}.npz", val=out["val"][v], test=out["test"][v])
        harness.evaluate(f"ctl_teacher_{v}", notes=f"EXP-20261208-control teacher (mean of 2 half-TRAIN GBMs with ply) evaluated at ply={v}")
print(st, sys.argv[2:] , f"{time.time() - t0:.0f}s", flush=True)
