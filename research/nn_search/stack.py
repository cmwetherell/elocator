"""Stack NN preds with the GBM reference, fitted on VAL only (never test).
  python3 stack.py OUTNAME nn_a [nn_b ...] [--feats] [--partner=NAME (default gbm42_ref)]
Members are averaged in log space first (seed/arch ensemble = `nnens`), then:
  * blend:  exp(w*log nnens + (1-w)*log partner), w picked by 5-fold CV on val (the val preds are out-of-fold);
  * lgbm (--feats): LightGBM Tweedie on [log nnens, log gbm, feats42], 5-fold CV on val; test pred = mean of folds.
Writes research/harness/preds/OUTNAME.npz (and OUTNAME_ens.npz for the plain NN log-mean ensemble if >1 member)."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

D = Path(__file__).resolve().parent; HP = D.parents[0] / "harness/preds"
args = [x for x in sys.argv[1:] if not x.startswith("--")]; feats = "--feats" in sys.argv
partner = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--partner=")), "gbm42_ref")
out, members = args[0], args[1:]
s = np.load(D / "data/split_v1.npz"); va, te = s["val"], s["test"]; y = np.load(D / "data/y.npy").astype(float); yv = y[va]
L = lambda p: np.log(np.clip(p, 1e-4, None))
nv = np.mean([L(np.load(HP / f"{m}.npz")["val"]) for m in members], 0)
nt = np.mean([L(np.load(HP / f"{m}.npz")["test"]) for m in members], 0)
if len(members) > 1:
    np.savez(HP / f"{out}_ens.npz", val=np.exp(nv).astype(np.float32), test=np.exp(nt).astype(np.float32))
    print(f"{out}_ens: val spearman {spearmanr(nv, yv)[0]:.4f}")
g = np.load(HP / f"{partner}.npz"); gv, gt = g["val"].astype(float), g["test"].astype(float)
if feats: gv, gt = L(gv), L(gt)
folds = np.array_split(np.random.default_rng(0).permutation(len(va)), 5)
if not feats:  # geometric blend exp(w*log nn + (1-w)*log partner); w by 5-fold CV Spearman on val
    gv, gt = L(gv), L(gt)
    def blend(a, b, w): return np.exp(w * a + (1 - w) * b)
    ws = np.linspace(0, 1, 21); pv = np.zeros(len(va)); chosen = []
    for k, hold in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(va)), hold)
        w = ws[np.argmax([spearmanr(blend(nv[fit], gv[fit], w), yv[fit])[0] for w in ws])]; chosen.append(float(w))
        pv[hold] = blend(nv[hold], gv[hold], w)
    w = float(np.mean(chosen)); pt = blend(nt, gt, w)
    print(f"{out}: fold weights {chosen} -> w_nn={w:.2f}; OOF val spearman {spearmanr(pv, yv)[0]:.4f}")
else:
    import lightgbm as lgb
    F = np.load(D / "data/feats42.npy")
    Xv = np.column_stack([nv, gv, F[va]]); Xt = np.column_stack([nt, gt, F[te]])
    gp = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.03, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_estimators=400)
    pv = np.zeros(len(va)); pt = np.zeros(len(te))
    for hold in folds:
        fit = np.setdiff1d(np.arange(len(va)), hold)
        m = lgb.LGBMRegressor(**gp).fit(Xv[fit], yv[fit]); pv[hold] = m.predict(Xv[hold]); pt += m.predict(Xt) / 5
    print(f"{out}: OOF val spearman {spearmanr(pv, yv)[0]:.4f}")
np.savez(HP / f"{out}.npz", val=pv.astype(np.float32), test=pt.astype(np.float32))
