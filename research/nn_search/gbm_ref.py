"""Reference LightGBM on feats42 (feats_v2 minus fullmove), same params as research/revision_2026-12/diag_stack2.py.
Writes preds/gbm42_ref.npz (val/test, fit on the full train split, early stopping on val) and
data/gbm42_oof.npy (all rows: 5-fold out-of-fold preds on train rows, the full-train model on val/test),
the offset for residual NNs."""
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr

D = Path(__file__).resolve().parent
F = np.load(D / "data/feats42.npy"); y = np.load(D / "data/y.npy").astype(float)
s = np.load(D / "data/split_v1.npz"); tr, va, te = s["train"], s["val"], s["test"]
gp = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=127, min_child_samples=200,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8)
g = lgb.LGBMRegressor(n_estimators=3000, **gp).fit(F[tr], y[tr], eval_set=[(F[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
pv, pt = g.predict(F[va]), g.predict(F[te]); it = g.best_iteration_
print(f"full: iters={it} val spearman={spearmanr(pv, y[va])[0]:.4f} pearson={np.corrcoef(pv, y[va])[0,1]:.4f}", flush=True)
(D / "preds").mkdir(exist_ok=True)
np.savez(D / "preds/gbm42_ref.npz", val=pv.astype(np.float32), test=pt.astype(np.float32))
oof = np.zeros(len(y)); oof[va], oof[te] = pv, pt
folds = np.array_split(np.random.default_rng(0).permutation(tr), 5)
for k, hold in enumerate(folds):
    fit = np.setdiff1d(tr, hold)
    m = lgb.LGBMRegressor(n_estimators=it, **gp).fit(F[fit], y[fit])
    oof[hold] = m.predict(F[hold]); print(f"fold {k}: spearman {spearmanr(oof[hold], y[hold])[0]:.4f}", flush=True)
np.save(D / "data/gbm42_oof.npy", oof.astype(np.float32))
print(f"OOF train spearman {spearmanr(oof[tr], y[tr])[0]:.4f}")
