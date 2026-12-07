"""Train LightGBM on a board-only feature matrix (train split), early-stop on val, save harness preds.
Usage: python3 gbm_run.py <name> --feats out/feats_v3.npy [--drop a,b] [--leaves 127] [--lr 0.05] [--power 1.5]
       [--objective tweedie|regression] [--frac 1.0] [--min-child 200] [--threads 4] [--notes ...]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, lightgbm as lgb
H = Path(__file__).resolve().parents[1] / "harness"; sys.path.insert(0, str(H))
import harness

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--feats", default=str(Path(__file__).parent / "out/feats_v3.npy"))
ap.add_argument("--drop", default=""); ap.add_argument("--leaves", type=int, default=127); ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--power", type=float, default=1.5); ap.add_argument("--objective", default="tweedie"); ap.add_argument("--frac", type=float, default=1.0)
ap.add_argument("--min-child", type=int, default=200); ap.add_argument("--colsample", type=float, default=0.8)
ap.add_argument("--l2", type=float, default=0.0); ap.add_argument("--aug", default="", help="npz with X (same columns as --feats) and y: extra TRAIN rows")
ap.add_argument("--aug-frac", type=float, default=1.0); ap.add_argument("--min-split-gain", type=float, default=0.0)
ap.add_argument("--weights", type=int, default=0, help="1: per-row training weights from the split file's `w` (split_v2: dedup group size)")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--notes", default=""); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
F = np.load(a.feats); names = json.load(open(Path(a.feats).with_suffix(".names.json")))
assert "fullmove" not in names
keep = [i for i, n in enumerate(names) if n not in set(filter(None, a.drop.split(",")))]
tr, va, te, y = harness.load_split()
if a.frac < 1: tr = np.random.default_rng(a.seed).permutation(tr)[:int(a.frac * len(tr))]
Xtr, ytr = F[tr][:, keep], y[tr]
wtr = np.load(harness.SPLIT_EVAL)["w"][tr] if a.weights else None
if a.aug:
    z = np.load(a.aug); Xa, ya = z["X"][:, keep], z["y"]
    if a.aug_frac < 1:
        ia = np.random.default_rng(a.seed + 1).permutation(len(ya))[:int(a.aug_frac * len(ya))]; Xa, ya = Xa[ia], ya[ia]
    Xtr, ytr = np.concatenate([Xtr, Xa]), np.concatenate([ytr, ya])
p = dict(reg_lambda=a.l2, min_split_gain=a.min_split_gain, objective=a.objective, learning_rate=a.lr, num_leaves=a.leaves, min_child_samples=a.min_child, subsample=0.8, subsample_freq=1,
         colsample_bytree=a.colsample, n_estimators=10000, verbose=-1, n_jobs=a.threads, random_state=a.seed)
if a.objective == "tweedie": p["tweedie_variance_power"] = a.power
t0 = time.time()
assert not (a.aug and a.weights), "--aug and --weights together are not supported"
g = lgb.LGBMRegressor(**p).fit(Xtr, ytr, sample_weight=wtr, eval_set=[(F[va][:, keep], y[va])], callbacks=[lgb.early_stopping(200, verbose=False)])
np.savez(H / "preds" / f"{a.name}.npz", val=g.predict(F[va][:, keep]), test=g.predict(F[te][:, keep]))
g.booster_.save_model(str(Path(__file__).parent / "out" / f"{a.name}.txt"))
r = harness.evaluate(a.name, notes=f"{a.notes} | feats={Path(a.feats).name} n_feat={len(keep)} train={len(ytr)} (base {len(tr)}) iters={g.best_iteration_} {vars(a)}")
print(f"{a.name}: spearman={r['spearman']:.4f} pearson={r['pearson']:.4f} lift={r['lift']:.3f} tweedie={r['tweedie']:.4f} rmse={r['rmse']:.4f} iters={g.best_iteration_} ({time.time()-t0:.0f}s)", flush=True)
