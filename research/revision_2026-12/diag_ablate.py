"""Ablations of the board-feature GBM: drop move number, drop material features; and the NN members + move number."""
import json, sys
from pathlib import Path
import numpy as np, torch, lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_test_metrics as D
ROOT, OUT = D.ROOT, D.OUT
recs = [json.loads(l) for l in open(ROOT/"data/eval_d20_t10s/train_dedup_final.jsonl")]
n = len(recs); idx = torch.randperm(n, generator=torch.Generator().manual_seed(1337)).numpy()
tr, va, te = idx[:int(.8*n)], idx[int(.8*n):int(.8*n)+int(.1*n)], idx[int(.8*n)+int(.1*n):]
y = np.array([r["accuracy"] for r in recs], float); F = np.load(OUT/"feats_v2.npy"); names = json.load(open(OUT/"feats_v2.names.json"))
z = np.load(OUT/"nn_preds_val_test.npz"); Pv, Pt = z["Pv"], z["Pt"]
gp = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=127, min_child_samples=200,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_estimators=3000)
def run(label, keep):
    cols = [i for i, nm in enumerate(names) if keep(nm)]
    g = lgb.LGBMRegressor(**gp); g.fit(F[tr][:, cols], y[tr], eval_set=[(F[va][:, cols], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = D.metrics(g.predict(F[te][:, cols]), y[te]); print(f"{label:40s} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
run("all 43", lambda nm: True)
run("no fullmove", lambda nm: nm != "fullmove")
run("no material (mat_*, phase)", lambda nm: not nm.startswith("mat_") and nm != "phase")
run("no fullmove, no material", lambda nm: nm != "fullmove" and not nm.startswith("mat_") and nm != "phase")
# NN members + fullmove + mat_diff, stacker trained on val
fi = [names.index("fullmove"), names.index("mat_diff")]
s = lgb.LGBMRegressor(**{**gp, "n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31})
s.fit(np.column_stack([Pv, F[va][:, fi]]), y[va]); m = D.metrics(s.predict(np.column_stack([Pt, F[te][:, fi]])), y[te])
print(f"{'NN members + fullmove + mat_diff (val)':40s} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
