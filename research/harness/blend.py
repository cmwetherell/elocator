"""Ridge blend of harness preds on the log1p scale, fit on VAL (the recipe of final_reg1_x_nnens13), saved and registered.
    ELOCATOR_SPLIT=v2 python3 research/harness/blend.py NAME MEMBER [MEMBER ...]"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import harness
name, members = sys.argv[1], sys.argv[2:]
tr, va, te, y = harness.load_split()
L = lambda p: np.log1p(np.clip(np.asarray(p, float), 0, None))
P = [np.load(H / "preds" / f"{m}.npz") for m in members]
Lv = np.column_stack([L(p["val"]) for p in P]); Lt = np.column_stack([L(p["test"]) for p in P])
mu, sd = Lv.mean(0), Lv.std(0)
r = Ridge(alpha=1.0).fit((Lv - mu) / sd, np.log1p(y[va]))
f = lambda Lx: np.expm1(r.intercept_ + ((Lx - mu) / sd) @ r.coef_)
np.savez(H / "preds" / f"{name}.npz", val=f(Lv), test=f(Lt))
res = harness.evaluate(name, notes=f"ridge(1.0) on log1p(y), val-fit, val-standardized log preds of {members}; coef {np.round(r.coef_, 4).tolist()} "
                                    f"intercept {r.intercept_:.4f}; mu {np.round(mu, 4).tolist()} sd {np.round(sd, 4).tolist()}")
print(f"{name}: spearman={res['spearman']:.4f} pearson={res['pearson']:.4f} lift={res['lift']:.3f} tweedie={res['tweedie']:.4f}")
