"""Geometric blend pred = exp(b0 + sum_i b_i * log(p_i)) with weights fit on VAL by Tweedie(1.5) deviance (vs blend.py's
log1p ridge, which favors rank). ELOCATOR_SPLIT=v2 python3 blend_tweedie.py NAME MEMBER [MEMBER ...]"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import harness
name, members = sys.argv[1], sys.argv[2:]
tr, va, te, y = harness.load_split()
P = [np.load(H / "preds" / f"{m}.npz") for m in members]
Lv = np.column_stack([np.log(np.clip(p["val"], 1e-3, None)) for p in P]); Lt = np.column_stack([np.log(np.clip(p["test"], 1e-3, None)) for p in P])
yv = y[va]; k = len(members)
def dev(th):
    mu = np.exp(th[0] + Lv @ th[1:]); return np.mean(-yv * mu ** -0.5 / -0.5 + mu ** 0.5 / 0.5)  # Tweedie p=1.5 up to constants
th = minimize(dev, np.r_[0.0, np.full(k, 1.0 / k)], method="L-BFGS-B").x
f = lambda Lx: np.exp(th[0] + Lx @ th[1:])
np.savez(H / "preds" / f"{name}.npz", val=f(Lv), test=f(Lt))
res = harness.evaluate(name, notes=f"geometric blend exp(b0 + sum b_i log p_i), weights fit on VAL by Tweedie(1.5) deviance; members {members}; "
                                    f"b0 {th[0]:.4f} b {np.round(th[1:], 4).tolist()}")
print(f"{name}: b {np.round(th[1:], 3).tolist()} spearman={res['spearman']:.4f} pearson={res['pearson']:.4f} lift={res['lift']:.3f} tweedie={res['tweedie']:.4f} rmse={res['rmse']:.4f}")
