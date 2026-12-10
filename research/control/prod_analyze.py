"""EXP-20261209-control-prod: read TEST once. final_ctl (students' blend) vs final_sf (deployed): overall and within-move-band
Spearman with paired bootstrap CIs, calibrated error by move band (isotonic fit on VAL, as served), both-queens bend."""
import sys, json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
R = Path(__file__).resolve().parents[2]; D = Path(__file__).parent
sys.path.insert(0, str(R / "research/harness")); import harness
tr, va, te, y_all = harness.load_split()
T = np.load(R / "research/paper_figs/out/test_table.npz", allow_pickle=True); y = T["y"]; mv = T["ply"] // 2 + 1
assert np.allclose(y, y_all[te])
N = list(T["names"]); f = lambda n: T["X"][:, N.index(n)]
qn = (f("queens_us") > 0).astype(int) + (f("queens_them") > 0); mat = f("mat_us") + f("mat_them")
M = {"final_ctl (new)": "final_ctl", "final_sf (deployed)": "final_sf", "without search": "ridge_final2"}
cal = {}
for k, v in M.items():
    z = np.load(R / f"research/harness/preds/{v}.npz")
    cal[k] = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(z["val"], y_all[va]).predict(z["test"]); cal[k + " raw"] = z["test"]
bands = [(1, 11), (11, 16), (16, 21), (21, 26), (26, 31), (31, 36), (36, 41), (41, 51), (51, 300)]
def wb(p, i): return np.mean([spearmanr(p[i][(mv[i] >= a) & (mv[i] < b)], y[i][(mv[i] >= a) & (mv[i] < b)])[0] for a, b in bands])
allidx = np.arange(len(y)); res = {}
for k in M:
    p = cal[k + " raw"]
    res[k] = dict(rho=float(spearmanr(p, y)[0]), within=float(wb(p, allidx)), pearson_cal=float(np.corrcoef(cal[k], y)[0, 1]),
                  gaps=[float((y - cal[k])[(mv >= a) & (mv < b)].mean()) for a, b in bands],
                  both_queens=[float((y - cal[k])[(qn == 2) & (mat >= a) & (mat < b)].mean()) for a, b in [(40, 48), (48, 56), (56, 64), (64, 80)]])
rng = np.random.default_rng(0); d_all, d_wb = [], []
A, B = cal["final_ctl (new) raw"], cal["final_sf (deployed) raw"]
for _ in range(200):
    i = rng.integers(0, len(y), len(y))
    d_all.append(spearmanr(A[i], y[i])[0] - spearmanr(B[i], y[i])[0]); d_wb.append(wb(A, i) - wb(B, i))
res["new - deployed"] = dict(rho=[float(res["final_ctl (new)"]["rho"] - res["final_sf (deployed)"]["rho"])] + np.percentile(d_all, [2.5, 97.5]).tolist(),
                             within=[float(res["final_ctl (new)"]["within"] - res["final_sf (deployed)"]["within"])] + np.percentile(d_wb, [2.5, 97.5]).tolist())
print(f"{'model':22s} {'rho':>6s} {'within':>7s} {'pearson':>7s}   calibrated error (actual - predicted) by move: " + " ".join(f"{a}-{b-1 if b < 300 else '+'}" for a, b in bands))
for k in M: print(f"{k:22s} {res[k]['rho']:.4f} {res[k]['within']:7.4f} {res[k]['pearson_cal']:7.4f}   " + "  ".join(f"{g:+.2f}" for g in res[k]["gaps"]))
print("both queens, error by material 40-48/48-56/56-64/64-80:"); [print(f"  {k:22s} " + "  ".join(f"{g:+.2f}" for g in res[k]["both_queens"])) for k in M]
print("new - deployed:", json.dumps(res["new - deployed"]))
json.dump(res, open(D / "prod_analysis.json", "w"), indent=1)
