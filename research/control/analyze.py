"""EXP-20261208-control analysis on TEST: overall and within-move-band ranking, error by move band (each model scaled to the
test mean so only the shape differs), the both-queens material bend, and the start position."""
import json, numpy as np, lightgbm as lgb
from pathlib import Path
from scipy.stats import spearmanr
R = Path(__file__).resolve().parents[2]; D = Path(__file__).parent
T = np.load(R / "research/paper_figs/out/test_table.npz", allow_pickle=True); y = T["y"]; mv = T["ply"] // 2 + 1
N = list(T["names"]); f = lambda n: T["X"][:, N.index(n)]
qn = (f("queens_us") > 0).astype(int) + (f("queens_them") > 0); mat = f("mat_us") + f("mat_them")
M = {"board only (base)": "qtest_base", "teacher, true move": "ctl_teacher_true", "teacher, move 22": "ctl_teacher_ref",
     "teacher, averaged": "ctl_teacher_marg", "student, scrambled": "ctl_student_scr", "student, unscrambled": "ctl_student_unscr", "student, cut move 15": "ctl_student_par", "student, theory rule": "ctl_student_book", "student, theory rule (20 games)": "ctl_student_book20"}
P = {k: np.load(R / f"research/harness/preds/{v}.npz")["test"] for k, v in M.items()}
bands = [(1, 11), (11, 16), (16, 21), (21, 26), (26, 31), (31, 36), (36, 41), (41, 51), (51, 300)]
rng = np.random.default_rng(0); res = {}
print(f"{'model':24s} {'rho':>6s} {'rho in band':>11s}  error by move band (actual - scaled prediction)")
print(" " * 44 + "  ".join(f"{a}-{b-1 if b < 300 else '+'}" for a, b in bands))
for k, p in P.items():
    within = np.mean([spearmanr(p[(mv >= a) & (mv < b)], y[(mv >= a) & (mv < b)])[0] for a, b in bands])
    ps = p * y.mean() / p.mean()
    gaps = [float((y - ps)[(mv >= a) & (mv < b)].mean()) for a, b in bands]
    bq = [float((y - ps)[(qn == 2) & (mat >= a) & (mat < b)].mean()) for a, b in [(40, 48), (48, 56), (56, 64), (64, 80)]]
    res[k] = dict(rho=float(spearmanr(p, y)[0]), within=float(within), gaps=gaps, both_queens_gaps=bq)
    print(f"{k:24s} {res[k]['rho']:.4f} {within:11.4f}  " + "  ".join(f"{g:+.2f}" for g in gaps))
print("\nboth queens, error by material 40-48 / 48-56 / 56-64 / 64-80:")
for k in P: print(f"  {k:24s} " + "  ".join(f"{g:+.2f}" for g in res[k]["both_queens_gaps"]))
# paired CI on within-band rho: student scr vs base
def wb(p, i): return np.mean([spearmanr(p[i][(mv[i] >= a) & (mv[i] < b)], y[i][(mv[i] >= a) & (mv[i] < b)])[0] for a, b in bands])
ds = []
for _ in range(100):
    i = rng.integers(0, len(y), len(y)); ds.append(wb(P["student, scrambled"], i) - wb(P["board only (base)"], i))
print("\nwithin-band rho, scrambled student - base:", round(res["student, scrambled"]["within"] - res["board only (base)"]["within"], 4), np.percentile(ds, [2.5, 97.5]).round(4))
json.dump(res, open(D / "analysis.json", "w"), indent=1)
# start position and opening theory: scaled prediction (Win%) vs actual
s = np.load(R / "research/harness/split_v2.npz"); n2 = int(s["n2"])
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); S = np.load(R / "research/sfd10/sf_feats.npy", mmap_mode="r")
of = [l for l in open(R / "research/fleet/staging/open_fens.txt").read().split("\n") if l]
i0 = n2 + [k for k, x in enumerate(of) if x.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w")][0]
x0 = np.concatenate([np.asarray(F[i0]), np.asarray(S[i0])])[None, :]
GR = np.load(D / "games_reached.npy")[np.load(R / "research/harness/split_v2.npz")["test"]]
print(f"\nstart position: actual {float(s['y'][i0]):.2f} Win%;  test positions in theory (>=5 games, n={int((GR >= 5).sum())}): actual {y[GR >= 5].mean():.2f}")
files = {"board only (base)": R / "research/sfd10/qtest_base.txt", "student, scrambled": D / "student_scr.txt", "student, unscrambled": D / "student_unscr.txt",
         "student, cut move 15": D / "student_par.txt", "student, theory rule": D / "student_book.txt", "student, theory rule (20 games)": D / "student_book20.txt"}
for k, mf in files.items():
    if not mf.exists(): continue
    sc = y.mean() / P[k].mean(); p0 = lgb.Booster(model_file=str(mf)).predict(x0)[0]
    print(f"  {k:24s} start {p0 * sc:.2f} (pct {100 * (P[k] < p0).mean():.0f});  theory positions predicted {P[k][GR >= 5].mean() * sc:.2f}")
