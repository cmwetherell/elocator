"""EXP-20261209-control-prod: full-strength theory-rule distillation (see research/LEDGER.md).
    ELOCATOR_SPLIT=v2 python3 prod.py teacher 0|1 | targets | student 0|1"""
import sys, json, time, shutil
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.stats import spearmanr
R = Path(__file__).resolve().parents[2]; D = Path(__file__).parent
sys.path.insert(0, str(R / "research/harness")); import harness
tr, va, te, y = harness.load_split(); w = np.load(harness.SPLIT_EVAL)["w"]; tr = np.sort(tr)
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); S = np.load(R / "research/sfd10/sf_feats.npy", mmap_mode="r")
PLY = np.load(D / "ply.npy"); GR = np.load(D / "games_reached.npy"); BOOK = 5
half = np.random.default_rng(0).permutation(len(tr)) % 2; H = [tr[half == 0], tr[half == 1]]  # same halves as distill.py
X = lambda idx: np.concatenate([np.asarray(F[idx]), np.asarray(S[idx])], 1)
withp = lambda Xb, p: np.concatenate([Xb, p[:, None].astype(np.float32)], 1)
def gbm(seed, col): return lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=255, min_child_samples=1000,
    subsample=0.8, subsample_freq=1, colsample_bytree=col, reg_lambda=10, n_estimators=6000, verbose=-1, n_jobs=4, random_state=seed)
def best_iter(g, Xv):
    curve = [(k, float(spearmanr(g.predict(Xv, num_iteration=k), y[va])[0])) for k in range(500, 6001, 500)]
    return max(curve, key=lambda c: c[1])[0], curve
st = sys.argv[1]; t0 = time.time()
if st == "teacher":
    k = int(sys.argv[2]); idx = H[k]
    g = gbm(k, 0.8).fit(withp(X(idx), PLY[idx]), y[idx], sample_weight=w[idx])
    b, curve = best_iter(g, withp(X(va), PLY[va]))
    g.booster_.save_model(str(D / f"prod_teacher{k}.txt"), num_iteration=b); print("teacher", k, "trees", b, curve)
elif st == "targets":
    T = [lgb.Booster(model_file=str(D / f"prod_teacher{k}.txt")) for k in (0, 1)]
    nb = tr[GR[tr] < BOOK]; pool = PLY[nb]; pw = w[nb] / w[nb].sum(); tg = np.full(len(y), np.nan)
    for k in (0, 1):
        idx = H[1 - k]; Xb = X(idx); sm = GR[idx] < BOOK; out = []
        for j in range(4):
            p = PLY[idx].astype(np.float32).copy(); p[sm] = np.random.default_rng(200 + 10 * k + j).choice(pool, sm.sum(), p=pw)
            out.append(T[k].predict(withp(Xb, p), num_threads=8))
        tg[idx] = np.mean(out, 0)
    keep = tr[(w[tr] >= 50) & (GR[tr] >= BOOK)]; tg[keep] = y[keep]
    np.savez(D / "prod_targets.npz", book=tg); print("kept own label:", len(keep), "mean target", tg[tr].mean(), "mean label", np.average(y[tr], weights=w[tr]))
elif st == "student":
    s = int(sys.argv[2]); name = f"ctl_prod_s{s}"; tg = np.load(D / "prod_targets.npz")["book"]; assert np.isfinite(tg[tr]).all()
    g = gbm(s, (0.8, 0.6)[s]).fit(X(tr), tg[tr], sample_weight=w[tr])
    Xv, Xt = X(va), X(te); b, curve = best_iter(g, Xv)
    g.booster_.save_model(str(D / f"{name}.txt"), num_iteration=b); shutil.copy(R / "research/sfd10/sf_final_s0.cols.json", D / f"{name}.cols.json")
    np.savez(R / f"research/harness/preds/{name}.npz", val=g.predict(Xv, num_iteration=b), test=g.predict(Xt, num_iteration=b))
    r = harness.evaluate(name, notes=f"EXP-20261209-control-prod student seed {s}: theory-rule targets from full-strength cross-fit ply teachers; 158 feats no ply; lr 0.05; trees by VAL Spearman {b} of 6000; curve {curve}")
    print(name, b, r)
print(st, sys.argv[2:], f"{time.time() - t0:.0f}s", flush=True)
