"""LightGBM (Tweedie 1.5) on board features, Maia-2 features, and both. Early stopping on val only.
Writes research/harness/preds/{board42_gbm_ref,maia2_only,board42_maia2_gbm}.npz.
Run with system python3:  python3 research/maia2/gbm.py [name ...]
"""
import json, sys, time
from pathlib import Path
import numpy as np, lightgbm as lgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/harness"))
import harness as H

GP = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=127, min_child_samples=200,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=5, verbose=-1, random_state=0)


def features():
    B = np.load(ROOT / "research/revision_2026-12/out/feats_v2.npy").astype(np.float32)
    bn = json.load(open(ROOT / "research/revision_2026-12/out/feats_v2.names.json"))
    keep = [i for i, n in enumerate(bn) if n != "fullmove"]
    B, bn = B[:, keep], [bn[i] for i in keep]
    assert "fullmove" not in bn and len(bn) == 42
    M = np.load(HERE / "out/maia2_feats.npy", mmap_mode="r")
    mn = json.load(open(HERE / "out/maia2_feats.names.json"))
    return B, bn, M, mn


def fit(name, X, names, tr, va, te, y):
    t0 = time.time()
    g = lgb.LGBMRegressor(n_estimators=5000, **GP)
    g.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    pv, pt = g.predict(X[va]), g.predict(X[te])
    np.savez(ROOT / f"research/harness/preds/{name}.npz", val=pv, test=pt)
    imp = g.booster_.feature_importance("gain"); imp = imp / imp.sum()
    top = sorted(zip(names, imp), key=lambda x: -x[1])[:15]
    # latency of the GBM itself: single-row predictions
    t1 = time.time(); [g.predict(X[te[i:i + 1]]) for i in range(200)]; lat = (time.time() - t1) / 200
    info = dict(name=name, n_feat=X.shape[1], best_iter=int(g.best_iteration_), fit_min=round((time.time() - t0) / 60, 1),
                gbm_ms_per_row_single=round(lat * 1000, 3), top_gain=[(a, round(float(b), 4)) for a, b in top])
    print(json.dumps(info), flush=True)
    g.booster_.save_model(str(HERE / f"out/{name}.lgb.txt"))
    with open(HERE / "out/gbm_info.jsonl", "a") as f:
        f.write(json.dumps(info) + "\n")


def main(which):
    tr, va, te, y = H.load_split()
    B, bn, M, mn = features()
    M = np.asarray(M, np.float32)
    assert not np.isnan(M).any(), "Maia features missing for some rows"
    sets = {"board42_gbm_ref": (B, bn), "maia2_only": (M, mn),
            "board42_maia2_gbm": (np.concatenate([B, M], 1), bn + mn)}
    for name in which or sets:
        X, names = sets[name]
        fit(name, X, names, tr, va, te, y)


if __name__ == "__main__":
    main(sys.argv[1:])
