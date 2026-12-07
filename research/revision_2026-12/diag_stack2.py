"""GBM on 43 board features trained on the train split (with a data-scaling curve), then a stacker on the
val split over [3 NN preds + GBM pred], evaluated on test. Paired bootstrap vs the deployed ensemble."""
import json, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, torch, lightgbm as lgb
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_test_metrics as D, diag_stack as S
ROOT = D.ROOT; OUT = D.OUT

def main():
    recs = [json.loads(l) for l in open(ROOT/"data/eval_d20_t10s/train_dedup_final.jsonl")]
    n = len(recs); idx = torch.randperm(n, generator=torch.Generator().manual_seed(1337)).numpy()
    tr, va, te = idx[:int(.8*n)], idx[int(.8*n):int(.8*n)+int(.1*n)], idx[int(.8*n)+int(.1*n):]
    y = np.array([r["accuracy"] for r in recs], float); F = np.load(OUT/"feats_v2.npy")
    cache = OUT/"nn_preds_val_test.npz"
    if cache.exists():
        z = np.load(cache); Pv, Pt = z["Pv"], z["Pt"]
    else:
        fens = np.array([r["fen"] for r in recs]); dev = "mps"; md = ROOT/"src/elocator/api/model"
        sd = D.ChessCNNModel(stochastic_depth=0.3); sd.load_state_dict(torch.load(md/"cnn_stochastic_depth.pth", map_location="cpu"))
        at = D.AttentionCNN(stochastic_depth=0.3); at.load_state_dict(torch.load(md/"attention_cnn.pth", map_location="cpu"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("rx", ROOT/"src/elocator/run_experiment.py"); rx = importlib.util.module_from_spec(spec); spec.loader.exec_module(rx)
        mlp = rx.ChessModel(780); mlp.load_state_dict(torch.load(md/"mlp_retrained.pth", map_location="cpu"))
        for m in (sd, at, mlp): m.to(dev).eval()
        with Pool(8) as pool:
            Pv, Pt = S.score((sd, at, mlp), fens[va], dev, pool), S.score((sd, at, mlp), fens[te], dev, pool)
        np.savez(cache, Pv=Pv, Pt=Pt)
    cal = json.load(open(ROOT/"src/elocator/api/model/complexity_calibration.json"))
    def ens(P): return ((P[:,0]-cal["sd_min"])/(cal["sd_max"]-cal["sd_min"]) + (P[:,1]-cal["attn_min"])/(cal["attn_max"]-cal["attn_min"]) + (P[:,2]-cal["mlp_min"])/(cal["mlp_max"]-cal["mlp_min"]))/3
    yv, yt = y[va], y[te]; e_t = ens(Pt)
    rows = {"deployed ensemble": e_t}
    gp = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=127, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    rng = np.random.default_rng(0)
    for frac in (0.1, 0.25, 0.5, 1.0):
        sub = rng.permutation(tr)[:int(frac*len(tr))]
        g = lgb.LGBMRegressor(n_estimators=3000, **gp)
        g.fit(F[sub], y[sub], eval_set=[(F[va], yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
        m = D.metrics(g.predict(F[te]), yt)
        print(f"GBM-board43 train={len(sub):>7}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), f"iters={g.best_iteration_}", flush=True)
    gbm_v, gbm_t = g.predict(F[va]), g.predict(F[te]); rows["GBM board43 (train 946K)"] = gbm_t
    imp = sorted(zip(json.load(open(OUT/"feats_v2.names.json")), g.booster_.feature_importance("gain")), key=lambda x: -x[1])
    print("top gain:", [(a, round(b/sum(x[1] for x in imp)*100, 1)) for a, b in imp[:12]], flush=True)
    # stacker on val
    Xv = np.column_stack([Pv, gbm_v, F[va]]); Xt = np.column_stack([Pt, gbm_t, F[te]])
    for name, cols in [("stack NN+GBMpred", list(range(4))), ("stack NN+GBMpred+board43", list(range(Xv.shape[1])))]:
        s = lgb.LGBMRegressor(n_estimators=500, **{**gp, "learning_rate": 0.03, "num_leaves": 31})
        s.fit(Xv[:, cols], yv); rows[name] = s.predict(Xt[:, cols])
    rows["rankavg(ensemble, GBM)"] = D.rankdata(e_t) + D.rankdata(gbm_t)
    for k, p in rows.items():
        print(f"{k:32s} " + " ".join(f"{a}={b:.4f}" for a, b in D.metrics(p, yt).items()), flush=True)
    # paired bootstrap: best stack vs deployed
    best = rows["stack NN+GBMpred+board43"]; ds, dp = [], []
    for _ in range(300):
        b = rng.integers(0, len(yt), len(yt))
        ds.append(spearmanr(best[b], yt[b])[0] - spearmanr(e_t[b], yt[b])[0]); dp.append(np.corrcoef(best[b], yt[b])[0,1] - np.corrcoef(e_t[b], yt[b])[0,1])
    print("paired delta (stack - deployed): spearman 95%CI", np.percentile(ds, [2.5, 97.5]).round(4), " pearson 95%CI", np.percentile(dp, [2.5, 97.5]).round(4), flush=True)

if __name__ == "__main__":
    main()
