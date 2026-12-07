"""Stacking test: LightGBM on [3 NN member preds + handcrafted feats], trained with 5-fold CV on the
val split (NN members never saw it), evaluated on test. Also ICC noise ceiling by move-number bucket."""
import json, sys, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np, torch, lightgbm as lgb
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_test_metrics as D
ROOT = D.ROOT

def score(models, fens, dev, pool):
    sd, at, mlp = models; out = [[], [], []]
    for s in range(0, len(fens), 8192):
        ch = list(fens[s:s+8192])
        ct = torch.stack(pool.map(D.fen_to_tensor, ch, chunksize=256)).to(dev)
        mt = torch.tensor(np.array(pool.map(D.fen_encoder, ch, chunksize=256)), dtype=torch.float32).to(dev)
        with torch.no_grad():
            out[0].append(sd(ct).squeeze(-1).cpu().numpy()); out[1].append(at(ct).squeeze(-1).cpu().numpy())
            out[2].append(mlp(mt).squeeze(-1).cpu().numpy()*100)
    return np.stack([np.concatenate(o) for o in out], 1)

def main():
    recs = [json.loads(l) for l in open(ROOT/"data/eval_d20_t10s/train_dedup_final.jsonl")]
    n = len(recs); idx = torch.randperm(n, generator=torch.Generator().manual_seed(1337)).numpy()
    va, te = idx[int(.8*n):int(.8*n)+int(.1*n)], idx[int(.8*n)+int(.1*n):]
    fens = np.array([r["fen"] for r in recs]); y = np.array([r["accuracy"] for r in recs], float)
    dev = "mps"; md = ROOT/"src/elocator/api/model"
    sd = D.ChessCNNModel(stochastic_depth=0.3); sd.load_state_dict(torch.load(md/"cnn_stochastic_depth.pth", map_location="cpu"))
    at = D.AttentionCNN(stochastic_depth=0.3); at.load_state_dict(torch.load(md/"attention_cnn.pth", map_location="cpu"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("rx", ROOT/"src/elocator/run_experiment.py"); rx = importlib.util.module_from_spec(spec); spec.loader.exec_module(rx)
    mlp = rx.ChessModel(780); mlp.load_state_dict(torch.load(md/"mlp_retrained.pth", map_location="cpu"))
    for m in (sd, at, mlp): m.to(dev).eval()
    with Pool(8) as pool:
        Pv, Pt = score((sd, at, mlp), fens[va], dev, pool), score((sd, at, mlp), fens[te], dev, pool)
        Fv = np.array(pool.map(D.feats, list(fens[va]), chunksize=500)); Ft = np.array(pool.map(D.feats, list(fens[te]), chunksize=500))
    Xv, Xt = np.hstack([Pv, Fv]), np.hstack([Pt, Ft]); yv, yt = y[va], y[te]
    for name, cols in [("NN preds only", slice(0, 3)), ("handcrafted only (val-trained)", slice(3, None)), ("NN + handcrafted", slice(None))]:
        g = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, n_estimators=400, learning_rate=0.03,
                              num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        g.fit(Xv[:, cols], yv); p = g.predict(Xt[:, cols])
        print(f"stack[{name}]:", {k: round(v, 4) for k, v in D.metrics(p, yt).items()}, flush=True)
    # ICC by move-number bucket
    obs = collections.defaultdict(list)
    for l in open(ROOT/"data/eval_d20_t10s/train_final.jsonl"):
        r = json.loads(l); obs[r["fen"]].append(r["accuracy"])
    for lo, hi in [(1, 8), (8, 12), (12, 16), (16, 25), (25, 999)]:
        multi = [np.array(v) for f, v in obs.items() if len(v) >= 2 and lo <= int(f.split()[-1]) < hi]
        if len(multi) < 50: print(f"moves {lo}-{hi}: {len(multi)} groups (too few)"); continue
        k = np.array([len(v) for v in multi]); allv = np.concatenate(multi); N, G = len(allv), len(multi); gm = allv.mean()
        means = np.array([v.mean() for v in multi])
        msb = (k*(means-gm)**2).sum()/(G-1); msw = sum(((v-v.mean())**2).sum() for v in multi)/(N-G); k0 = (N-(k**2).sum()/N)/(G-1)
        vb = (msb-msw)/k0; print(f"moves {lo}-{hi}: groups={G} obs={N} mean_y={gm:.2f} ICC={vb/(vb+msw):.3f}", flush=True)

if __name__ == "__main__":
    main()
