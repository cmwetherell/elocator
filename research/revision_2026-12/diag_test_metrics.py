"""Recompute complexity-model metrics on the fixed 1.18M test split (seed 1337),
for the deployed ensemble members, ensemble variants, and simple handcrafted baselines.
Also estimates a label-noise ceiling from positions observed more than once."""
import json, sys, time, collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, chess
from scipy.stats import spearmanr, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/elocator"))
from model_cnn import ChessCNNModel, AttentionCNN
from utils import fen_to_tensor, fen_encoder
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)

def metrics(p, a):
    p, a = np.asarray(p, float), np.asarray(a, float)
    d = pd.qcut(rankdata(p, method="ordinal"), 10, labels=False)
    dec = pd.Series(a).groupby(d).mean()
    return dict(spearman=spearmanr(p, a)[0], pearson=np.corrcoef(p, a)[0, 1],
                lift=dec.iloc[-1] / dec.iloc[0], d1=dec.iloc[0], d10=dec.iloc[-1])

VAL = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}
def feats(fen):
    b = chess.Board(fen)
    legal = list(b.legal_moves)
    caps = sum(b.is_capture(m) for m in legal)
    checks = sum(b.gives_check(m) for m in legal)
    mat = sum(VAL[p.symbol().upper()] for p in b.piece_map().values())
    q = sum(1 for p in b.piece_map().values() if p.piece_type == chess.QUEEN)
    hang = 0
    for sq, p in b.piece_map().items():
        if p.piece_type != chess.KING and b.is_attacked_by(not p.color, sq) and not b.is_attacked_by(p.color, sq):
            hang += 1
    return [len(legal), caps, checks, int(b.is_check()), mat, q, len(b.piece_map()), hang, b.fullmove_number]
FNAMES = ["n_legal", "n_captures", "n_checks", "in_check", "material", "n_queens", "n_pieces", "n_hanging", "move_number"]

def main():
    t0 = time.time()
    recs = [json.loads(l) for l in open(ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl")]
    n = len(recs)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(1337)).numpy()
    tr, va, te = idx[:int(.8*n)], idx[int(.8*n):int(.8*n)+int(.1*n)], idx[int(.8*n)+int(.1*n):]
    fens = np.array([r["fen"] for r in recs]); y = np.array([r["accuracy"] for r in recs], float)
    print(f"n={n} train={len(tr)} val={len(va)} test={len(te)}  ({time.time()-t0:.0f}s)", flush=True)

    # --- deployed models on test ---
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    md = ROOT / "src/elocator/api/model"
    sd = ChessCNNModel(stochastic_depth=0.3); sd.load_state_dict(torch.load(md/"cnn_stochastic_depth.pth", map_location="cpu"))
    at = AttentionCNN(stochastic_depth=0.3); at.load_state_dict(torch.load(md/"attention_cnn.pth", map_location="cpu"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("rx", ROOT/"src/elocator/run_experiment.py"); rx = importlib.util.module_from_spec(spec); spec.loader.exec_module(rx)
    mlp = rx.ChessModel(780); mlp.load_state_dict(torch.load(md/"mlp_retrained.pth", map_location="cpu"))
    for m in (sd, at, mlp): m.to(dev).eval()
    cal = json.load(open(md/"complexity_calibration.json"))
    preds = {"cnn_sd": [], "attn_cnn": [], "mlp": []}
    tf = fens[te]
    with Pool(8) as pool:
        for s in range(0, len(tf), 8192):
            chunk = list(tf[s:s+8192])
            ct = torch.stack(pool.map(fen_to_tensor, chunk, chunksize=256)).to(dev)
            mt = torch.tensor(np.array(pool.map(fen_encoder, chunk, chunksize=256)), dtype=torch.float32).to(dev)
            with torch.no_grad():
                preds["cnn_sd"].append(sd(ct).squeeze(-1).float().cpu().numpy())
                preds["attn_cnn"].append(at(ct).squeeze(-1).float().cpu().numpy())
                preds["mlp"].append(mlp(mt).squeeze(-1).float().cpu().numpy() * 100)
    preds = {k: np.concatenate(v) for k, v in preds.items()}
    print(f"scored test ({time.time()-t0:.0f}s)", flush=True)
    nz = lambda v, a, b: (v - cal[a]) / (cal[b] - cal[a])
    ens = (nz(preds["cnn_sd"], "sd_min", "sd_max") + nz(preds["attn_cnn"], "attn_min", "attn_max") + nz(preds["mlp"], "mlp_min", "mlp_max")) / 3
    preds["ensemble_minmax (deployed)"] = ens
    preds["ensemble_rankavg"] = sum(rankdata(preds[k]) for k in ("cnn_sd", "attn_cnn", "mlp"))
    preds["ensemble_zavg"] = sum((preds[k]-preds[k].mean())/preds[k].std() for k in ("cnn_sd", "attn_cnn", "mlp"))
    preds["score_1_100"] = np.clip(np.searchsorted(cal["breakpoints"], ens, side="left") + 1, 1, 100)
    yt = y[te]
    rows = [dict(model=k, **metrics(v, yt)) for k, v in preds.items()]
    # bootstrap CI for deployed ensemble spearman
    rng = np.random.default_rng(0); bs = []
    for _ in range(200):
        b = rng.integers(0, len(yt), len(yt)); bs.append(spearmanr(ens[b], yt[b])[0])
    print("deployed ensemble spearman 95% CI:", np.percentile(bs, [2.5, 97.5]), flush=True)
    np.save(OUT/"test_preds.npy", np.stack([preds[k] for k in ("cnn_sd","attn_cnn","mlp")] + [ens, yt]))
    # corr between members
    print("member spearman intercorr:", {f"{a}-{b}": round(spearmanr(preds[a], preds[b])[0], 3) for a, b in [("cnn_sd","attn_cnn"),("cnn_sd","mlp"),("attn_cnn","mlp")]})

    # --- handcrafted baselines ---
    rng = np.random.default_rng(1); trs = rng.choice(tr, 300_000, replace=False)
    with Pool(8) as pool:
        Ft = np.array(pool.map(feats, list(fens[te]), chunksize=500)); Fr = np.array(pool.map(feats, list(fens[trs]), chunksize=500))
    print(f"features done ({time.time()-t0:.0f}s)", flush=True)
    for j, nm in enumerate(FNAMES):
        s = metrics(Ft[:, j] + 1e-9*rng.standard_normal(len(Ft)), yt)
        rows.append(dict(model=f"baseline: {nm}", **s))
    import lightgbm as lgb
    g = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1)
    g.fit(Fr, y[trs]); pg = g.predict(Ft)
    rows.append(dict(model="baseline: LightGBM on 9 handcrafted feats (300K train)", **metrics(pg, yt)))
    rows.append(dict(model="ensemble + LGBM-handcrafted rankavg", **metrics(rankdata(ens)+rankdata(pg), yt)))
    df = pd.DataFrame(rows); print(df.to_string(float_format=lambda x: f"{x:.4f}"), flush=True)
    df.to_csv(OUT/"test_metrics.csv", index=False)

    # --- noise ceiling from repeated FENs in the pre-dedup file ---
    obs = collections.defaultdict(list)
    for l in open(ROOT/"data/eval_d20_t10s/train_final.jsonl"):
        r = json.loads(l); obs[r["fen"]].append(r["accuracy"])
    multi = [np.array(v) for v in obs.values() if len(v) >= 2]
    # between-position variance = mean over pairs of cov; use one-way ANOVA ICC(1)
    k = np.array([len(v) for v in multi]); means = np.array([v.mean() for v in multi]); allv = np.concatenate(multi)
    N, G = len(allv), len(multi); gm = allv.mean()
    msb = (k*(means-gm)**2).sum()/(G-1); msw = sum(((v-v.mean())**2).sum() for v in multi)/(N-G)
    k0 = (N - (k**2).sum()/N)/(G-1)
    var_between = (msb-msw)/k0; icc = var_between/(var_between+msw)
    print(f"repeat positions: {G} groups, {N} obs; ICC={icc:.4f}; Pearson ceiling sqrt(ICC)={np.sqrt(max(icc,0)):.3f}; "
          f"mean y in repeats={gm:.2f} vs overall {y.mean():.2f}", flush=True)
    json.dump(dict(icc=icc, groups=G, obs=N), open(OUT/"noise_ceiling.json", "w"))

if __name__ == "__main__":
    main()
