"""Per-position latency (single position, batch 1, one CPU thread unless noted) on 300 positions of the
engine subset, after 20 warm-up positions. Machine: Apple M2 laptop, shared with other jobs (not quiet).
  python3 research/maia2/latency.py board      (system python: feats_v2, GBM boosters, v1 ensemble)
  research/maia2/.venv/bin/python research/maia2/latency.py maia   (Maia-2 features: trunk + 3 Elo heads + PCA)
Appends to out/latency.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
N, WARM = 300, 20


def fens():
    z = np.load(OUT / "engine_subset.npz"); rows = set(z["rows"][:N + WARM].tolist())
    allf = [json.loads(l)["fen"] for l in open(ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl")]
    return [allf[r] for r in z["rows"][:N + WARM]]


def timeit(fn, F):
    t = []
    for f in F:
        t0 = time.perf_counter(); fn(f); t.append(time.perf_counter() - t0)
    t = np.array(t[WARM:]) * 1000
    return dict(median_ms=round(float(np.median(t)), 3), mean_ms=round(float(t.mean()), 3))


def save(d):
    f = OUT / "latency.json"; cur = json.load(open(f)) if f.exists() else {}
    cur.update(d); json.dump(cur, open(f, "w"), indent=1); print(json.dumps(d, indent=1))


def board():
    import torch, lightgbm as lgb
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "research/revision_2026-12")); sys.path.insert(0, str(ROOT / "src/elocator"))
    import feats_v2
    F = fens(); res = {}
    res["board42_features"] = timeit(lambda f: feats_v2.feats(f)[1:], F)
    x42 = np.array(feats_v2.feats(F[0])[1:], np.float32)[None]
    for name, nf in (("board42_gbm_ref", 42), ("board42_maia2_gbm", None), ("maia2_only", None)):
        b = lgb.Booster(model_file=str(OUT / f"{name}.lgb.txt")); nf = b.num_feature()
        x = np.zeros((1, nf), np.float32)
        res[f"{name}_gbm_predict"] = timeit(lambda f: b.predict(x, num_threads=1), F)
    from model_cnn import ChessCNNModel, AttentionCNN
    from utils import fen_to_tensor, fen_encoder
    import importlib.util
    md = ROOT / "src/elocator/api/model"
    sd = ChessCNNModel(stochastic_depth=0.3); sd.load_state_dict(torch.load(md / "cnn_stochastic_depth.pth", map_location="cpu"))
    at = AttentionCNN(stochastic_depth=0.3); at.load_state_dict(torch.load(md / "attention_cnn.pth", map_location="cpu"))
    spec = importlib.util.spec_from_file_location("rx", ROOT / "src/elocator/run_experiment.py"); rx = importlib.util.module_from_spec(spec); spec.loader.exec_module(rx)
    mlp = rx.ChessModel(780); mlp.load_state_dict(torch.load(md / "mlp_retrained.pth", map_location="cpu"))
    for m in (sd, at, mlp): m.eval()

    def v1(f):
        with torch.no_grad():
            ct = fen_to_tensor(f)[None]; mt = torch.tensor(np.array(fen_encoder(f)), dtype=torch.float32)[None]
            sd(ct); at(ct); mlp(mt)
    res["v1_deployed_cpu1thread"] = timeit(v1, F)
    save(res)


def maia():
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(HERE)); import extract as X
    F = fens(); z = np.load(OUT / "pca.npz"); res = {}
    for dn in ("cpu", "mps"):
        dev = torch.device(dn); m = X.load_model(dev)
        pca = (torch.from_numpy(z["mu"]).to(dev), torch.from_numpy(z["W"]).to(dev))
        def one(f):
            x, L = X.encode(f); X.batch_features(m, x[None].to(dev), L[None].to(dev), pca)
        res[f"maia2_features_3elo_{dn}" + ("_1thread" if dn == "cpu" else "")] = timeit(one, F)
    save(res)


if __name__ == "__main__":
    dict(board=board, maia=maia)[sys.argv[1]]()
