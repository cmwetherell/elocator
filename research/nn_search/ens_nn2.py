"""EXP-20261207-sf19-relabel-nn: build nn2_ens13 (geometric mean of the 13 nn2_* members, same rule as nn_ens13 and
infer.py: exp(mean(log(clip(pred, 1e-4))))), save its preds to the harness, and assemble model/nn2_ens13/ in the
nn_ens13 layout (<member>.pt EMA state_dict + <member>.json run log + feats42_norm.npz of the v2 train rows).
  python3 ens_nn2.py build      # preds + model dir
  python3 ens_nn2.py check N    # infer.Scorer on model/nn2_ens13 reproduces the saved val preds on N val rows
"""
import json, shutil, sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent; H = D.parent / "harness"; MD = D / "model/nn2_ens13"
RUNS = ["nn2-v2a", "nn2-v2b", "nn2-v2c", "nn2-v2d", "nn2-v2e"]


def members():
    names = [l.split("--name ")[1].split()[0] for l in (D / "queues/v2_all.txt").read_text().splitlines() if l.strip()]
    assert len(names) == 13
    where = {}
    for r in RUNS:
        for p in (D / "runs" / r / "logs").glob("nn2_*.json"):
            if p.stem in names: where[p.stem] = D / "runs" / r
    missing = [n for n in names if n not in where or not (where[n] / "preds" / f"{n}.npz").exists()
               or not (where[n] / "logs" / f"{n}.pt").exists()]
    assert not missing, f"missing members: {missing}"
    return names, where


def build():
    names, where = members()
    P = {s: np.stack([np.load(H / "preds" / f"{n}.npz")[s].astype(np.float64) for n in names]) for s in ["val", "test"]}
    ens = {s: np.exp(np.log(np.clip(P[s], 1e-4, None)).mean(0)).astype(np.float32) for s in P}
    np.savez(H / "preds/nn2_ens13.npz", **ens)
    MD.mkdir(parents=True, exist_ok=True)
    for n in names:
        for ext in [".pt", ".json"]:
            shutil.copy(where[n] / "logs" / f"{n}{ext}", MD / f"{n}{ext}")
    shutil.copy(D / "data_v2/feats42_norm.npz", MD / "feats42_norm.npz")
    print("nn2_ens13 preds written;", len(names), "members copied to", MD)


def check(n=300):
    sys.path.insert(0, str(D)); import infer
    v = np.load(H / "split_v2.npz")["val"]
    rows = np.sort(np.random.default_rng(0).choice(len(v), n, replace=False))
    idx = v[rows]; assert (idx < 1_182_286).all()  # val rows are original rows
    want = set(idx.tolist()); fens = {}
    with open(D.parent.parent / "data/eval_d20_t10s/train_dedup_final.jsonl") as f:
        for i, line in enumerate(f):
            if i in want: fens[i] = json.loads(line)["fen"]
    got = infer.Scorer(MD, threads=2).score([fens[i] for i in idx.tolist()])
    ref = np.load(H / "preds/nn2_ens13.npz")["val"][rows]
    r = np.corrcoef(got, ref)[0, 1]; rel = np.abs(got / ref - 1).max()
    print(f"infer.py vs saved val preds on {n} rows: pearson {r:.6f}, max rel diff {rel:.2e}")


if __name__ == "__main__":
    {"build": build, "check": lambda: check(int(sys.argv[2]) if len(sys.argv) > 2 else 300)}[sys.argv[1]]()
