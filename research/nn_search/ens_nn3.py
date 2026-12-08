"""EXP-20261208-nn-sf: build nn3_ens13 (geometric mean of the 13 nn3_* members, clip 1e-4, as nn2_ens13), register
it with the harness, assemble model/nn3_ens13/ in the nn2_ens13 layout plus sf31_norm.npz, and check serving parity.
Member preds are the fp32 re-predictions of the val-selected epoch (preds/<name>_fp32.npz from `--final-fp32 1`).
  python3 ens_nn3.py build                  # harness preds nn3_<member>.npz + nn3_ens13.npz, model dir
  python3 ens_nn3.py register               # ELOCATOR_SPLIT=v2 harness eval of the 13 members and the ensemble
  python3 ens_nn3.py check [N] [MODEL_DIR] [PREDS]   # src NNEnsemble on N random val/test rows vs saved preds
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent; R = D.parent; H = R / "harness"; MD = D / "model/nn3_ens13"
# v3c and v3e were lost to spot reclaims at epoch 3-4; their members were rerun as v3f-v3i, and v3h (reclaimed) as v3j-v3k (later runs win)
RUNS = ["nn3-v3a", "nn3-v3b", "nn3-v3c", "nn3-v3d", "nn3-v3e", "nn3-v3f", "nn3-v3g", "nn3-v3h", "nn3-v3i", "nn3-v3j", "nn3-v3k"]


def members():
    names = [l.split("--name ")[1].split()[0] for l in (D / "queues/v3_all.txt").read_text().splitlines() if l.strip()]
    assert len(names) == 13
    where = {}
    for r in RUNS:
        for p in (D / "runs" / r / "out/logs").glob("nn3_*.json"):
            if p.stem in names: where[p.stem] = D / "runs" / r / "out"
    missing = [n for n in names if n not in where or not (where[n] / "preds" / f"{n}_fp32.npz").exists()
               or not (where[n] / "logs" / f"{n}.pt").exists()]
    assert not missing, f"missing members: {missing}"
    return names, where


def build():
    names, where = members()
    for n in names:
        shutil.copy(where[n] / "preds" / f"{n}_fp32.npz", H / "preds" / f"{n}.npz")
    P = {s: np.stack([np.load(H / "preds" / f"{n}.npz")[s].astype(np.float64) for n in names]) for s in ["val", "test"]}
    ens = {s: np.exp(np.log(np.clip(P[s], 1e-4, None)).mean(0)).astype(np.float32) for s in P}
    np.savez(H / "preds/nn3_ens13.npz", **ens)
    MD.mkdir(parents=True, exist_ok=True)
    for n in names:
        for ext in [".pt", ".json"]:
            shutil.copy(where[n] / "logs" / f"{n}{ext}", MD / f"{n}{ext}")
    shutil.copy(D / "data_v2/feats42_norm.npz", MD / "feats42_norm.npz")
    shutil.copy(D / "data_v2/sf31_norm.npz", MD / "sf31_norm.npz")
    print("nn3_ens13 preds written;", len(names), "members copied to", MD)


def register():
    names, where = members(); env = dict(os.environ, ELOCATOR_SPLIT="v2")
    for n in names + ["nn3_ens13"]:
        if n == "nn3_ens13":
            notes = ("NN track EXP-20261208-nn-sf: geometric mean of the 13 nn3_* members (nn2_ens13 recipes/seeds/epochs, "
                     "no selection) with the 31 Stockfish 19 search features (static, d6, d8, d10; research/sfd10/sf_feats.npy) "
                     "appended to feats42; fp32 preds; paired bootstrap vs nn2_ens13")
        else:
            L = json.load(open(where[n] / "logs" / f"{n}.json")); a = L["args"]
            keys = ["epochs", "lr", "hflip", "seed", "split_file", "weights", "sf_file"]
            notes = (f"NN track EXP-20261208-nn-sf: " + " ".join(f"{k}={a.get(k)}" for k in keys) +
                     f"; best val spearman (amp) {L['best_val_spearman']:.4f} at epoch {L['best_epoch']}; fp32 val spearman "
                     f"{L['fp32_val']['spearman']:.4f}; params={L['params']}; preds = fp32 re-prediction")
        r = subprocess.run(["python3", str(H / "harness.py"), "eval", n, "--ref", "nn2_ens13", "--notes", notes],
                           capture_output=True, text=True, env=env)
        if r.returncode: print(n, r.stderr[-800:]); continue
        row = json.loads(r.stdout)
        print(f"{n:24s} test spearman {row['spearman']:.4f} pearson {row['pearson']:.4f} lift {row['lift']:.2f} "
              f"tweedie {row['tweedie']:.4f} dSpearman vs nn2_ens13 {row.get('d_spearman_ci')}", flush=True)


def check(n=2000, md=MD, preds=H / "preds/nn3_ens13.npz"):
    """Serving parity: FEN (research/sfd10/all_fens.txt) -> src nn_ensemble.enc + feats_v2[1:] + raw sf_feats row ->
    NNEnsemble.score, vs the saved ensemble preds, on n random rows of val+test (seed 0)."""
    import torch  # noqa: F401 (import torch before anything that may pull in lightgbm)
    sys.path.insert(0, str(R.parent / "src")); from elocator.v2 import nn_ensemble, feats_v2
    s = np.load(D / "data_v2/split_v2.npz"); z = np.load(preds)
    rows_all = np.concatenate([s["val"], s["test"]]); p_all = np.concatenate([z["val"], z["test"]])
    k = np.sort(np.random.default_rng(0).choice(len(rows_all), n, replace=False)); rows = rows_all[k]
    want = set(rows.tolist()); fens = {}
    with open(R / "sfd10/all_fens.txt") as f:
        for i, l in enumerate(f):
            if i in want: fens[i] = l.rstrip("\n")
    fl = [fens[i] for i in rows.tolist()]
    sf = np.asarray(np.load(R / "sfd10/sf_feats.npy", mmap_mode="r")[rows])
    ens = nn_ensemble.NNEnsemble(md); torch.set_num_threads(8)
    encs = [nn_ensemble.enc(f) for f in fl]; f42 = np.array([feats_v2.feats(f)[1:] for f in fl], np.float32)
    got = ens.score(encs, f42, sf=sf) if ens.uses_sf else ens.score(encs, f42)
    ref = p_all[k].astype(np.float64)
    rel = np.abs(got / ref - 1); ab = np.abs(got - ref)
    print(f"{md.name}: uses_sf={ens.uses_sf}, {len(ens.members)} members; {n} rows ({(k < len(s['val'])).sum()} val, "
          f"{(k >= len(s['val'])).sum()} test; {int(np.isnan(sf[:, 0]).sum())} with NaN static eval): "
          f"max rel diff {rel.max():.2e} (median {np.median(rel):.1e}), max abs diff {ab.max():.2e}, pearson {np.corrcoef(got, ref)[0, 1]:.8f}")
    return rel.max()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        a = sys.argv[2:]
        check(int(a[0]) if a else 2000, Path(a[1]) if len(a) > 1 else MD, Path(a[2]) if len(a) > 2 else H / "preds/nn3_ens13.npz")
    else:
        {"build": build, "register": register}[cmd]()
