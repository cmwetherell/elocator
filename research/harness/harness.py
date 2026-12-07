"""Shared evaluation harness for Elocator move-difficulty models.

Every candidate saves predictions for the frozen val and test splits as
research/harness/preds/<name>.npz with arrays `val` and `test` (one float per position, in
split order; any monotone scale is fine, larger = harder). `python harness.py eval <name>` then:
  * rank metrics on test: Spearman, Pearson, decile lift, D1/D10 mean loss;
  * unit metrics: an isotonic map fitted on VAL (pred -> mean observed Win% loss) is applied
    to test; reports RMSE, MAE, Tweedie(1.5) deviance and calibration in Win% points, next to
    constant-mean / zero baselines;
  * paired bootstrap (resampling test positions) of the Spearman/Pearson difference vs a
    reference model (default v1_deployed);
  * appends one row to research/harness/results.jsonl.

Split: data/eval_d20_t10s/train_dedup_final.jsonl, torch.randperm(n, seed 1337), 80/10/10, exactly
as run_experiment.py; `python harness.py split` writes split_v1.npz (indices + sha256 of the source).
Board-only rule: candidates may use castling rights and en-passant (part of the position) but
not the FEN move counters (fullmove, halfmove).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"
SPLIT = H / "split_v1.npz"
# ELOCATOR_SPLIT=v2 scores against split_v2.npz (SF19 labels, dataset v2; val/test rows identical to v1).
# Default stays split_v1 so earlier numbers reproduce. `make_split` always writes split_v1.
SPLIT_EVAL = H / {"v1": "split_v1.npz", "v2": "split_v2.npz"}[__import__("os").environ.get("ELOCATOR_SPLIT", "v1")]
RESULTS = H / "results.jsonl"


def make_split():
    import torch
    recs = [json.loads(l) for l in open(SRC)]
    n = len(recs)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(1337)).numpy()
    tr, va, te = idx[:int(.8*n)], idx[int(.8*n):int(.8*n)+int(.1*n)], idx[int(.8*n)+int(.1*n):]
    y = np.array([r["accuracy"] for r in recs], np.float64)
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    np.savez(SPLIT, train=tr, val=va, test=te, y=y, src_sha256=sha)
    print(f"wrote {SPLIT}: n={n} train={len(tr)} val={len(va)} test={len(te)} sha={sha[:12]}")


def load_split():
    z = np.load(SPLIT_EVAL)
    return z["train"], z["val"], z["test"], z["y"]


def fens():
    return [json.loads(l)["fen"] for l in open(SRC)]


def rank_metrics(p, a):
    from scipy.stats import spearmanr, rankdata
    p, a = np.asarray(p, float), np.asarray(a, float)
    d = (rankdata(p, method="ordinal") - 1) * 10 // len(p)
    dec = np.array([a[d == k].mean() for k in range(10)])
    return dict(spearman=float(spearmanr(p, a)[0]), pearson=float(np.corrcoef(p, a)[0, 1]),
                lift=float(dec[-1] / dec[0]), d1=float(dec[0]), d10=float(dec[-1]))


def tweedie_dev(y, mu, p=1.5):
    mu = np.clip(mu, 0.05, None)  # floor: isotonic bins can reach ~0, where the deviance explodes
    return float(np.mean(2 * (np.power(y, 2 - p) / ((1 - p) * (2 - p)) - y * np.power(mu, 1 - p) / (1 - p) + np.power(mu, 2 - p) / (2 - p))))


def unit_metrics(pv, yv, pt, yt):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(pv, yv)
    mu = iso.predict(pt)
    q = np.quantile(mu, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, mu, side="right") - 1, 0, 9)
    cal_err = float(np.mean([abs(mu[b == k].mean() - yt[b == k].mean()) for k in range(10) if (b == k).any()]))
    m = yv.mean()
    return dict(rmse=float(np.sqrt(np.mean((mu - yt) ** 2))), mae=float(np.mean(np.abs(mu - yt))),
                tweedie=tweedie_dev(yt, mu), calib_err_decile=cal_err,
                rmse_const=float(np.sqrt(np.mean((m - yt) ** 2))), mae_zero=float(np.mean(np.abs(yt))),
                tweedie_const=tweedie_dev(yt, np.full_like(yt, m)))


def paired_boot(pt, rt, yt, n=300, seed=0):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed); ds, dp = [], []
    for _ in range(n):
        b = rng.integers(0, len(yt), len(yt))
        ds.append(spearmanr(pt[b], yt[b])[0] - spearmanr(rt[b], yt[b])[0])
        dp.append(np.corrcoef(pt[b], yt[b])[0, 1] - np.corrcoef(rt[b], yt[b])[0, 1])
    return dict(d_spearman_ci=[float(x) for x in np.percentile(ds, [2.5, 97.5])],
                d_pearson_ci=[float(x) for x in np.percentile(dp, [2.5, 97.5])])


def evaluate(name, ref="v1_deployed", notes="", boot=True, record=True):
    tr, va, te, y = load_split()
    z = np.load(H / "preds" / f"{name}.npz")
    pv, pt = z["val"].astype(float), z["test"].astype(float)
    assert len(pv) == len(va) and len(pt) == len(te), "preds must follow split order"
    yv, yt = y[va], y[te]
    row = dict(name=name, time=time.strftime("%Y-%m-%d %H:%M"), notes=notes, split=SPLIT_EVAL.stem, **rank_metrics(pt, yt), **unit_metrics(pv, yv, pt, yt))
    if boot and name != ref and (H / "preds" / f"{ref}.npz").exists():
        row.update(ref=ref, **paired_boot(pt, np.load(H / "preds" / f"{ref}.npz")["test"].astype(float), yt))
    if record:
        with open(RESULTS, "a") as f:
            f.write(json.dumps(row) + "\n")
    return row


def table():
    rows = {}
    for l in open(RESULTS):
        r = json.loads(l); rows[r["name"]] = r
    keys = ["spearman", "pearson", "lift", "d1", "d10", "rmse", "tweedie", "calib_err_decile"]
    print(f"{'model':42s} " + " ".join(f"{k[:8]:>8s}" for k in keys) + "   dSpearman CI")
    for r in sorted(rows.values(), key=lambda r: -r["spearman"]):
        ci = r.get("d_spearman_ci")
        print(f"{r['name'][:42]:42s} " + " ".join(f"{r[k]:8.4f}" for k in keys) + (f"   [{ci[0]:+.4f},{ci[1]:+.4f}]" if ci else ""))
    r = next(iter(rows.values()))
    print(f"constant-mean: rmse={r['rmse_const']:.4f} tweedie={r['tweedie_const']:.4f}; zero-pred MAE={r['mae_zero']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["split", "eval", "table"]); ap.add_argument("name", nargs="?")
    ap.add_argument("--notes", default=""); ap.add_argument("--ref", default="v1_deployed"); a = ap.parse_args()
    if a.cmd == "split": make_split()
    elif a.cmd == "eval": print(json.dumps(evaluate(a.name, a.ref, a.notes), indent=1))
    else: table()
