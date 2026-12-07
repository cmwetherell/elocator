"""Data-scaling curve for the final NN recipe R* (full planes, feats in + aux w=1, Tweedie, no flip, lr 1e-3).
Per train fraction: group runs by epoch setting, pick the setting with the best MEAN val Spearman over seeds
(selection on val only), report mean val/test Spearman, Pearson, lift (and the seed range), then fit on the
means: Spearman = a + b*log2(n) and Spearman = s_inf - c*n^-alpha, extrapolated to 2x/4x/8x the train split.
Also reports the single-member log-mean ensemble at each fraction (all seeds of the chosen setting).
Writes logs/scaling.json."""
import json, re
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scipy.optimize import curve_fit

H = Path(__file__).resolve().parents[1] / "harness"
s = np.load(H / "split_v1.npz"); y = s["y"]; va, te = s["val"], s["test"]; N = len(s["train"])
def met(p, a):
    o = np.argsort(p, kind="stable"); d = np.array_split(a[o], 10)
    return spearmanr(p, a)[0], np.corrcoef(p, a)[0, 1], d[-1].mean() / d[0].mean()
runs = {}  # frac -> epochs -> [names]
for p in H.glob("preds/nn_bscale*_f*_e*.npz"):
    m = re.match(r"nn_bscales?1?_f(\d+)_e(\d+)$", p.stem)
    tag, e = m.group(1), int(m.group(2)); frac = 1.0 if tag == "1" else float("0." + tag[1:])
    runs.setdefault(frac, {}).setdefault(e, []).append(p.stem)
full4 = ["nn_r_aux1_noflip_e4", "nn_best_s1", "nn_best_s2", "nn_best_s3"]
runs.setdefault(1.0, {}).setdefault(4, []).extend([n for n in full4 if (H / f"preds/{n}.npz").exists()])
runs[1.0].setdefault(8, []).extend(sorted(p.stem for p in H.glob("preds/nn_long_e8_s*.npz")))
rows = []
for frac in sorted(runs):
    cand = {}
    for e, names in runs[frac].items():
        P = {n: np.load(H / f"preds/{n}.npz") for n in names}
        v = [met(P[n]["val"], y[va]) for n in names]; t = [met(P[n]["test"], y[te]) for n in names]
        ens_v = np.mean([np.log(np.clip(P[n]["val"], 1e-4, None)) for n in names], 0)
        ens_t = np.mean([np.log(np.clip(P[n]["test"], 1e-4, None)) for n in names], 0)
        cand[e] = dict(epochs=e, names=names, n_seeds=len(names), val=np.mean(v, 0).tolist(), test=np.mean(t, 0).tolist(),
                       val_spearman_range=[min(x[0] for x in v), max(x[0] for x in v)], test_spearman_range=[min(x[0] for x in t), max(x[0] for x in t)],
                       ens_val=list(met(ens_v, y[va])), ens_test=list(met(ens_t, y[te])))
    best = max(cand.values(), key=lambda c: c["val"][0])
    rows.append(dict(frac=frac, n=int(round(frac * N)), chosen=best, all_settings={e: c["val"][0] for e, c in cand.items()}))
    b = best
    print(f"{frac:6.3f} n={rows[-1]['n']:>7} e={b['epochs']:>2} seeds={b['n_seeds']} | val S={b['val'][0]:.4f} [{b['val_spearman_range'][0]:.4f},{b['val_spearman_range'][1]:.4f}] P={b['val'][1]:.4f} L={b['val'][2]:.2f}"
          f" | test S={b['test'][0]:.4f} P={b['test'][1]:.4f} L={b['test'][2]:.2f} | ens test S={b['ens_test'][0]:.4f} | settings {rows[-1]['all_settings']}")
n = np.array([r["n"] for r in rows], float); out = {"points": rows}
for split, k in (("val", "val"), ("test", "test")):
    sv = np.array([r["chosen"][k][0] for r in rows])
    b, a = np.polyfit(np.log2(n), sv, 1)
    fit = dict(log2=dict(a=float(a), b_per_doubling=float(b), extrap={f"{m}x": float(a + b * np.log2(m * N)) for m in (2, 4, 8)}))
    try:
        (si, c, al), _ = curve_fit(lambda x, si, c, al: si - c * x ** (-al), n, sv, p0=(sv.max() + 0.005, 1.0, 0.3), bounds=([0, 0, 0.01], [1, 1e4, 3]), maxfev=50000)
        fit["power"] = dict(s_inf=float(si), c=float(c), alpha=float(al), extrap={f"{m}x": float(si - c * (m * N) ** (-al)) for m in (2, 4, 8)})
    except Exception as e:
        fit["power"] = f"fit failed: {e}"
    out[split] = fit
    print(split, json.dumps(fit))
json.dump(out, open(Path(__file__).resolve().parent / "logs/scaling.json", "w"), indent=1, default=float)
