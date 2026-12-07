"""Score registered models on the SF19-relabeled test subset: original labels vs SF19 labels (same positions+moves)."""
import json, glob, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness
tr, va, te, y = harness.load_split(); pos = {int(r): i for i, r in enumerate(te)}
rows = [json.loads(l) for f in sorted(glob.glob(str(ROOT / "research/fleet/out/sf19-testrel/c*/labels.jsonl"))) for l in open(f)]
ti = np.array([pos[r["row"]] for r in rows]); old = np.array([r["old_acc"] for r in rows]); new = np.array([r["acc_elo"] for r in rows])
assert np.allclose(old, y[te][ti], atol=1e-3)
out = dict(n=len(rows), label_pearson=float(np.corrcoef(old, new)[0, 1]), label_spearman=float(spearmanr(old, new)[0]),
           old_mean=float(old.mean()), new_mean=float(new.mean()), models={})
names = ["v1_deployed", "simple_material_phase_gbm", "gbm_v3_l255", "gbm_v3m_l255", "gbm_v3m_l255_aug829k_f0.25", "gbm_v3m_l255_aug829k_f1.0",
         "gbm_v3m_reg1", "nn_ens13", "final_reg1_x_nnens13"]
rng = np.random.default_rng(0); B = [rng.integers(0, len(ti), len(ti)) for _ in range(300)]
base = np.load(ROOT / "research/harness/preds/gbm_v3m_l255.npz")["test"][ti]
for n in names:
    p = np.load(ROOT / f"research/harness/preds/{n}.npz")["test"][ti]
    d = {}
    for lab, yy in (("old", old), ("sf19", new)):
        d[f"spearman_{lab}"] = float(spearmanr(p, yy)[0]); d[f"pearson_{lab}"] = float(np.corrcoef(p, yy)[0, 1])
        ds = [spearmanr(p[b], yy[b])[0] - spearmanr(base[b], yy[b])[0] for b in B]
        d[f"dspearman_vs_base_{lab}"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    out["models"][n] = d
    print(f"{n:30s} old: sp {d['spearman_old']:.4f} pe {d['pearson_old']:.4f} | sf19: sp {d['spearman_sf19']:.4f} pe {d['pearson_sf19']:.4f} | dSp vs base old {np.round(d['dspearman_vs_base_old'],4)} sf19 {np.round(d['dspearman_vs_base_sf19'],4)}")
json.dump(out, open(Path(__file__).parent / "testrel.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "models"})
