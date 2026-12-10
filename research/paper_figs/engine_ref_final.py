"""Engine-assisted reference (research/maia2/engine_ref.py) vs the final model, on the Stockfish 19 test labels (split_v2)."""
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "research/harness")); import harness as H
O = ROOT / "research/maia2/out"
M = {r["row"]: r for r in json.load(open(O / "engine_maia.json"))["positions"]}
S = {json.loads(l)["row"]: json.loads(l) for l in open(O / "engine_sf.jsonl")}
z = np.load(O / "engine_subset.npz"); j, rows = z["test_pos"], z["rows"]
tr, va, te, y = H.load_split(); assert np.array_equal(te[j], rows); ys = y[rows]
k = math.log(10) / 400; w = lambda cp: 50 + 50 * (2 / (1 + np.exp(-k * np.asarray(cp, float))) - 1)
eng = np.array([(np.array(M[int(r)]["probs"]) * np.maximum(0, w(S[int(r)]["cp_before"]) - w(S[int(r)]["cp_after"]))).sum() for r in rows])
P = {"engine_EL": eng, **{n: np.load(ROOT / f"research/harness/preds/{n}.npz")["test"][j].astype(float) for n in ("final_ctl", "final_sf", "ridge_final2", "v1_deployed")}}
out = dict(n=len(rows), metrics={n: H.rank_metrics(p, ys) for n, p in P.items()},
           boot={f"engine_EL - {b}": H.paired_boot(eng, P[b], ys, n=1000) for b in ("final_ctl", "final_sf", "ridge_final2", "v1_deployed")})
json.dump(out, open(Path(__file__).parent / "engine_ref_final.json", "w"), indent=1); print(json.dumps(out, indent=1))
