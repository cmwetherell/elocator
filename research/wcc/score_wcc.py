"""Score WCC positions with deployed v1 (raw ensemble, exactly the API code) and v2 (package). Also a v1 parity check
against the harness's v1_deployed test preds. Run with the app venv: .venv/bin/python research/wcc/score_wcc.py"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from elocator.api import app as A
from elocator.v2.scorer import Scorer
rows = [json.loads(l) for l in open(Path(__file__).parent / "wcc_positions.jsonl")]
fens = [r["fen"] for r in rows]
# parity: 20 test FENs
sp = np.load(ROOT / "research/harness/split_v1.npz"); te = sp["test"][:20]
allf = [json.loads(l)["fen"] for l in open(ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl")]
hv1 = np.load(ROOT / "research/harness/preds/v1_deployed.npz")["test"][:20]
mine = np.array([A.get_ensemble_prediction(allf[i]) for i in te])
print("v1 parity max abs diff vs harness:", float(np.abs(mine - hv1).max()))
t = time.time(); v1 = np.array([A.get_ensemble_prediction(f) for f in fens]); print(f"v1 {time.time()-t:.1f}s")
s = Scorer(); t = time.time(); c = s.components(fens); print(f"v2 {time.time()-t:.1f}s")
np.savez(Path(__file__).parent / "wcc_scores.npz", v1_raw=v1, v2_blend=c["blend"], v2_expected=c["expected_loss"], v2_gbm=c["gbm"], v2_nn=c["nn"])
print("saved", len(fens))
