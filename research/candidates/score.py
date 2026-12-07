"""Score Candidates positions with v1 (deployed ensemble code) and v2 (package). Run with the app venv."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); D = Path(__file__).parent
from elocator.api import app as A
from elocator.v2.scorer import Scorer
fens = [json.loads(l)["fen"] for l in open(D / "positions.jsonl")]
t = time.time(); v1 = np.array([A.get_ensemble_prediction(f) for f in fens]); print(f"v1 {time.time()-t:.0f}s", flush=True)
t = time.time(); c = Scorer().components(fens); print(f"v2 {time.time()-t:.0f}s", flush=True)
np.savez(D / "scores.npz", v1_raw=v1, v2_expected=c["expected_loss"], v2_blend=c["blend"])
