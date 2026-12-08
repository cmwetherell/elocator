"""Score every Candidates 2026 and WCC 2026 (games 1-10) position with the current production scorer (Stockfish search
inputs, EXP-20261208-final-sf) and add its outputs to the existing score files as v3_* keys (v1_* = original model,
v2_* = the final model without search inputs). Run: .venv/bin/python research/elite/score_v3.py"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import torch  # before lightgbm
from elocator.v2.scorer import Scorer, normalize_fen
s = Scorer()
for pos, out in (("research/candidates/positions.jsonl", "research/candidates/scores.npz"),
                 ("research/wcc/wcc_positions.jsonl", "research/wcc/wcc_scores.npz")):
    fens = [normalize_fen(json.loads(l)["fen"]) for l in open(ROOT / pos)]
    t = time.time(); c = s.components(fens); dt = time.time() - t
    old = dict(np.load(ROOT / out))
    old.update(v3_expected=c["expected_loss"], v3_blend=c["blend"], v3_gbm=c["gbm"], v3_nn=c["nn"])
    np.savez(ROOT / out, **old)
    print(f"{pos}: {len(fens)} positions in {dt:.0f}s ({1000 * dt / len(fens):.0f} ms/position)", flush=True)
