"""Collect finished sf19-label-v2 chunks and build an augmentation file (X = feats_v3 + Maia-2, y = acc_elo) for gbm_run --aug.
Retest chunks (0-23) are excluded (their positions are already in the dataset). Usage: build_aug.py OUT.npz"""
import json, sys, subprocess
from pathlib import Path
import numpy as np, boto3
ROOT = Path(__file__).resolve().parents[2]; ST = ROOT / "research/fleet/staging/sf19v2"; OUT = ROOT / "research/fleet/out/sf19-label-v2"
n_rows = [sum(1 for _ in open(ST / f"chunk_{i:05d}.jsonl")) for i in range(3342)]; off = np.concatenate([[0], np.cumsum(n_rows)])
s3 = boto3.client("s3", region_name="us-east-1"); done = set()
for pg in s3.get_paginator("list_objects_v2").paginate(Bucket="elocator-data", Prefix="fleet/sf19-label-v2/done/"):
    done |= {int(o["Key"].split("/c")[-1][:5]) for o in pg.get("Contents", [])}
idx, y = [], []
for c in sorted(done):
    if c < 24: continue
    f = OUT / f"c{c:05d}/labels.jsonl"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); s3.download_file("elocator-data", f"fleet/sf19-label-v2/out/c{c:05d}/labels.jsonl", str(f))
    rows = [json.loads(l) for l in open(f)]
    src = [json.loads(l)["fen"] for l in open(ST / f"chunk_{c:05d}.jsonl")]
    assert [r["fen"] for r in rows] == src, c
    idx.extend(range(off[c], off[c] + len(rows))); y.extend(r["acc_elo"] for r in rows)
idx = np.array(idx); y = np.array(y, dtype=np.float32)
A = np.load(ROOT / "research/gbm_search/out/feats_v3_sf19v2.npy", mmap_mode="r"); M = np.load(ROOT / "research/maia2/out/sf19v2/maia2_feats.npy", mmap_mode="r")
X = np.concatenate([A[idx], M[idx]], 1).astype(np.float32)
np.savez(sys.argv[1], X=X, y=y, idx=idx)
print(f"{len(done)} done chunks, {len(y)} new training rows, label mean {y.mean():.3f}")
