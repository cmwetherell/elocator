"""Writes data/feats42.npy (feats_v2 minus fullmove), data/y.npy and a copy of the harness split."""
import json, shutil
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent; R = D.parents[1]
names = json.load(open(R / "research/revision_2026-12/out/feats_v2.names.json"))
F = np.load(R / "research/revision_2026-12/out/feats_v2.npy")
keep = [i for i, n in enumerate(names) if n != "fullmove"]
np.save(D / "data/feats42.npy", F[:, keep].astype(np.float32))
json.dump([names[i] for i in keep], open(D / "data/feats42.names.json", "w"))
z = np.load(R / "research/harness/split_v1.npz"); np.save(D / "data/y.npy", z["y"].astype(np.float32))
shutil.copy(R / "research/harness/split_v1.npz", D / "data/split_v1.npz")
print(F[:, keep].shape, z["y"].shape, z["y"].mean(), (z["y"] < 0.1).mean())
