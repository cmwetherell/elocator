"""Tree SHAP of the first final GBM member (research/control/ctl_prod_s0.txt) on 5,000 random test positions
(158 columns: 127 board + Maia-2, then the 31 Stockfish search features). Writes out/shap_final_5k.npy (+ idx)."""
import json
from pathlib import Path
import numpy as np, lightgbm as lgb
R = Path(__file__).resolve().parents[2]; O = Path(__file__).parent / "out"
z = np.load(R / "research/harness/split_v2.npz"); te = z["test"]
idx = np.sort(np.random.default_rng(0).choice(len(te), 5000, replace=False)); rows = te[idx]
F = np.load(R / "research/gbm_search/out/feats_v3m_v2.npy", mmap_mode="r"); S = np.load(R / "research/sfd10/sf_feats.npy", mmap_mode="r")
order = np.argsort(rows); X = np.empty((len(rows), 158), np.float32)
X[order] = np.concatenate([np.asarray(F[rows[order]]), np.asarray(S[rows[order]])], 1)
b = lgb.Booster(model_file=str(R / "research/control/ctl_prod_s0.txt")); assert b.num_feature() == 158
C = b.predict(X, pred_contrib=True, num_threads=2)
np.save(O / "shap_final_5k.npy", C[:, :-1].astype(np.float32)); np.save(O / "shap_final_idx.npy", idx)
print(C.shape, "mean |shap| top:", np.argsort(-np.abs(C[:, :-1]).mean(0))[:10])
