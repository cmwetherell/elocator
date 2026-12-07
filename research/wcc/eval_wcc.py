"""Goodness of fit on the WCC 2026 classical games: v1 vs v2, both mapped to expected Win% loss by an isotonic map
fitted on the OTB validation split (as in the harness), against Stockfish 19 D20 labels of every move."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression
ROOT = Path(__file__).resolve().parents[2]; D = Path(__file__).parent; sys.path.insert(0, str(ROOT / "research/harness")); import harness
tr, va, te, y = harness.load_split()
lab = [json.loads(l) for l in open(D / "wcc_labels.jsonl")]; pos = [json.loads(l) for l in open(D / "wcc_positions.jsonl")]
assert [(a["fen"], a["move"]) for a in lab] == [(b["fen"], b["move"]) for b in pos]
yy = np.array([r["loss"] for r in lab]); game = np.array([r["game"] for r in lab]); ply = np.array([r["ply"] for r in lab])
S = np.load(D / "wcc_scores.npz")
v1v = np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"]
v1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(v1v, y[va]).predict(S["v1_raw"])
v2 = S["v2_expected"]; const = np.full_like(yy, y[tr].mean())
def tweedie(yv, mu, p=1.5):
    mu = np.clip(mu, 0.05, None); return float(np.mean(2 * (np.power(np.clip(yv, 0, None), 2 - p) / ((1 - p) * (2 - p)) - yv * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))))
def metrics(p, m):
    e = p[m] - yy[m]
    return dict(n=int(m.sum()), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(e.mean()), tweedie=tweedie(yy[m], p[m]),
                pearson=float(pearsonr(p[m], yy[m])[0]) if np.std(p[m]) > 0 else None, spearman=float(spearmanr(p[m], yy[m])[0]) if np.std(p[m]) > 0 else None)
def loo_scale(p, m):
    """one multiplicative scale per model, fitted leave-one-game-out on WCC (removes the level shift, keeps the shape)"""
    out = np.empty_like(p)
    for g in np.unique(game):
        f = m & (game != g); k = (p[f] * yy[f]).sum() / (p[f] ** 2).sum(); out[game == g] = k * p[game == g]
    return out
rng = np.random.default_rng(0); games = np.unique(game)
res = {"labels": dict(n=len(yy), mean_loss=float(yy.mean()), share_zero=float((yy < 0.1).mean()), otb_train_mean=float(y[tr].mean()))}
for name, m in [("all moves", np.ones(len(yy), bool)), ("ply >= 16 (past the opening)", ply >= 16)]:
    r = {k: metrics(p, m) for k, p in [("v1", v1), ("v2", v2), ("constant OTB mean", const)]}
    r["v1 rescaled (LOGO)"] = metrics(loo_scale(v1, m), m); r["v2 rescaled (LOGO)"] = metrics(loo_scale(v2, m), m)
    # game-cluster bootstrap of RMSE and Spearman differences v2 - v1
    dr, ds = [], []
    for _ in range(2000):
        gs = rng.choice(games, len(games)); idx = np.concatenate([np.where((game == g) & m)[0] for g in gs])
        dr.append(np.sqrt(np.mean((v2[idx] - yy[idx]) ** 2)) - np.sqrt(np.mean((v1[idx] - yy[idx]) ** 2)))
        ds.append(spearmanr(v2[idx], yy[idx])[0] - spearmanr(v1[idx], yy[idx])[0])
    r["v2-v1 RMSE 95% CI (game bootstrap)"] = [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))]
    r["v2-v1 Spearman 95% CI (game bootstrap)"] = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    res[name] = r
per = {}
for g in games:
    m = game == g
    per[int(g)] = dict(n=int(m.sum()), mean_loss=float(yy[m].mean()), rmse_v1=float(np.sqrt(np.mean((v1[m]-yy[m])**2))), rmse_v2=float(np.sqrt(np.mean((v2[m]-yy[m])**2))),
                       sp_v1=float(spearmanr(v1[m], yy[m])[0]), sp_v2=float(spearmanr(v2[m], yy[m])[0]))
res["per_game"] = per
# largest errors in the match: where were the big mistakes, and what did each model expect there?
top = np.argsort(-yy)[:8]
res["biggest_mistakes"] = [dict(game=int(game[i]), ply=int(ply[i]), move=lab[i]["move"], loss=float(yy[i]), v1=float(v1[i]), v2=float(v2[i]),
                                v1_pct_rank=float((v1 < v1[i]).mean()), v2_pct_rank=float((v2 < v2[i]).mean())) for i in top]
json.dump(res, open(D / "wcc_eval.json", "w"), indent=1)
print(json.dumps(res["labels"]))
for name in ("all moves", "ply >= 16 (past the opening)"):
    print("\n==", name)
    for k, v in res[name].items():
        if isinstance(v, dict): print(f"  {k:22s} n={v['n']} rmse={v['rmse']:.3f} mae={v['mae']:.3f} bias={v['bias']:+.3f} tweedie={v['tweedie']:.3f} pearson={v['pearson'] if v['pearson'] is None else round(v['pearson'],3)} spearman={v['spearman'] if v['spearman'] is None else round(v['spearman'],3)}")
        else: print(f"  {k}: [{v[0]:+.3f}, {v[1]:+.3f}]")
print("\nper game:"); [print(" ", g, {k: round(x, 3) for k, x in v.items()}) for g, v in per.items()]
print("\nbiggest mistakes:"); [print(" ", r) for r in res["biggest_mistakes"]]
