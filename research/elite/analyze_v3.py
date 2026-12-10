"""Elite games, every move: 2026 Candidates (Open + Women's; losses from Lichess broadcast evals) and WCC 2026 games 1-10
(Stockfish 19 depth 20). Compares the final model (v4_expected, final_ctl), the search model before the move-number control
(v3_expected, final_sf), the same pipeline without search inputs (v2_expected), the
original model (v1, isotonic map fitted on split_v2 VAL) and a constant (training mean). Rescaled = predictions times one
factor fitted on the other games (leave one game out). CIs: 1,000 game-bootstrap resamples. Writes research/elite/elite_v3.json."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.isotonic import IsotonicRegression
ROOT = Path(__file__).resolve().parents[2]
z = np.load(ROOT / "research/harness/split_v2.npz"); tr, va, yy = z["train"], z["val"], z["y"]
iso1 = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(np.load(ROOT / "research/harness/preds/v1_deployed.npz")["val"], yy[va])
const_v = float(np.average(yy[tr], weights=z["w"][tr])) if "w" in z.files else float(yy[tr].mean())


def load(name):
    if name == "candidates":
        P = [json.loads(l) for l in open(ROOT / "research/candidates/positions.jsonl")]; S = np.load(ROOT / "research/candidates/scores.npz")
        y = np.array([p["loss"] for p in P]); g = np.array([p["game"] for p in P]); sec = np.array([p["section"] for p in P])
    else:
        P = [json.loads(l) for l in open(ROOT / "research/wcc/wcc_labels.jsonl")]; S = np.load(ROOT / "research/wcc/wcc_scores.npz")
        y = np.array([p["loss"] for p in P]); g = np.array([str(p["game"]) for p in P]); sec = np.array(["WCC"] * len(P))
    pred = {"orig": iso1.predict(S["v1_raw"]), "nos": S["v2_expected"].astype(float), "sf": S["v3_expected"].astype(float), "final": S["v4_expected"].astype(float),
            "const": np.full(len(y), const_v)}
    return y, g, sec, pred


def rescaled(p, y, g):
    out = np.empty_like(p)
    for gg in np.unique(g):
        o = g != gg; out[g == gg] = p[g == gg] * (p[o] @ y[o]) / (p[o] @ p[o])
    return out


def metrics(p, y):
    e = p - y; d = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(e).mean()), bias=float(e.mean()))
    if np.std(p) > 0: d.update(spearman=float(spearmanr(p, y)[0]), pearson=float(pearsonr(p, y)[0]))
    return d


res = {}
for name in ("candidates", "wcc"):
    y, g, sec, pred = load(name)
    r = {"n": int(len(y)), "games": int(len(np.unique(g))), "mean_loss": float(y.mean())}
    for k, p in pred.items():
        r[k] = metrics(p, y)
        if k != "const": r[k]["rescaled_rmse"] = metrics(rescaled(p, y, g), y)["rmse"]; r[k]["rescaled_mae"] = metrics(rescaled(p, y, g), y)["mae"]
    for s in np.unique(sec):
        m = sec == s
        if s != "WCC": r[f"section_{s}"] = {k: float(spearmanr(pred[k][m], y[m])[0]) for k in ("orig", "nos", "sf", "final")}
    G = np.unique(g); gi = {x: np.where(g == x)[0] for x in G}; rng = np.random.default_rng(0); bs = {f"{a}-{b}": [] for a, b in (("final", "orig"), ("final", "nos"), ("final", "sf"))}
    for _ in range(1000):
        ix = np.concatenate([gi[x] for x in rng.choice(G, len(G))])
        for a, b in (("final", "orig"), ("final", "nos"), ("final", "sf")):
            ma, mb = metrics(pred[a][ix], y[ix]), metrics(pred[b][ix], y[ix])
            bs[f"{a}-{b}"].append([ma["spearman"] - mb["spearman"], ma["pearson"] - mb["pearson"], ma["rmse"] - mb["rmse"]])
    r["ci"] = {k: {m: [float(np.percentile(np.array(v)[:, j], 2.5)), float(np.percentile(np.array(v)[:, j], 97.5))] for j, m in enumerate(("spearman", "pearson", "rmse"))} for k, v in bs.items()}
    q = np.minimum((np.argsort(np.argsort(pred["final"], kind="stable")) * 10) // len(y), 9)
    r["final_deciles"] = [float(y[q == d].mean()) for d in range(10)]
    res[name] = r
json.dump(res, open(Path(__file__).parent / "elite_v3.json", "w"), indent=1)
for name, r in res.items():
    print(name, r["n"], "moves; mean loss", round(r["mean_loss"], 3))
    for k in ("const", "orig", "nos", "sf", "final"): print("  ", k, {a: round(b, 3) for a, b in r[k].items()})
    print("   CI", r["ci"]); print("   sections", {k: v for k, v in r.items() if k.startswith("section")}); print("   final deciles", np.round(r["final_deciles"], 2))
