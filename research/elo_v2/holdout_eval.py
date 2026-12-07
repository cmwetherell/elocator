"""Evaluate the March-trained game-split models on a later-month temporal holdout.

    python3 research/elo_v2/holdout_eval.py --scorer v1 --proxy board_gbm --prefix oct_

Needs: cache/<prefix>moves.npz etc. (build_moves.py --raw <holdout raw> --out-prefix <prefix>) and a finished
run_all.py run for the same scorer (models in out/<scorer>/models/, March bin edges in results.json).
Difficulty bins use the March edges so every feature means the same thing as in training.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT
import run_all as RA
import scorers as SC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="v1"); ap.add_argument("--proxy", default="board_gbm")
    ap.add_argument("--prefix", default="oct_"); ap.add_argument("--run", default=None, help="out/<run> holding models (default: scorer name)"); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--units", choices=["elo", "lichess"], default="elo")
    a = ap.parse_args()
    RA.UNITS = a.units
    scorer = SC.get_scorer(a.scorer)
    proxies = [] if a.proxy == "none" else [SC.get_scorer(x) for x in a.proxy.split(",")]
    out = OUT / (a.run or (scorer.name + ("" if a.units == "elo" else "_lichessunits")))
    RA.MODEL_CACHE_DIR = out
    RA.LOG = out / "run.log"
    R0 = json.load(open(out / "results.json"))
    edges = R0["bin_edges"][scorer.name]
    edges_px = [R0["bin_edges"][p.name + " (proxy)"] for p in proxies]
    RA.log(f"=== holdout {a.prefix} scorer={scorer.name} proxy={a.proxy}")
    full, sets, extra = RA.assemble(scorer, proxies, a.prefix, edges, edges_px)
    y = full["elo"].to_numpy(float)
    P = {}
    for m, cols in R0["feature_sets"].items():
        if not set(cols) <= set(full.columns):
            continue
        b = lgb.Booster(model_file=str(out / "models" / f"game_{m.replace(chr(39), 'p')}.txt"))
        P[m] = b.predict(full[cols].to_numpy(np.float32))
    R = dict(prefix=a.prefix, n=dict(records=len(full), games=int(full["g"].nunique())),
             metrics={m: RA.metrics(y, p) for m, p in P.items()},
             boot=RA.cluster_boot(y, P, full["g"].values, RA.COMPARISONS, a.boot),
             by_tc=RA.breakdown(full.reset_index(drop=True), y, P, "tc_name").to_dict("records"),
             by_band=RA.breakdown(full.reset_index(drop=True), y, P, "band").to_dict("records"),
             lichess_actual_vs_expected=extra["lichess_actual_vs_expected"])
    R["disagreement"] = RA.disagreement_figure(y, P, full["g"].values, out / f"disagreement_holdout_{a.prefix.strip('_')}.png")
    json.dump(R, open(out / f"holdout_{a.prefix.strip('_')}.json", "w"), indent=1, default=str)
    for m, x in R["metrics"].items():
        RA.log(f"  [holdout] {m:12s} MAE={x['mae']:.1f} RMSE={x['rmse']:.1f} r={x['pearson']:.4f} bias={x['bias']:+.1f}")
    for k, d in R["boot"].items():
        RA.log(f"  [holdout] {k:14s} dMAE={d['mae']['diff']:+.1f} [{d['mae']['lo']:+.1f}, {d['mae']['hi']:+.1f}]")


if __name__ == "__main__":
    main()
