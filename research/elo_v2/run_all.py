"""Nested Elo-estimation validation for a move-difficulty scorer (pre-registered in research/LEDGER.md,
EXP-20261206-elo-v2).

    python3 research/elo_v2/run_all.py --scorer v1 --proxy board_gbm

Swap the difficulty model by changing --scorer (e.g. --scorer path/to/new_model.py:expected_loss); everything
scorer-dependent (calibration, per-move expected loss, exposure/relative features, placebo, models, CIs,
breakdowns, figures, multi-game analysis) is recomputed. Outputs go to research/elo_v2/out/<scorer name>/.

Models (nested, same split, same 4 hyperparameter configs, best on VAL MAE):
  K context only | A accuracy+context | B exposure+context | C = A+B | D = C+relative | placebo = D with the
  scorer's per-move expected loss permuted within phase x |eval| x TC strata (exposure and relative features both
  permuted) | placebo_adj = D with only the relative (d_) features permuted (exposure kept real; added after the
  pre-registration) | C' = C with the proxy's exposure | D' = D with the proxy scorer.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, OUT, TC_CATS, RATING_BANDS, band_label, N_WORKERS
import features as FX
import scorers as SC

CONFIGS = [   # tuning budget cut from 4 configs at lr 0.05 to 2 at lr 0.1 because the machine was shared (logged in LEDGER)
    dict(num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0),
    dict(num_leaves=255, min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0),
]
COMPARISONS = [("D", "C"), ("C", "A"), ("D", "placebo"), ("D", "placebo_adj"), ("D", "D'"), ("B", "K"), ("A", "K"),
               ("C", "B"), ("D", "A"), ("D'", "C'"), ("C", "C'"), ("D'", "A"),
               ("D", "D'2"), ("D'2", "C'2"), ("C", "C'2"), ("D'2", "D'"),
               ("D", "D'3"), ("D'3", "D'"), ("D'3", "D'2"), ("D'3", "C'3"), ("C", "C'3")]
LOG = None
MODEL_CACHE_DIR = OUT


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(s + "\n")


# ------------------------------------------------------------------------------------------------ data
UNITS = "elo"


def elo_win(cp):
    return 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)


def load_moves(prefix=""):
    """Move table. With UNITS == 'elo' (default) the per-move Win% loss is recomputed from the stored evals with
    the Elo-logistic Win% used for the D20 complexity labels, so actual and expected loss share units. 'lichess'
    keeps the stored Lichess-formula loss (sensitivity check; residuals then mix units)."""
    M = dict(np.load(CACHE / f"{prefix}moves.npz"))
    G = pd.read_pickle(CACHE / f"{prefix}games.pkl")
    if UNITS == "elo":
        s = np.where(M["color"] == 1, -1.0, 1.0)
        M["loss"] = np.maximum(0.0, elo_win(s * M["cpb"]) - elo_win(s * M["cpa"])).astype(np.float32)
    return M, G


def base(M, Gm, prefix=""):
    cp = CACHE / f"{prefix}base_table_{UNITS}.pkl"
    groups = FX.Groups(M)
    if cp.exists():
        df = pd.read_pickle(cp)
    else:
        t0 = time.time()
        df, _ = FX.base_table(M, Gm)
        df.to_pickle(cp)
        log(f"base table: {len(df):,} records, {df.shape[1]} cols ({time.time() - t0:.0f}s)")
    # records kept (n_moves >= 5, rating known), aligned to groups
    rec = groups.rec_ids
    key = df["g"].values * 2 + df["color"].values
    keep = np.isin(rec, key)
    assert np.array_equal(rec[keep], key)
    return df, groups, keep


def diff_feats(M, groups, keep, e, edges, tag):
    t0 = time.time()
    d = FX.difficulty_table(M, groups, e, edges, keep)
    log(f"  difficulty features [{tag}]: {d.shape[1]} cols ({time.time() - t0:.0f}s)")
    return d


# ------------------------------------------------------------------------------------------------ splits
def game_split(df, seed=2026):
    ng = int(df["g"].max()) + 1
    u = np.random.default_rng(seed).random(ng)[df["g"].values]
    return np.where(u < 0.70, 0, np.where(u < 0.85, 1, 2))


def player_split(df, seed=2026):
    players = pd.unique(pd.concat([df["player"]]))
    u = dict(zip(players, np.random.default_rng(seed).random(len(players))))
    s_rec = np.array([0 if u[p] < 0.70 else (1 if u[p] < 0.85 else 2) for p in df["player"].values])
    # a game is "train-clean" only if every record of it belongs to a train player
    gmax = pd.Series(s_rec).groupby(df["g"].values).max()
    game_all_train = (gmax == 0).reindex(df["g"].values).values
    s = s_rec.copy()
    s[(s_rec == 0) & ~game_all_train] = -1           # drop train records that share a game with val/test players
    return s


# ------------------------------------------------------------------------------------------------ models
def fit_predict(X, y, split, cfgs, seed=0):
    import lightgbm as lgb
    tr, va = split == 0, split == 1
    best = None
    for ci, cfg in cfgs:
        p = dict(objective="regression", metric="l1", learning_rate=0.1, num_threads=N_WORKERS, verbose=-1,
                 seed=seed, deterministic=True, force_col_wise=True, **cfg)
        dtr = lgb.Dataset(X[tr], y[tr], free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], reference=dtr)
        b = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        v = b.best_score["valid_0"]["l1"]
        if best is None or v < best[0]:
            best = (v, ci, b)
    v, ci, b = best
    fit_predict.last_booster = b
    return b.predict(X, num_iteration=b.best_iteration), dict(cfg=ci, val_mae=float(v), rounds=int(b.best_iteration),
                                                              gain=dict(zip(b.feature_name(), b.feature_importance("gain").tolist())))


def metrics(y, p):
    return dict(n=int(len(y)), mae=float(np.abs(p - y).mean()), rmse=float(np.sqrt(((p - y) ** 2).mean())),
                pearson=float(np.corrcoef(p, y)[0, 1]), bias=float((y - p).mean()))


def cluster_boot(y, P, clusters, pairs, n_boot=2000, seed=0):
    """Paired cluster bootstrap. P: dict model -> preds (test). Returns CIs for MAE/RMSE/Pearson differences."""
    pairs = [(a, b) for a, b in pairs if a in P and b in P]
    names = list(P)
    cid = pd.factorize(clusters)[0]; nc = cid.max() + 1
    cnt = np.bincount(cid, minlength=nc).astype(float)
    S = {}
    for m in names:
        e = P[m] - y
        S[m] = dict(ae=np.bincount(cid, np.abs(e), nc), se=np.bincount(cid, e * e, nc), x=np.bincount(cid, P[m], nc),
                    xx=np.bincount(cid, P[m] ** 2, nc), xy=np.bincount(cid, P[m] * y, nc))
    sy, syy = np.bincount(cid, y, nc), np.bincount(cid, y * y, nc)
    rng = np.random.default_rng(seed)
    out = {f"{a}-{b}": dict(mae=[], rmse=[], pearson=[]) for a, b in pairs}
    for s in range(0, n_boot, 100):
        k = min(100, n_boot - s)
        W = np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(k)]).astype(float)
        n = W @ cnt; my = (W @ sy) / n; vy = (W @ syy) / n - my ** 2
        st = {}
        for m in names:
            mx = (W @ S[m]["x"]) / n
            vx = (W @ S[m]["xx"]) / n - mx ** 2
            cxy = (W @ S[m]["xy"]) / n - mx * my
            st[m] = dict(mae=(W @ S[m]["ae"]) / n, rmse=np.sqrt((W @ S[m]["se"]) / n), pearson=cxy / np.sqrt(vx * vy))
        for a, b in pairs:
            for k2 in ("mae", "rmse", "pearson"):
                out[f"{a}-{b}"][k2].append(st[a][k2] - st[b][k2])
    res = {}
    for key, d in out.items():
        a, b = key.split("-", 1)
        res[key] = {}
        for k2, v in d.items():
            v = np.concatenate(v)
            pt = metrics(y, P[a])[k2] - metrics(y, P[b])[k2]
            res[key][k2] = dict(diff=float(pt), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                                p_gt0=float((v > 0).mean()))
    return res


def run_models(df, sets, split, y, cfg_choice=None, label="", save_dir=None):
    """Fit every model; results are cached by a hash of (X, y, split, configs) under <out>/model_cache."""
    import hashlib
    preds, info = {}, {}
    for name, cols in sets.items():
        t0 = time.time()
        X = df[cols].to_numpy(np.float32)
        cfgs = list(enumerate(CONFIGS)) if cfg_choice is None else [(cfg_choice[name], CONFIGS[cfg_choice[name]])]
        h = hashlib.md5()
        for arr in (X, y.astype(np.float64), split.astype(np.int8)):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(json.dumps([cols, cfgs]).encode())
        cdir = (save_dir.parent if save_dir is not None else MODEL_CACHE_DIR) / "model_cache"
        cdir.mkdir(exist_ok=True)
        cf = cdir / f"{label}_{name.replace(chr(39), 'p')}_{h.hexdigest()[:16]}.npz"
        mf = (save_dir / f"{label}_{name.replace(chr(39), 'p')}.txt") if save_dir is not None else None
        if cf.exists():
            z = np.load(cf, allow_pickle=True)
            p, inf = z["p"], json.loads(str(z["info"]))
            if mf is not None and "model" in z.files:
                save_dir.mkdir(exist_ok=True); mf.write_text(str(z["model"]))
            preds[name], info[name] = p, inf
            m = metrics(y[split == 2], p[split == 2])
            log(f"  [{label}] {name:11s} (cached) testMAE={m['mae']:.1f} RMSE={m['rmse']:.1f} r={m['pearson']:.4f}")
            continue
        p, inf = fit_predict(X, y, split, cfgs)
        np.savez(cf, p=p, info=json.dumps(inf), model=fit_predict.last_booster.model_to_string(num_iteration=fit_predict.last_booster.best_iteration))
        preds[name], info[name] = p, inf
        if save_dir is not None:
            save_dir.mkdir(exist_ok=True)
            fit_predict.last_booster.save_model(str(save_dir / f"{label}_{name.replace(chr(39), 'p')}.txt"),
                                                num_iteration=fit_predict.last_booster.best_iteration)
        te = split == 2
        m = metrics(y[te], p[te])
        log(f"  [{label}] {name:11s} feats={len(cols):3d} cfg={inf['cfg']} rounds={inf['rounds']:5d} "
            f"valMAE={inf['val_mae']:.1f} testMAE={m['mae']:.1f} RMSE={m['rmse']:.1f} r={m['pearson']:.4f} ({time.time() - t0:.0f}s)")
    return preds, info


# ------------------------------------------------------------------------------------------------ reports
def breakdown(df_te, y, P, by):
    rows = []
    for key, sub in df_te.groupby(by):
        idx = sub.index.values
        r = dict(group=key, n=len(idx))
        for m, p in P.items():
            r[m] = float(np.abs(p[idx] - y[idx]).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def breakdown_ci(df_te, y, P, by, pairs, n_boot=1000):
    out = {}
    for key, sub in df_te.groupby(by):
        if len(sub) < 500:
            continue
        idx = sub.index.values
        out[str(key)] = cluster_boot(y[idx], {m: p[idx] for m, p in P.items()}, sub["g"].values, pairs, n_boot)
    return out


def disagreement_figure(y, P, clusters, path, pairs=(("A", "D"), ("C", "D")), nbins=20, n_boot=500):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 5), sharey=True)
    data = {}
    cid = pd.factorize(clusters)[0]; nc = cid.max() + 1
    rng = np.random.default_rng(1)
    W = np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(n_boot)]).astype(np.float32)
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        d = P[b] - P[a]
        q = pd.qcut(pd.Series(d).rank(method="first"), nbins, labels=False).values
        xs, rows = [], []
        for k in range(nbins):
            m = q == k
            r = dict(bin=k, n=int(m.sum()), mean_diff=float(d[m].mean()))
            for mod in (a, b):
                res = y[m] - P[mod][m]
                sres = np.bincount(cid[m], res, nc); sc = np.bincount(cid[m], minlength=nc).astype(float)
                bs = (W @ sres) / np.maximum(W @ sc, 1)
                r[mod] = float(res.mean()); r[f"{mod}_lo"], r[f"{mod}_hi"] = (float(x) for x in np.percentile(bs, [2.5, 97.5]))
            rows.append(r)
        t = pd.DataFrame(rows); data[f"{a}_vs_{b}"] = t.to_dict("records")
        for mod, c, off in ((a, "#E07B39", -0.12), (b, "#2B6CB0", 0.12)):
            ax.errorbar(t["bin"] + off, t[mod], yerr=[t[mod] - t[f"{mod}_lo"], t[f"{mod}_hi"] - t[mod]], fmt="o-",
                        color=c, ms=4, capsize=2, lw=1.5, label=f"Model {mod}")
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_xticks(range(0, nbins, 2))
        ax.set_xticklabels([f"{v:+.0f}" for v in t["mean_diff"].values[::2]], rotation=45, fontsize=8)
        ax.set_xlabel(f"Bin of predicted difference ({b} - {a}), mean in rating points")
        ax.set_title(f"Model {a} vs Model {b}: observed - predicted per disagreement bin")
        ax.grid(alpha=0.3); ax.legend()
    np.atleast_1d(axes)[0].set_ylabel("Observed - predicted rating (points)\n> 0: model underpredicts")
    fig.tight_layout(); fig.savefig(path, dpi=150); fig.savefig(path.with_suffix(".pdf")); plt.close(fig)
    return data


# ------------------------------------------------------------------------------------------------ multi-game
def multigame(df_all, sets, min_games=10, n_boot=2000):
    """Aggregate per (player, TC category) unit with >= min_games games; player-hashed split."""
    feat_cols = sorted({c for s in sets.values() for c in s})
    grp = df_all.groupby(["player", "tc_cat"])
    n_games = grp["g"].transform("size")
    sub = df_all[n_games >= min_games]
    agg = sub.groupby(["player", "tc_cat"])[feat_cols + ["elo"]].mean()
    agg["k_n_games"] = sub.groupby(["player", "tc_cat"]).size()
    agg["elo_sd"] = sub.groupby(["player", "tc_cat"])["elo"].std()
    agg = agg.reset_index()
    players = agg["player"].unique()
    u = dict(zip(players, np.random.default_rng(7).random(len(players))))
    split = np.array([0 if u[p] < 0.7 else (1 if u[p] < 0.85 else 2) for p in agg["player"]])
    y = agg["elo"].to_numpy(float)
    msets = {k: v + ["k_n_games"] for k, v in sets.items()}
    return agg, split, y, msets


def assemble(scorer, proxies, prefix="", edges=None, edges_px=None):
    """Feature table for all records + nested feature sets. proxies: list of simple-proxy scorers (first -> C'/D',
    px_ columns; k-th -> C'k/D'k, pxk_ columns). edges / edges_px: difficulty-bin edges (default: quintiles of this
    data's expected loss; the holdout passes the March edges; edges_px is a list aligned with proxies)."""
    proxies = [p for p in (proxies if isinstance(proxies, (list, tuple)) else [proxies]) if p is not None]
    R = {}
    M, Gm = load_moves(prefix)
    df, groups, keep = base(M, Gm, prefix)
    log(f"records: {len(df):,} from {df['g'].nunique():,} games; moves {len(M['g']):,}")
    e = SC.expected_loss_per_move(scorer, M, prefix)
    e_pl = FX.placebo_permute(M, Gm, e, seed=0)
    edges = FX.bin_edges(e) if edges is None else np.asarray(edges)
    R["bin_edges"] = {scorer.name: edges.tolist()}
    R["corr_scorer_proxy_per_move"] = {}
    log(f"bin edges {scorer.name}: {np.round(edges, 3)}")
    e_px, ed_px = [], []
    for k, px in enumerate(proxies):
        ek = SC.expected_loss_per_move(px, M, prefix)
        edk = FX.bin_edges(ek) if edges_px is None else np.asarray(edges_px[k])
        e_px.append(ek); ed_px.append(edk)
        R["bin_edges"][px.name + " (proxy)"] = edk.tolist()
        R["corr_scorer_proxy_per_move"][px.name] = float(np.corrcoef(e, ek)[0, 1])
        log(f"bin edges {px.name}: {np.round(edk, 3)}; per-move r with {scorer.name} = {R['corr_scorer_proxy_per_move'][px.name]:.3f}")

    # per-move calibration on Lichess: mean actual vs mean expected loss by rating band and TC
    loss = M["loss"].astype(float)
    row = np.full(int(Gm["g"].max()) + 1, -1, np.int64); row[Gm["g"].values] = np.arange(len(Gm))
    gr = row[M["g"]]
    rate = np.where(M["color"] == 0, Gm["white_elo"].values[gr], Gm["black_elo"].values[gr])
    tcm = Gm["tc_cat"].values[gr]
    del gr
    cal_rows = []
    for lo, hi in RATING_BANDS:
        for c in range(len(TC_CATS)):
            m = (rate >= lo) & (rate < hi) & (tcm == c)
            if m.sum() > 10000:
                r = dict(band=band_label(lo, hi), tc=TC_CATS[c], moves=int(m.sum()), mean_actual=float(loss[m].mean()),
                         mean_exp=float(e[m].mean()))
                for px, ek in zip(proxies, e_px):
                    r[f"mean_exp_{px.name}"] = float(ek[m].mean())
                cal_rows.append(r)
    R["lichess_actual_vs_expected"] = cal_rows

    D_s = diff_feats(M, groups, keep, e, edges, scorer.name)
    D_pl = diff_feats(M, groups, keep, e_pl, edges, "placebo")
    parts = [df, D_s, D_pl.add_prefix("pl_")]
    pref = ["px_"] + [f"px{k}_" for k in range(2, len(proxies) + 1)]
    for px, ek, edk, pf in zip(proxies, e_px, ed_px, pref):
        parts.append(diff_feats(M, groups, keep, ek, edk, px.name).add_prefix(pf))
    del M, groups
    full = pd.concat(parts, axis=1)
    cs = FX.colsets(df.join(D_s))
    K, A, B, C, D = cs["K"], cs["A"], cs["B"], cs["C"], cs["D"]
    bd = [c for c in D if c.startswith(("b_", "d_"))]
    sets = {"K": K, "A": A, "B": B, "C": C, "D": D,
            "placebo": [("pl_" + c if c in bd else c) for c in D],
            "placebo_adj": [("pl_" + c if c.startswith("d_") else c) for c in D]}
    R["proxy_models"] = {}
    for k, (px, pf) in enumerate(zip(proxies, pref)):
        suf = "" if k == 0 else str(k + 1)
        sets["C'" + suf] = [(pf + c if c.startswith("b_") else c) for c in C]
        sets["D'" + suf] = [(pf + c if c in bd else c) for c in D]
        R["proxy_models"][px.name] = ["C'" + suf, "D'" + suf]
    R["feature_sets"] = {k: v for k, v in sets.items()}
    full["band"] = pd.cut(full["elo"], [b[0] for b in RATING_BANDS] + [RATING_BANDS[-1][1]], right=False,
                          labels=[band_label(*b) for b in RATING_BANDS])
    full["tc_name"] = full["tc_cat"].map(dict(enumerate(TC_CATS)))
    return full, sets, R


# ------------------------------------------------------------------------------------------------ main
def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="v1", help="difficulty scorer spec (see scorers.py)")
    ap.add_argument("--proxy", default="board_gbm", help="simple-proxy scorer spec(s) for D', comma-separated ('none' to skip)")
    ap.add_argument("--prefix", default="", help="cache prefix (for subsets built with build_moves.py --out-prefix)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--skip-player-split", action="store_true")
    ap.add_argument("--skip-multigame", action="store_true")
    ap.add_argument("--units", choices=["elo", "lichess"], default="elo",
                    help="Win% formula for actual Lichess losses (elo = same units as the D20 labels)")
    ap.add_argument("--lichess-feats", default=None, help="fleet feats_v3 matrix for the March positions (featstore.py)")
    a = ap.parse_args()
    global UNITS, MODEL_CACHE_DIR
    UNITS = a.units
    SC.FeatureGBM.lichess_feats = a.lichess_feats

    scorer = SC.get_scorer(a.scorer)
    proxies = [] if a.proxy == "none" else [SC.get_scorer(x) for x in a.proxy.split(",")]
    out = OUT / (a.prefix + scorer.name + ("" if UNITS == "elo" else "_lichessunits")); out.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE_DIR = out
    LOG = out / "run.log"
    log(f"=== run {time.strftime('%Y-%m-%d %H:%M')} scorer={scorer.name} proxy={a.proxy} prefix={a.prefix!r}")
    R = dict(scorer=scorer.name, proxy=",".join(p.name for p in proxies) or None, configs=CONFIGS, units=UNITS, prefix=a.prefix, n_boot=a.boot)
    R["cx_test_check"] = {s.name: s.cx_test_check() for s in [scorer] + proxies}
    log("complexity TEST check:", json.dumps(R["cx_test_check"]))

    full, sets, extra = assemble(scorer, proxies, a.prefix)
    R.update(extra)
    y = full["elo"].to_numpy(float)

    # ---------------- game-grouped split (primary)
    split = game_split(full)
    log(f"game split: train {np.sum(split == 0):,} val {np.sum(split == 1):,} test {np.sum(split == 2):,} records")
    P, info = run_models(full, sets, split, y, label="game", save_dir=out / "models")
    te = split == 2
    yt = y[te]; Pt = {m: p[te] for m, p in P.items()}
    tdf = full[te].reset_index(drop=True)
    R["game_split"] = dict(n=dict(train=int((split == 0).sum()), val=int((split == 1).sum()), test=int(te.sum()),
                                  test_games=int(tdf["g"].nunique())),
                           metrics={m: metrics(yt, p) for m, p in Pt.items()}, info=info,
                           boot=cluster_boot(yt, Pt, tdf["g"].values, COMPARISONS, a.boot))
    R["game_split"]["by_tc"] = breakdown(tdf, yt, Pt, "tc_name").to_dict("records")
    R["game_split"]["by_band"] = breakdown(tdf, yt, Pt, "band").to_dict("records")
    R["game_split"]["by_tc_ci"] = breakdown_ci(tdf, yt, Pt, "tc_name", [("D", "C"), ("D", "A"), ("C", "A"), ("D", "placebo"), ("D", "D'"), ("D", "D'2")])
    R["game_split"]["by_band_ci"] = breakdown_ci(tdf, yt, Pt, "band", [("D", "C"), ("D", "A"), ("C", "A"), ("D", "placebo"), ("D", "D'"), ("D", "D'2")])
    R["game_split"]["disagreement"] = disagreement_figure(yt, Pt, tdf["g"].values, out / "disagreement_game_split.png",
                                                          pairs=(("A", "D"), ("C", "D")))
    np.savez(out / "preds_game_split.npz", y=yt, g=tdf["g"].values, color=tdf["color"].values, **{m.replace("'", "p"): p for m, p in Pt.items()})
    json.dump(R, open(out / "results.json", "w"), indent=1, default=str)
    chosen = {m: info[m]["cfg"] for m in sets}

    # ---------------- player-grouped split (sensitivity; configs fixed to the game-split choice)
    if not a.skip_player_split:
        ps = player_split(full)
        log(f"player split: train {np.sum(ps == 0):,} val {np.sum(ps == 1):,} test {np.sum(ps == 2):,} dropped {np.sum(ps == -1):,}")
        P2, info2 = run_models(full, sets, ps, y, cfg_choice=chosen, label="player")
        te2 = ps == 2
        t2 = full[te2].reset_index(drop=True); y2 = y[te2]; P2t = {m: p[te2] for m, p in P2.items()}
        R["player_split"] = dict(n=dict(train=int((ps == 0).sum()), val=int((ps == 1).sum()), test=int(te2.sum()),
                                        test_players=int(t2["player"].nunique())),
                                 metrics={m: metrics(y2, p) for m, p in P2t.items()}, info=info2,
                                 boot_players=cluster_boot(y2, P2t, t2["player"].values, COMPARISONS, a.boot),
                                 boot_games=cluster_boot(y2, P2t, t2["g"].values, COMPARISONS, a.boot))
        R["player_split"]["by_tc"] = breakdown(t2, y2, P2t, "tc_name").to_dict("records")
        json.dump(R, open(out / "results.json", "w"), indent=1, default=str)

    # ---------------- multi-game aggregation
    if not a.skip_multigame:
        agg, msplit, my, msets = multigame(full, sets)
        log(f"multi-game units (player x TC, >=10 games): {len(agg):,}; train {np.sum(msplit == 0):,} val {np.sum(msplit == 1):,} test {np.sum(msplit == 2):,}")
    if not a.skip_multigame and np.sum(msplit == 2) < 100:
        log("  too few multi-game units; skipped")
        a.skip_multigame = True
    if not a.skip_multigame:
        P3, info3 = run_models(agg, msets, msplit, my, label="multi")
        te3 = msplit == 2; y3 = my[te3]; P3t = {m: p[te3] for m, p in P3.items()}
        a3 = agg[te3].reset_index(drop=True)
        R["multigame"] = dict(n=dict(units=len(agg), train=int((msplit == 0).sum()), val=int((msplit == 1).sum()), test=int(te3.sum())),
                              median_games=float(agg["k_n_games"].median()), within_unit_rating_sd=float(agg["elo_sd"].median()),
                              metrics={m: metrics(y3, p) for m, p in P3t.items()}, info=info3,
                              boot=cluster_boot(y3, P3t, a3["player"].values, COMPARISONS, a.boot))
        a3["tc_name"] = a3["tc_cat"].map(dict(enumerate(TC_CATS)))
        R["multigame"]["by_tc"] = breakdown(a3.assign(g=np.arange(len(a3))), y3, P3t, "tc_name").to_dict("records")
        json.dump(R, open(out / "results.json", "w"), indent=1, default=str)

    import report
    report.write(out)
    log(f"=== done {time.strftime('%H:%M')} -> {out}")


if __name__ == "__main__":
    main()
