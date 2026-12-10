"""Build the serving artifacts in src/elocator/api/model/v2/ from the research outputs. Nothing is retrained.

    ELOCATOR_GBMS=<gbm run>,<gbm run> ELOCATOR_NN=<nn ensemble dir> ELOCATOR_BLEND=<blend preds> ELOCATOR_SPLIT=v2 \
        research/maia2/.venv/bin/python src/elocator/v2/build_artifacts.py

The served files have fixed names (gbm_1.txt.gz, gbm_2.txt.gz, nn_ensemble/, blend.json, ...); MANIFEST.json records which research run
each came from. Defaults are the current production model.

Needs scikit-learn (isotonic fit) and the research tree (research/, data/), so it is a maintenance script: the API
never imports it. Steps:
  1. copy the LightGBM boosters (gzipped, as gbm_1.txt.gz, gbm_2.txt.gz, ...) and their 127 column names (feats_v3 then Maia-2, `m2_` prefix);
  2. copy the 13-member NN ensemble (as nn_ensemble/; state dicts, training args, feats42 normalization);
  3. Maia-2 rapid weights: from the published rapid_model.pt (sha256 pinned by maia2 0.11.0) keep only the model
     state dict (no optimizer state), strip the DataParallel `module.` prefix and drop the unused side-info head fc_2;
     values are unchanged (float32). Plus the 32-component PCA (mu, W) of the 1024-d Elo-2000 embedding;
  4. blend: the ledger notes give rounded numbers, so the ridge (alpha 1.0) is refit on VAL exactly as described
     (target log1p(y), inputs val-standardized log1p of the two predictions clipped at 0); the result must reproduce
     research/harness/preds/final_reg1_x_nnens13.npz to 1e-6;
  5. calibration: IsotonicRegression(out_of_bounds="clip", y_min=0.05) fit on VAL (blend val pred -> val labels),
     as research/harness/harness.py does; thresholds stored for np.interp;
  6. percentiles: 1,000 quantiles (probabilities (k+0.5)/1000, inverted-CDF so ties keep their exact value) of the
     calibrated expected loss over the VAL positions;
  7. MANIFEST.json with sha256s, sizes and provenance.
"""
import hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R = ROOT / "research"
OUT = HERE.parent / "api" / "model" / "v2"
HP = R / "harness" / "preds"
import os
GBMS = os.environ.get("ELOCATOR_GBMS", "sf_final_s0,sf_final_s1").split(",")  # served as gbm_1.txt, gbm_2.txt, ...
GBM_DIR = Path(os.environ.get("ELOCATOR_GBM_DIR", str(R / "sfd10")))  # <run>.txt + <run>.cols.json (Stockfish columns after the 127)
NN = os.environ.get("ELOCATOR_NN", "")  # "" = no NN member (EXP-20261208-final-sf dropped nn3_ens13)
BLEND = os.environ.get("ELOCATOR_BLEND", "final_sf")
SPLIT = {"v1": "split_v1.npz", "v2": "split_v2.npz"}[os.environ.get("ELOCATOR_SPLIT", "v2")]
LEDGER = ["EXP-20261206-gbm-v3", "EXP-20261206-maia2", "EXP-20261206-nn-search", "EXP-20261207-sf19-relabel", "EXP-20261207-sfd10",
          "EXP-20261208-nn-sf", "EXP-20261208-final-sf", "EXP-20261208-control", "EXP-20261209-control-prod"]
GBM_LEDGER = os.environ.get("ELOCATOR_GBM_LEDGER", "EXP-20261209-control-prod")
TRAINING = os.environ.get("ELOCATOR_TRAINING", "GBMs distilled from move-number teachers (2-fold cross-fit; move number kept for opening-theory "
                          "positions reached in >= 5 games, scrambled otherwise; research/control/prod.py); the served GBMs never see the move number")
MAIA_SRC = R / "maia2" / "models" / "rapid_model.pt"
MAIA_SHA = "65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997"  # pinned in maia2 0.11.0 model.py
MAIA_URL = "https://drive.google.com/uc?id=1gbC1-c7c0EQOPPAVpGWubezeEW8grVwc"
NQ = 1000


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sys.path.insert(0, str(HERE.parents[1]))
    from elocator.v2 import feats_v3, maia2_features, sf_features
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import Ridge

    OUT.mkdir(parents=True, exist_ok=True)
    prov = {}

    # 1. GBM
    for q in [OUT / "gbm_v3m_reg1.txt", OUT / "nn_ens13", OUT / "gbm.txt", *OUT.glob("gbm_*.txt"), *OUT.glob("gbm_*.txt.gz")]:  # earlier layouts
        if q.is_dir(): shutil.rmtree(q)
        elif q.exists(): q.unlink()
    gnames = [f"gbm_{i + 1}" for i in range(len(GBMS))]
    import gzip
    for gn, src in zip(gnames, GBMS):  # gzipped: the long GBM's text model is over GitHub's 100 MB file limit
        with open(GBM_DIR / f"{src}.txt", "rb") as fi, gzip.GzipFile(OUT / f"{gn}.txt.gz", "wb", mtime=0) as fo:
            shutil.copyfileobj(fi, fo)
    names = json.load(open(R / "gbm_search/out/feats_v3m.names.json"))
    assert names == feats_v3.NAMES + [f"m2_{n}" for n in maia2_features.NAMES], "column order mismatch"
    sf_cols = [json.load(open(GBM_DIR / f"{src}.cols.json")) for src in GBMS]
    assert all(c == sf_cols[0] for c in sf_cols) and all(c in sf_features.NAMES for c in sf_cols[0]), sf_cols
    names = names + sf_cols[0]
    json.dump(names, open(OUT / "gbm_feature_names.json", "w"))
    for gn, src in zip(gnames, GBMS):
        prov[f"{gn}.txt.gz"] = dict(ledger=GBM_LEDGER, source=str((GBM_DIR / f"{src}.txt").relative_to(ROOT)),
                                 what=f"LightGBM Tweedie (p=1.5) booster; {len(names)} columns; predict() returns the expected Win% loss")
    prov["gbm_feature_names.json"] = dict(ledger=GBM_LEDGER, source="feats_v3m.names.json + <gbm>.cols.json",
                                          what="GBM column order: feats_v3 (74), Maia-2 (53, prefixed m2_), Stockfish (sf_features.NAMES subset)")

    # 2. NN ensemble
    nd = OUT / "nn_ensemble"
    if nd.exists():
        shutil.rmtree(nd)
    if NN:
        shutil.copytree(R / f"nn_search/model/{NN}", nd)
    for p in (sorted(nd.iterdir()) if NN else []):
        prov[f"nn_ensemble/{p.name}"] = dict(ledger=LEDGER[2], source=f"research/nn_search/model/{NN}/{p.name}",
                                          what="NN ensemble member (EMA state dict / training args) or feats42 train mean/sd")

    # 3. Maia-2 weights + PCA
    assert sha256(MAIA_SRC) == MAIA_SHA, "rapid_model.pt does not match the sha256 pinned by maia2 0.11.0"
    ck = torch.load(MAIA_SRC, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()}
    sd = {k: v.contiguous() for k, v in sd.items() if not k.startswith("fc_2.")}
    m = maia2_features.MAIA2Model(len(maia2_features.ALL_MOVES), maia2_features.ELO_DICT)
    m.load_state_dict(sd, strict=True)
    torch.save(sd, OUT / "maia2_rapid_weights.pt")
    prov["maia2_rapid_weights.pt"] = dict(
        ledger="EXP-20261206-maia2", source=f"maia2 0.11.0 rapid_model.pt ({MAIA_URL})", source_sha256=MAIA_SHA,
        license="MIT, Copyright (c) 2024 CSSLab (LICENSE_maia2.txt)",
        what="Maia-2 rapid model state dict only (optimizer state removed, `module.` prefix stripped, unused fc_2 "
             "side-info head dropped); float32 values unchanged")
    z = np.load(R / "maia2/out/pca.npz")
    np.savez(OUT / "maia2_pca.npz", mu=z["mu"], W=z["W"], explained=z["explained"])
    prov["maia2_pca.npz"] = dict(ledger="EXP-20261206-maia2", source="research/maia2/out/pca.npz (mu, W, explained)",
                                 what="PCA (32 comps) of the 1024-d Elo-2000 penultimate layer, fit on 40,000 train positions")

    # 4. blend
    s = np.load(R / "harness" / SPLIT); va, te, y = s["val"], s["test"], s["y"]
    P = [np.load(HP / f"{k}.npz") for k in GBMS + ([NN] if NN else [])]; f = np.load(HP / f"{BLEND}.npz")
    L = lambda p: np.log1p(np.clip(np.asarray(p, float), 0, None))
    Lv = np.column_stack([L(p["val"]) for p in P]); Lt = np.column_stack([L(p["test"]) for p in P])
    mu, sdv = Lv.mean(0), Lv.std(0)
    r = Ridge(alpha=1.0).fit((Lv - mu) / sdv, np.log1p(y[va]))
    coef, b0 = r.coef_, float(r.intercept_)
    rec = lambda Lx: np.expm1(b0 + ((Lx - mu) / sdv) @ coef)
    dv, dt = np.abs(rec(Lv) - f["val"]).max(), np.abs(rec(Lt) - f["test"]).max()
    assert dv < 1e-6 and dt < 1e-6, (dv, dt)
    blend = dict(members=gnames + (["nn_ensemble"] if NN else []), research_members=GBMS + ([NN] if NN else []), coef=coef.tolist(), intercept=b0, mu=mu.tolist(), sd=sdv.tolist(),
                 formula="pred = expm1(intercept + sum_i coef_i * (log1p(max(p_i, 0)) - mu_i) / sd_i)",
                 check=dict(max_abs_diff_val=float(dv), max_abs_diff_test=float(dt), reference=f"research/harness/preds/{BLEND}.npz"))
    json.dump(blend, open(OUT / "blend.json", "w"), indent=1)
    prov["blend.json"] = dict(ledger=f"research/harness/blend.py (results.jsonl row {BLEND})",
                              what="ridge(1.0) on log1p(y), refit on VAL to full precision (ledger notes are rounded)")

    # 5. calibration (exactly harness.unit_metrics)
    pv, pt = f["val"].astype(float), f["test"].astype(float)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.05).fit(pv, y[va])
    xt, yt = iso.X_thresholds_.astype(float), iso.y_thresholds_.astype(float)
    assert np.abs(np.interp(pt, xt, yt) - iso.predict(pt)).max() < 1e-12
    json.dump(dict(x=xt.tolist(), y=yt.tolist(), units="Win% points (0-100 scale)",
                   what="IsotonicRegression(out_of_bounds='clip', y_min=0.05) fit on VAL: blend pred -> mean label; apply "
                        "with np.interp(pred, x, y)"), open(OUT / "calibration.json", "w"))
    prov["calibration.json"] = dict(ledger="harness.unit_metrics", what=f"{len(xt)} isotonic thresholds")

    # 6. percentiles
    cal_v = np.interp(pv, xt, yt)
    probs = (np.arange(NQ) + 0.5) / NQ
    q = np.quantile(cal_v, probs, method="inverted_cdf")
    json.dump(dict(quantiles=q.tolist(), probs="(k+0.5)/1000, k=0..999", n_val=int(len(cal_v)),
                   what="quantiles of the calibrated expected loss over VAL; percentile = ceil((#q<x + #q<=x)/20), "
                        "clipped to 1..100 (ties get the midpoint)"), open(OUT / "percentiles.json", "w"))
    prov["percentiles.json"] = dict(ledger="this build", what="1,000 VAL quantiles of expected_loss")

    # license
    shutil.copy2(R / "maia2/license/LICENSE_maia2_github_main", OUT / "LICENSE_maia2.txt")
    shutil.copy2(R / "maia2/license/README_license_section_fetched_2026-12-06.md", OUT / "maia2_README_license_section.md")
    prov["LICENSE_maia2.txt"] = dict(what="Maia-2 MIT license (github.com/CSSLab/maia2 main), kept with the redistributed weights")
    prov["maia2_README_license_section.md"] = dict(what="Maia-2 README license section, fetched 2026-12-06")

    # 7. manifest
    metrics = None
    for line in open(R / "harness/results.jsonl"):
        row = json.loads(line)
        if row["name"] == BLEND and row.get("split", "split_v1") == Path(SPLIT).stem:
            metrics = row
    files = {}
    for p in sorted(x for x in OUT.rglob("*") if x.is_file() and x.name != "MANIFEST.json"):
        rel = p.relative_to(OUT).as_posix()
        files[rel] = dict(sha256=sha256(p), bytes=p.stat().st_size, **prov.get(rel, {}))
    manifest = dict(
        model="elocator-v3", built=time.strftime("%Y-%m-%d %H:%M %Z"), blend_name=BLEND, research_runs=dict(gbms=GBMS, nn=NN or None, blend=BLEND),
        target="expected Win% loss of the move a strong human (OTB 2000+) plays, from the position alone; "
               "label Win% = 50 + 50*(2/(1+10^(-cp/400)) - 1), Stockfish 19, depth 20 / 10 s cap",
        ledger_ids=LEDGER,
        stockfish=dict(version=sf_features.VERSION, threads=1, hash_mb=sf_features.HASH_MB, multipv=sf_features.MULTIPV,
                       depth=sf_features.MAX_DEPTH, depths_used=list(sf_features.DEPTHS), clear_hash="ucinewgame before every position",
                       static_eval="`eval` command (NNUE, no search)", install="Dockerfile (official sf_19 release binary)"),
        pipeline=[f"feats_v3 (74 board features) + Maia-2 rapid features (53) + Stockfish search features ({len(sf_cols[0])} of 31) "
                  f"-> LightGBMs {GBMS} (trees chosen by val Spearman)", *([f"training: {TRAINING}"] if TRAINING else []),
                  *([f"13-member ResNet ensemble ({NN}, geometric mean)"] if NN else []),
                  "ridge blend on log1p scale (blend.json)", "isotonic calibration to Win% points (calibration.json)",
                  "difficulty_percentile 1-100 against VAL (percentiles.json)"],
        board_only="FEN normalized to its first 4 fields + ' 0 1'; move counters never read",
        data=dict(source="data/eval_d20_t10s/train_dedup_final.jsonl + research/fleet/staging/sf19v2_fens.txt (aug_sf19_full idx) "
                         "+ research/fleet/staging/open_fens.txt; see research/harness/build_split_v2.py",
                  split=f"research/harness/{SPLIT}", n_train=int(len(s["train"])), n_val=int(len(va)), n_test=int(len(te))),
        harness_test_metrics=metrics, files=files)
    json.dump(manifest, open(OUT / "MANIFEST.json", "w"), indent=1)
    total = sum(v["bytes"] for v in files.values())
    print(f"wrote {len(files)} files, {total/1e6:.1f} MB to {OUT}; blend check val {dv:.2e} test {dt:.2e}; "
          f"{len(xt)} isotonic thresholds")


if __name__ == "__main__":
    main()
