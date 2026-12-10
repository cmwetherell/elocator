"""Pluggable move-difficulty scorers -> expected Win% loss.

A scorer supplies a *difficulty index* for FENs (any monotone scale, larger = harder). The pipeline turns it
into expected Win% loss with an isotonic map (increasing, >= 0) fitted on the complexity model's VAL split
(`research/harness/split_v1.npz`, D20 labels from 2000+ OTB play). So:

    expected_loss = get_scorer(spec).expected_loss      # fens -> np.array of expected Win% loss

Scorer specs (`--scorer` / `--proxy` in run_all.py):
    v1                     deployed April 2026 ensemble (raw min-max ensemble score)
    board_gbm              LightGBM Tweedie(1.5) on feats_v2 minus fullmove, trained on split_v1 TRAIN
    gbm:path/to/model.txt  any saved LightGBM model over feats_v2/feats_v3 columns, matched by feature name (fast:
                           reuses the cached complexity matrices and the fleet Lichess feats_v3 matrix; featstore.py)
    path/to/file.py:func   any function func(list_of_fens) -> np.array (index or Win% loss)
    package.module:func    same, importable module

Fast paths (used automatically, results identical up to float rounding): v1 reads the `ensemble` field already
stored with the Lichess moves and the harness's saved val predictions; feature-based scorers read cached board
features (featstore.py).

Units: the D20 labels use the Elo-logistic Win% (50 + 50*(2/(1+10^(-cp/400)) - 1)), so expected loss is in
those units; run_all.py recomputes Lichess losses in the same units (--units elo, default).
"""
import importlib, importlib.util, json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, CACHE, CX_SRC, CX_SPLIT, FEATS_V2, N_WORKERS

FV2_DIR = ROOT / "research/revision_2026-12"


def cx_split():
    z = np.load(CX_SPLIT)
    return z["train"], z["val"], z["test"], z["y"]


def cx_fens(idx=None):
    fens = [json.loads(l)["fen"] for l in open(CX_SRC)]
    return fens if idx is None else [fens[i] for i in idx]


class Scorer:
    name = "base"

    def raw(self, fens):
        raise NotImplementedError

    # --- overridable fast paths -------------------------------------------------------------------------
    def raw_cx(self, idx):
        """Raw index for complexity-data rows `idx` (default: score their FENs)."""
        return np.asarray(self.raw(cx_fens(idx)), float)

    def raw_lichess(self, fens_path, moves, prefix=""):
        """Raw index for every distinct Lichess position in fens.txt (cached per scorer)."""
        cp = CACHE / f"{prefix}raw_{self.name}.npy"
        if cp.exists():
            return np.load(cp)
        fens = open(fens_path).read().splitlines()
        out = []
        for s in range(0, len(fens), 200_000):
            out.append(np.asarray(self.raw(fens[s:s + 200_000]), np.float32))
            print(f"    [{self.name}] scored {min(s + 200_000, len(fens)):,}/{len(fens):,}", flush=True)
        r = np.concatenate(out); np.save(cp, r)
        return r

    # --- calibration ---------------------------------------------------------------------------------------
    def calibrator(self):
        if getattr(self, "_iso", None) is None:
            from sklearn.isotonic import IsotonicRegression
            _, va, _, y = cx_split()
            cp = CACHE / f"cxval_raw_{self.name}.npy"
            if cp.exists():
                rv = np.load(cp)
            else:
                rv = self.raw_cx(va); np.save(cp, rv)
            self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0, increasing=True).fit(rv, y[va])
            # held-out check on the complexity TEST split (reported, never used for fitting)
        return self._iso

    def expected_loss(self, fens):
        return self.calibrator().predict(np.asarray(self.raw(fens), float))

    def cx_test_check(self):
        """Spearman/Pearson/MAE of calibrated expected loss on the complexity TEST split."""
        from scipy.stats import spearmanr
        _, _, te, y = cx_split()
        cp = CACHE / f"cxtest_raw_{self.name}.npy"
        if cp.exists():
            rt = np.load(cp)
        else:
            rt = self.raw_cx(te); np.save(cp, rt)
        mu = self.calibrator().predict(rt)
        return dict(spearman=float(spearmanr(rt, y[te])[0]), pearson=float(np.corrcoef(mu, y[te])[0, 1]),
                    mae=float(np.abs(mu - y[te]).mean()), mean_pred=float(mu.mean()), mean_obs=float(y[te].mean()))


# ------------------------------------------------------------------------------------------------------------
class V1(Scorer):
    """Deployed April 2026 ensemble: mean of min-max normalized CNN-SD, Attn-CNN and MLP outputs."""
    name = "v1"

    def raw(self, fens):
        sys.path.insert(0, str(ROOT / "src/elocator"))
        import lichess_gather as lg
        cnn_sd, attn, mlp, cal, dev = lg.load_ensemble()
        res = lg.batch_ensemble_predict(list(fens), cnn_sd, attn, mlp, cal, dev, batch_size=1024)
        return np.array([r["ensemble"] for r in res], float)

    def raw_cx(self, idx):
        _, va, te, _ = cx_split()
        z = np.load(ROOT / "research/harness/preds/v1_deployed.npz")
        for split, arr in ((va, z["val"]), (te, z["test"])):
            if len(idx) == len(split) and np.array_equal(idx, split):
                return arr.astype(float)
        return super().raw_cx(idx)

    def raw_lichess(self, fens_path, moves, prefix=""):
        # the `ensemble` field stored with each move (computed by lichess_gather.py with these same models)
        r = np.full(int(moves["pos"].max()) + 1, np.nan, np.float32)
        r[moves["pos"][::-1]] = moves["ens"][::-1]  # first occurrence wins
        if np.isnan(r).any():
            raise ValueError("missing stored ensemble scores; rescore with V1.raw")
        return r


# ------------------------------------------------------------------------------------------------------------
class Final(Scorer):
    """The final model without search inputs (board + Maia-2 features; deployed 2026-12-07, spec "final_bo"; its caches keep
    the name "final"). Lichess positions were scored on the fleet with src/elocator/v2 (job lichess-final2: March fens.txt
    rows first, then oct_fens.txt); the raw index is the uncalibrated ridge blend, and the calibration is refitted here on
    the split_v2 VAL Stockfish 19 labels (the same isotonic fit the deployed model uses)."""
    name = "final"
    N_MARCH = 23_065_827
    RAW, PREDS = "raw_final_blend_all.npy", "ridge_final2"

    def raw_lichess(self, fens_path, moves, prefix=""):
        r = np.load(CACHE / self.RAW)
        r = r[:self.N_MARCH] if prefix == "" else r[self.N_MARCH:]
        assert len(r) == int(moves["pos"].max()) + 1 and not np.isnan(r).any(), "fleet scores missing or misaligned"
        return r

    def raw_cx(self, idx):
        z = np.load(ROOT / "research/harness/split_v2.npz"); p = np.load(ROOT / f"research/harness/preds/{self.PREDS}.npz")
        for split, arr in ((z["val"], p["val"]), (z["test"], p["test"])):
            if len(idx) == len(split) and np.array_equal(idx, split):
                return arr.astype(float)
        raise ValueError("Final.raw_cx only covers the val and test splits")

    def calibrator(self):
        if getattr(self, "_iso", None) is None:
            from sklearn.isotonic import IsotonicRegression
            z = np.load(ROOT / "research/harness/split_v2.npz")
            self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.05, increasing=True).fit(self.raw_cx(z["val"]), z["y"][z["val"]])
        return self._iso

    def cx_test_check(self):
        from scipy.stats import spearmanr
        z = np.load(ROOT / "research/harness/split_v2.npz"); te, y = z["test"], z["y"]
        rt = self.raw_cx(te); mu = self.calibrator().predict(rt)
        return dict(spearman=float(spearmanr(rt, y[te])[0]), pearson=float(np.corrcoef(mu, y[te])[0, 1]),
                    mae=float(np.abs(mu - y[te]).mean()), mean_pred=float(mu.mean()), mean_obs=float(y[te].mean()))

# ------------------------------------------------------------------------------------------------------------
class FeatureGBM(Scorer):
    """A LightGBM model over board features (feats_v2 / feats_v3 columns, matched by name)."""
    lichess_feats = None   # set by run_all.py --lichess-feats

    def __init__(self, model_path, name):
        self.model_path = Path(model_path).resolve(); self.name = name; self._booster = None

    def booster(self):
        import lightgbm as lgb
        if self._booster is None:
            self._booster = lgb.Booster(model_file=str(self.model_path))
            self.cols = self._booster.feature_name()
            if all(c.startswith("Column_") for c in self.cols):   # unnamed: infer the layout from the width
                import featstore as FS
                v2 = [n for n in FS.feats_v2.NAMES if n != "fullmove"]
                layouts = {len(FS.names("v3")): FS.names("v3"), len(v2): v2}
                if len(self.cols) not in layouts:
                    raise ValueError(f"unnamed model with {len(self.cols)} features: save it with feature names")
                self.cols = list(layouts[len(self.cols)])
            assert "fullmove" not in self.cols and "halfmove" not in self.cols, "board-only rule: no move counters"
        return self._booster

    def _predict(self, X):
        return np.concatenate([self.booster().predict(X[s:s + 1_000_000], num_threads=N_WORKERS)
                               for s in range(0, len(X), 1_000_000)])

    def raw(self, fens):
        import featstore as FS
        self.booster()
        return self._predict(FS.compute(self.cols, list(fens)))

    def raw_cx(self, idx):
        import featstore as FS
        self.booster()
        return self._predict(FS.cx_matrix(self.cols, idx))

    def raw_lichess(self, fens_path, moves, prefix=""):
        import featstore as FS
        cp = CACHE / f"{prefix}raw_{self.name}.npy"
        if cp.exists():
            return np.load(cp)
        full_cp = CACHE / f"raw_{self.name}.npy"
        if prefix != "" and "pos_global" in moves and full_cp.exists():   # subset of March: reuse full scores
            n = int(moves["pos"].max()) + 1
            glob = np.empty(n, np.int64); glob[moves["pos"]] = moves["pos_global"]
            r = np.load(full_cp)[glob]; np.save(cp, r)
            return r
        self.booster()
        r = FS.march_predict(self._predict, self.cols, moves, prefix, self.lichess_feats)
        if r is None:
            r = self._predict(FS.lichess_matrix(self.cols, moves, prefix, fens_path, self.lichess_feats))
        r = r.astype(np.float32)
        np.save(cp, r)
        return r


class BoardGBM(FeatureGBM):
    """Simple proxy: LightGBM Tweedie(1.5) on the 42 board-only feats_v2 features (fullmove dropped),
    trained on split_v1 TRAIN with early stopping on VAL."""

    def __init__(self):
        super().__init__(CACHE / "board_gbm.txt", "board_gbm")
        if not self.model_path.exists():
            self.train()

    def train(self):
        import lightgbm as lgb, featstore as FS
        tr, va, te, y = cx_split()
        cols = [n for n in FS.feats_v2.NAMES if n != "fullmove"]
        p = dict(objective="tweedie", tweedie_variance_power=1.5, learning_rate=0.05, num_leaves=127,
                 min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                 num_threads=N_WORKERS, seed=0)
        t0 = time.time()
        dtr = lgb.Dataset(FS.cx_matrix(cols, tr), y[tr], feature_name=cols)
        dva = lgb.Dataset(FS.cx_matrix(cols, va), y[va], reference=dtr)
        b = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        b.save_model(str(self.model_path), num_iteration=b.best_iteration)
        print(f"  board_gbm trained: {b.best_iteration} rounds ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------------
class FuncScorer(Scorer):
    def __init__(self, spec):
        target, func = spec.rsplit(":", 1)
        if target.endswith(".py"):
            path = Path(target).resolve()
            s = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(s); s.loader.exec_module(mod)
            self.name = f"{path.stem}.{func}"
        else:
            mod = importlib.import_module(target)
            self.name = f"{target}.{func}"
        self.fn = getattr(mod, func)

    def raw(self, fens):
        return np.asarray(self.fn(list(fens)), float)


class FinalSF(Final):
    """The final model with Stockfish search inputs (EXP-20261208-final-sf; spec "final_sf"). Lichess positions scored on
    the fleet (job lichess-final3, same row order as lichess-final2)."""
    name = "final_sf"
    RAW, PREDS = "raw_final_sf_blend_all.npy", "final_sf"


class FinalCtl(Final):
    """The production model with the move-number control removed by distillation (EXP-20261209-control-prod; spec
    "final_ctl"). Lichess positions scored on the fleet (job lichess-final4, same row order as lichess-final2/3)."""
    name = "final_ctl"
    RAW, PREDS = "raw_final_ctl_blend_all.npy", "final_ctl"


def get_scorer(spec):
    if spec == "v1":
        return V1()
    if spec == "board_gbm":
        return BoardGBM()
    if spec in ("final", "final_bo"):
        return Final()
    if spec == "final_sf":
        return FinalSF()
    if spec == "final_ctl":
        return FinalCtl()
    if spec.startswith("gbm:"):
        path = Path(spec[4:])
        return FeatureGBM(path, "gbm_" + path.stem)
    if ":" in spec:
        return FuncScorer(spec)
    raise ValueError(f"unknown scorer spec {spec!r}")


def expected_loss_per_move(scorer, moves, prefix=""):
    """Calibrated expected Win% loss for every Lichess move (cached per scorer)."""
    cp = CACHE / f"{prefix}exp_{scorer.name}.npy"
    if cp.exists():
        return np.load(cp)
    raw = scorer.raw_lichess(CACHE / f"{prefix}fens.txt", moves, prefix)
    e = scorer.calibrator().predict(raw.astype(float)).astype(np.float32)[moves["pos"]]
    np.save(cp, e)
    return e


if __name__ == "__main__":
    # python3 scorers.py <spec>   -> fit calibration, print a complexity-TEST sanity check
    s = get_scorer(sys.argv[1] if len(sys.argv) > 1 else "v1")
    print(s.name, json.dumps(s.cx_test_check()))
