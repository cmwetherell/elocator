"""Elocator v2 scorer: expected Win% loss of the move a strong human (OTB 2000+) plays, from the board alone.

    from elocator.v2 import Scorer
    s = Scorer()                       # loads every artifact once (src/elocator/api/model/v2)
    s.score(["<fen>", ...])            # -> list of {"expected_loss": float, "difficulty_percentile": int} (or None)

Pipeline (see MANIFEST.json next to the artifacts):
  1. FEN -> first 4 fields (+ " 0 1"), canonicalized with python-chess (en passant written only when legal);
  2. board features: feats_v2 (computed once; its 42 non-counter columns feed the NN) and feats_v3 (74 columns);
  3. Maia-2 rapid features (53) in one batched pass; GBMs (gbm_*.txt.gz, listed in blend.json) on feats_v3 + Maia-2 (127 columns);
  4. NN ensemble (nn_ensemble/, 13 ResNets, geometric mean), batched;
  5. ridge blend on the log1p scale, isotonic calibration to Win% points (`expected_loss`), and the percentile among
     the validation positions (`difficulty_percentile`, 1-100).
Positions with no legal move (checkmate, stalemate) have no move to score: their result is None.
"""
import json
import threading
from pathlib import Path

import chess
import lightgbm as lgb
import numpy as np
import torch

from . import feats_v2, feats_v3, maia2_features, nn_ensemble

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "api" / "model" / "v2"
MODEL_NAME = "elocator-v2"


class InvalidFEN(ValueError):
    pass


def verify_artifacts(model_dir=DEFAULT_DIR):
    """Check every file listed in MANIFEST.json against its sha256 (run at Docker build time)."""
    import hashlib
    md = Path(model_dir)
    files = json.load(open(md / "MANIFEST.json"))["files"]
    for rel, meta in files.items():
        h = hashlib.sha256()
        with open(md / rel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != meta["sha256"]:
            raise ValueError(f"sha256 mismatch for {rel}")
    return len(files)


def normalize_fen(fen):
    """Board-only canonical FEN: piece placement, side to move, castling, en passant + " 0 1".

    Missing trailing fields default to "w", "-", "-"; the move counters of the input are ignored."""
    if not isinstance(fen, str) or not fen.strip():
        raise InvalidFEN("empty FEN")
    parts = fen.strip().split()
    defaults = ["w", "-", "-"]
    while len(parts) < 4:
        parts.append(defaults[len(parts) - 1])
    try:
        b = chess.Board(" ".join(parts[:4]) + " 0 1")
    except ValueError as e:
        raise InvalidFEN(f"invalid FEN: {e}") from None
    if not b.is_valid():
        raise InvalidFEN(f"illegal position: {b.status()!r}")
    return " ".join(b.fen().split()[:4]) + " 0 1"


class Scorer:
    def __init__(self, model_dir=DEFAULT_DIR, threads=None, batch_size=256):
        md = Path(model_dir)
        if threads:
            torch.set_num_threads(threads)
        self.threads = threads or torch.get_num_threads()
        self.batch_size = batch_size
        self.manifest = json.load(open(md / "MANIFEST.json"))
        names = json.load(open(md / "gbm_feature_names.json"))
        if names != feats_v3.NAMES + [f"m2_{n}" for n in maia2_features.NAMES]:
            raise ValueError("GBM column order does not match feats_v3.NAMES + Maia-2 NAMES")
        bl = json.load(open(md / "blend.json"))
        self.members = bl["members"]  # e.g. ["gbm_1", "gbm_2", "nn_ensemble"]: GBM files <name>.txt, then the NN ensemble last
        if not self.members or self.members[-1] != "nn_ensemble" or not all(m.startswith("gbm") for m in self.members[:-1]):
            raise ValueError(f"unexpected blend members {self.members}")
        import gzip
        self.gbms = [lgb.Booster(model_str=gzip.open(md / f"{m}.txt.gz", "rt").read()) for m in self.members[:-1]]
        if any(g.num_feature() != len(names) for g in self.gbms):
            raise ValueError("GBM feature count mismatch")
        self.maia = maia2_features.load_model(md / "maia2_rapid_weights.pt")
        z = np.load(md / "maia2_pca.npz")
        self.pca = (torch.from_numpy(z["mu"]), torch.from_numpy(z["W"]))
        self.nn = nn_ensemble.NNEnsemble(md / "nn_ensemble")
        self.coef, self.intercept = np.array(bl["coef"]), float(bl["intercept"])
        self.mu, self.sd = np.array(bl["mu"]), np.array(bl["sd"])
        cal = json.load(open(md / "calibration.json"))
        self.cal_x, self.cal_y = np.array(cal["x"]), np.array(cal["y"])
        self.quantiles = np.array(json.load(open(md / "percentiles.json"))["quantiles"])
        self._lock = threading.Lock()  # torch/LightGBM calls are serialized; each batch uses all threads

    # ------------------------------------------------------------------ pieces
    def components(self, fens):
        """Model outputs for already-normalized FENs that have at least one legal move.

        Returns dict of float64 arrays: gbm (first GBM member), gbms (n x k, all GBM members), nn, blend (uncalibrated),
        expected_loss."""
        n = len(fens)
        if n == 0:
            e = np.zeros(0)
            return dict(gbm=e, gbms=np.zeros((0, len(self.gbms))), nn=e, blend=e, expected_loss=e)
        f2 = [feats_v2.feats(f) for f in fens]
        f74 = np.array([feats_v3.feats(f, base=b) for f, b in zip(fens, f2)], np.float32)
        f42 = np.array([b[1:] for b in f2], np.float32)  # drop fullmove
        nn_enc = [nn_ensemble.enc(f) for f in fens]
        m_enc = [maia2_features.encode(f) for f in fens]
        with self._lock, torch.inference_mode():
            parts = []
            for i in range(0, n, self.batch_size):
                xs, ls = zip(*m_enc[i:i + self.batch_size])
                parts.append(maia2_features.batch_features(self.maia, torch.stack(xs), torch.stack(ls), self.pca))
            X = np.concatenate([f74, np.concatenate(parts).astype(np.float32)], 1)
            gbms = np.column_stack([g.predict(X, num_threads=self.threads) for g in self.gbms]).astype(float)
            nn = self.nn.score(nn_enc, f42, bs=self.batch_size).astype(float)
        L = np.log1p(np.clip(np.column_stack([gbms, nn]), 0, None))
        blend = np.expm1(self.intercept + ((L - self.mu) / self.sd) @ self.coef)
        return dict(gbm=gbms[:, 0], gbms=gbms, nn=nn, blend=blend, expected_loss=np.interp(blend, self.cal_x, self.cal_y))

    def percentile(self, expected_loss):
        """1-100: share of validation positions with a lower expected loss (ties count half), rounded up."""
        x = np.atleast_1d(np.asarray(expected_loss, float))
        lo = np.searchsorted(self.quantiles, x, side="left")
        hi = np.searchsorted(self.quantiles, x, side="right")
        k = len(self.quantiles) // 100  # quantiles per percentile point (10)
        return np.clip(np.ceil((lo + hi) / (2 * k)), 1, 100).astype(int)

    # ------------------------------------------------------------------ public
    def score(self, fens):
        """Score raw FENs (any move counters, partial FENs padded). Raises InvalidFEN on a bad FEN.

        Returns one entry per input: {"expected_loss", "difficulty_percentile"} or None (no legal move)."""
        canon = [normalize_fen(f) for f in fens]
        live = [i for i, f in enumerate(canon) if any(True for _ in chess.Board(f).legal_moves)]
        c = self.components([canon[i] for i in live])
        pct = self.percentile(c["expected_loss"]) if live else []
        out = [None] * len(canon)
        for j, i in enumerate(live):
            out[i] = dict(expected_loss=float(c["expected_loss"][j]), difficulty_percentile=int(pct[j]))
        return out
