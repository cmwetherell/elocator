"""The served Stockfish search features equal the training features (research/sfd10/sf_feats.npy) exactly.

    .venv/bin/python -m pytest tests/test_sf_features.py -v

Needs Stockfish 19 ($ELOCATOR_STOCKFISH or `stockfish` on PATH); the parity test also needs the research tree.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elocator.v2 import sf_features as S  # noqa: E402
from elocator.v2.scorer import normalize_fen  # noqa: E402

FEATS = ROOT / "research/sfd10/sf_feats.npy"
FENS = ROOT / "research/sfd10/all_fens.txt"
SPLIT = ROOT / "research/harness/split_v2.npz"


@pytest.fixture(scope="module")
def pool():
    p = S.SFPool(4)
    yield p
    p.close()


def test_version_and_names(pool):
    assert pool.name.startswith("Stockfish 19")
    assert len(S.NAMES) == 31
    if (ROOT / "research/sfd10/sf_feats.names.json").exists():
        assert S.NAMES == json.load(open(ROOT / "research/sfd10/sf_feats.names.json"))


@pytest.mark.skipif(not (FEATS.exists() and FENS.exists() and SPLIT.exists()), reason="research data not available")
def test_parity_with_training_features(pool):
    z = np.load(SPLIT)
    rows = np.sort(np.random.default_rng(7).choice(z["test"], 200, replace=False))
    want, fens = set(rows.tolist()), {}
    with open(FENS) as f:
        for i, line in enumerate(f):
            if i in want:
                fens[i] = line.strip()
    X = pool.features([normalize_fen(fens[i]) for i in rows])
    ref = np.asarray(np.load(FEATS, mmap_mode="r")[rows])
    assert np.array_equal(np.isnan(X), np.isnan(ref))
    assert np.allclose(np.nan_to_num(X), np.nan_to_num(ref), atol=1e-4)


def test_special_positions(pool):
    fens = ["4k3/8/8/8/8/8/8/R3K3 b - - 0 1",            # few legal moves
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",      # mate in one for White
            "4k3/8/8/8/8/8/3q4/4K3 w - - 0 1"]            # White in check: Kxd2 or Kf1
    X = pool.features(fens)
    c = {n: i for i, n in enumerate(S.NAMES)}
    assert X[1, c["sf_d10_mate_for"]] == 1 and X[1, c["sf_d10_win"]] > 99
    assert X[2, c["sf_static_none"]] == 1 and np.isnan(X[2, c["sf_static_cp"]])
    assert X[2, c["sf_d10_nlines"]] == 2 and X[2, c["sf_d10_gap13"]] == X[2, c["sf_d10_gap12"]]
    assert X[0, c["sf_d10_nlines"]] == 3
