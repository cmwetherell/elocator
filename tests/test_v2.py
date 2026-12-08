"""Elocator v2 tests: parity with the research harness, scorer behavior, and the API (v1 unchanged, v2 added).

    OMP_NUM_THREADS=4 .venv/bin/python -m pytest tests/test_v2.py -v

The parity test needs the research tree (research/harness) and the dataset (data/eval_d20_t10s), which are not in
git; it is skipped when they are missing.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elocator.v2 import InvalidFEN, Scorer, normalize_fen  # noqa: E402

THREADS = 4  # the laptop is shared: cap torch/LightGBM threads
SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"
MODEL_DIR = ROOT / "src/elocator/api/model/v2"
_M = json.load(open(MODEL_DIR / "MANIFEST.json")) if (MODEL_DIR / "MANIFEST.json").exists() else {}
SPLIT = ROOT / "research/harness" / Path(_M.get("data", {}).get("split", "research/harness/split_v1.npz")).name
PREDS = ROOT / "research/harness/preds" / f"{_M.get('blend_name', 'final_reg1_x_nnens13')}.npz"
N_PARITY = 2000


@pytest.fixture(scope="module")
def scorer():
    return Scorer(threads=THREADS)


@pytest.mark.skipif(not (SRC.exists() and SPLIT.exists() and PREDS.exists()), reason="research data not available")
def test_parity_with_harness(scorer):
    """Score 2,000 test-split FENs from scratch; compare with the harness test preds of the deployed blend (MANIFEST)."""
    te = np.load(SPLIT)["test"][:N_PARITY]
    with open(SRC) as f:
        fens = [json.loads(line)["fen"] for line in f]
    ref = np.load(PREDS)["test"][:N_PARITY].astype(float)
    canon = [normalize_fen(fens[i]) for i in te]
    c = scorer.components(canon)
    r = np.corrcoef(c["blend"], ref)[0, 1]
    print(f"\nparity n={N_PARITY}: Pearson {r:.7f}, max |diff| {np.abs(c['blend'] - ref).max():.5f}")
    assert r > 0.999
    # calibrated output vs the harness pred pushed through the same calibration
    ref_cal = np.interp(ref, scorer.cal_x, scorer.cal_y)
    assert np.corrcoef(c["expected_loss"], ref_cal)[0, 1] > 0.999
    # the public path (raw FENs with move counters) gives the same numbers
    out = scorer.score([fens[i] for i in te[:50]])
    assert np.allclose([o["expected_loss"] for o in out], c["expected_loss"][:50])


def test_board_only(scorer):
    fen = "r2qr1k1/p1p2pp1/2p2n1p/2Pp1b2/7B/2P1PB2/P4PPP/R2Q1RK1 w - - 2 15"
    a, b, c = scorer.score([fen, fen.replace(" 2 15", " 0 77"), " ".join(fen.split()[:4])])
    assert a == b == c
    assert 0.05 <= a["expected_loss"] <= 100 and 1 <= a["difficulty_percentile"] <= 100
    # partial FEN padded like v1; illegal en passant square dropped (python-chess canonical form)
    assert normalize_fen("8/8/8/8/8/2k5/8/K7") == "8/8/8/8/8/2k5/8/K7 w - - 0 1"
    assert normalize_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1") == \
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def test_invalid_and_terminal(scorer):
    with pytest.raises(InvalidFEN):
        scorer.score(["not a fen"])
    with pytest.raises(InvalidFEN):
        scorer.score(["8/8/8/8/8/8/8/8 w - - 0 1"])  # no kings
    mate = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    out = scorer.score([start, mate, start])
    assert out[1] is None and out[0] == out[2] and out[0] is not None


def test_percentile(scorer):
    q = scorer.quantiles
    assert len(q) == 1000 and np.all(np.diff(q) >= 0)
    p = scorer.percentile(np.array([-1.0, q[0], np.median(q), q[-1], 1e9]))
    assert p[0] == 1 and p[-1] == 100 and np.all(np.diff(p) >= 0)
    # ties get the midpoint: the floor value 0.05 is shared by a block of quantiles
    lo, hi = np.searchsorted(q, q[0], "left"), np.searchsorted(q, q[0], "right")
    assert p[1] == max(1, int(np.ceil((lo + hi) / 20)))
    # batched scoring equals one-at-a-time scoring
    fens = ["r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R2QKB1R w KQ - 2 9", "8/5pk1/6p1/3P4/2r5/6P1/5PK1/3R4 b - - 1 45"]
    batch = scorer.score(fens)
    single = [scorer.score([f])[0] for f in fens]
    for a, b in zip(batch, single):
        assert a["difficulty_percentile"] == b["difficulty_percentile"]
        assert abs(a["expected_loss"] - b["expected_loss"]) < 1e-4


# ---------------------------------------------------------------------------------------------------------- API
PGN = ('[Event "Test"]\n[White "A"]\n[Black "B"]\n[Result "1-0"]\n\n'
       "1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7# 1-0")
# v1 responses recorded from https://elocator.fly.dev before the v2 deploy (2026-12-06)
V1_COMPLEXITY = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1": 3,
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R2QKB1R w KQ - 2 9": 4,
    "8/5pk1/6p1/3P4/2r5/6P1/5PK1/3R4 b - - 1 45": 11,
    "r2qr1k1/p1p2pp1/2p2n1p/2Pp1b2/7B/2P1PB2/P4PPP/R2Q1RK1 w - - 2 15": 30,
    "4r1k1/5pp1/5q1p/3Q4/3P4/7P/5PP1/5RK1 b": 17,
}
V1_GAME = [3, 5, 8, 8, 8, 18, 20, 18]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from elocator.api.app import app
    return TestClient(app)


def test_legacy_v1_unchanged(client):
    for fen, score in V1_COMPLEXITY.items():
        r = client.post("/legacy/complexity/", json={"fen": fen})
        assert r.status_code == 200 and r.json() == {"complexity_score": score, "model": "elocator-v1"}, (fen, r.json())
    r = client.post("/legacy/analyze-game/", json={"pgn": PGN}).json()
    assert r["model"] == "elocator-v1" and [p["complexity"] for p in r["positionAnalysis"]] == V1_GAME


def test_default_endpoints_serve_v2_in_v1_format(client, scorer):
    """pawnalyze reads complexity_score (number) and positionAnalysis[].{fen, complexity}: keep those."""
    for fen in V1_COMPLEXITY:
        r = client.post("/complexity/", json={"fen": fen}).json()
        assert r["complexity_score"] == scorer.score([fen])[0]["difficulty_percentile"] and r["model"] == "elocator-v3"
        assert isinstance(r["complexity_score"], int) and 1 <= r["complexity_score"] <= 100
    g = client.post("/analyze-game/", json={"pgn": PGN}).json()
    pa = g["positionAnalysis"]
    assert g["gameHeaders"]["White"] == "A" and len(pa) == len(V1_GAME)
    assert all(isinstance(p["complexity"], int) and 1 <= p["complexity"] <= 100 for p in pa)
    assert pa[-1]["complexity"] == 1  # final checkmate: no move to choose
    assert [p["complexity"] for p in pa[:-1]] == [x["difficulty_percentile"] for x in scorer.score([p["fen"] for p in pa[:-1]])]
    assert client.post("/complexity/", json={"fen": "garbage"}).status_code == 422


def test_v2_endpoints(client, scorer):
    fen = "r2qr1k1/p1p2pp1/2p2n1p/2Pp1b2/7B/2P1PB2/P4PPP/R2Q1RK1 w - - 2 15"
    r = client.post("/v2/complexity/", json={"fen": fen})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"expected_loss", "difficulty_percentile", "model"} and j["model"] == "elocator-v3"
    assert isinstance(j["expected_loss"], float) and isinstance(j["difficulty_percentile"], int)
    assert j == {**scorer.score([fen])[0], "model": "elocator-v3"}
    assert client.post("/v2/complexity/", json={"fen": "garbage"}).status_code == 422
    assert client.post("/v2/complexity/", json={"fen": "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"}).status_code == 422

    g = client.post("/v2/analyze-game/", json={"pgn": PGN}).json()
    assert g["model"] == "elocator-v3" and g["gameHeaders"]["White"] == "A"
    pa = g["positionAnalysis"]
    assert len(pa) == 8 and all(set(p) == {"fen", "expected_loss", "difficulty_percentile"} for p in pa)
    assert pa[-1]["expected_loss"] is None and pa[-1]["difficulty_percentile"] is None  # checkmate
    assert all(isinstance(p["difficulty_percentile"], int) for p in pa[:-1])
    assert pa[0]["fen"] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert client.get("/v2/").json()["status"] == "ready"
