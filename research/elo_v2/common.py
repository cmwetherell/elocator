"""Shared paths and helpers for the Elo-estimation redesign (research/elo_v2)."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data/elo_pipeline/lichess_raw_game_data.jsonl.zst"
CACHE = HERE / "cache"
OUT = HERE / "out"
CX_SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"   # complexity-model data (D20 labels)
CX_SPLIT = ROOT / "research/harness/split_v1.npz"
FEATS_V2 = ROOT / "research/revision_2026-12/out/feats_v2.npy"   # feats_v2 for every CX_SRC position, in order
import os
N_WORKERS = int(os.environ.get("ELO_V2_THREADS", "4"))   # worker processes / LightGBM threads (machine is shared)

TC_CATS = ["ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"]


def parse_tc(tc):
    """Lichess TimeControl header -> (base seconds, increment seconds, category index).
    Category follows Lichess: estimated duration = base + 40 * increment."""
    if not tc or tc == "-" or "+" not in tc:
        return np.nan, np.nan, TC_CATS.index("correspondence")
    b, i = tc.split("+")
    b, i = float(b), float(i)
    est = b + 40 * i
    if est < 30:
        c = 0
    elif est < 180:
        c = 1
    elif est < 480:
        c = 2
    elif est < 1500:
        c = 3
    else:
        c = 4
    return b, i, c


def fen_key(fen):
    """Position identity used for de-duplication: placement, side to move, castling, en passant."""
    return " ".join(fen.split(" ")[:4])


RATING_BANDS = [(0, 1200), (1200, 1500), (1500, 1800), (1800, 2100), (2100, 2400), (2400, 4000)]


def band_label(lo, hi):
    return f"<{hi}" if lo == 0 else (f"{lo}+" if hi >= 4000 else f"{lo}-{hi - 1}")
