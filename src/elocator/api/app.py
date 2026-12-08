'''Elocator API application file — Ensemble model (CNN + MLP rank average)'''

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
base_dir = Path(__file__).resolve().parent

from fastapi import FastAPI, HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model_cnn import ChessCNNModel, AttentionCNN
from utils import fen_to_tensor, fen_encoder, parse_pgn
# from utils import analyze_positions  # Stockfish eval removed for performance
from api.data_models import ComplexityRequest, GameRequest
import logging
import time
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ElocatorAPI")

app = FastAPI()

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_body = await request.body()
        try:
            request_body_json = json.loads(request_body.decode("utf-8"))
        except json.JSONDecodeError:
            request_body_json = "Unable to decode JSON"

        logger.info(f"Request path: {request.url.path}, Method: {request.method}, Body: {request_body_json}")
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        logger.info(f"Response status: {response.status_code}, Time: {process_time}s")
        return response

app.add_middleware(LoggingMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://www.pawnalyze.com",
        "https://pawnalyze.com",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Old MLP architecture (needed for ensemble)
# ---------------------------------------------------------------------------
class ChessModel(nn.Module):
    def __init__(self, fen_size):
        super().__init__()
        self.fc1 = nn.Linear(fen_size, 4096)
        self.fc2 = nn.Linear(4096, 2056)
        self.fc3 = nn.Linear(2056, 512)
        self.fc4 = nn.Linear(512, 128)
        self.fc5 = nn.Linear(128, 64)
        self.fc6 = nn.Linear(64, 8)
        self.fc7 = nn.Linear(8, 1)
        self.bn1 = nn.BatchNorm1d(4096)
        self.bn2 = nn.BatchNorm1d(2056)
        self.bn3 = nn.BatchNorm1d(512)
        self.bn4 = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.fc1(x)), negative_slope=0.01)
        x = self.dropout(x)
        x = F.leaky_relu(self.bn2(self.fc2(x)), negative_slope=0.01)
        x = self.dropout(x)
        x = F.leaky_relu(self.bn3(self.fc3(x)), negative_slope=0.01)
        x = self.dropout(x)
        x = F.leaky_relu(self.bn4(self.fc4(x)), negative_slope=0.01)
        x = self.dropout(x)
        x = F.leaky_relu(self.fc5(x), negative_slope=0.01)
        x = F.leaky_relu(self.fc6(x), negative_slope=0.01)
        return torch.sigmoid(self.fc7(x))

# ---------------------------------------------------------------------------
# Legacy (v1) ensemble: loaded on first use (only /legacy/ endpoints need it), so it does not slow the cold start of
# the default endpoints, which serve Elocator v2.
# ---------------------------------------------------------------------------
_legacy = {}
_legacy_lock = __import__("threading").Lock()


def _legacy_models():
    with _legacy_lock:
        if not _legacy:
            device = "cpu"
            if torch.backends.mps.is_available():
                try:
                    torch.tensor([], device="mps")
                    device = "mps"
                except RuntimeError:
                    print("MPS device not recognized, defaulting to CPU")
            # CNN: SE-ResNet with stochastic depth (Tweedie-trained, 1.18M positions)
            cnn_sd = ChessCNNModel(stochastic_depth=0.3)
            cnn_sd.load_state_dict(torch.load(base_dir / "model/cnn_stochastic_depth.pth", map_location=device))
            # Attention CNN: dual pooling (attention + GAP) with stochastic depth
            attn = AttentionCNN(stochastic_depth=0.3)
            attn.load_state_dict(torch.load(base_dir / "model/attention_cnn.pth", map_location=device))
            # MLP: original architecture retrained on D20 data
            mlp = ChessModel(780)
            mlp.load_state_dict(torch.load(base_dir / "model/mlp_retrained.pth", map_location=device))
            for m in (cnn_sd, attn, mlp):
                m.to(device); m.eval()
            _legacy.update(device=device, cnn_sd=cnn_sd, attn=attn, mlp=mlp)
            print(f"legacy 3-way ensemble loaded on {device}: CNN SD + Attn CNN + MLP")
    return _legacy

def _minmax_normalize(val, vmin, vmax):
    """Normalize a single value given precomputed min/max."""
    return (val - vmin) / (vmax - vmin) if vmax > vmin else 0.5


# Load percentile calibration (99 breakpoints → 100 buckets)
import bisect
calibration_path = base_dir / "model/complexity_calibration.json"
with open(calibration_path) as f:
    _calibration = json.load(f)
BREAKPOINTS = _calibration["breakpoints"]
print(f"Loaded {len(BREAKPOINTS)} calibration breakpoints")

# Min/max from validation set for 3-way ensemble normalization
SD_MIN, SD_MAX = _calibration["sd_min"], _calibration["sd_max"]
ATTN_MIN, ATTN_MAX = _calibration["attn_min"], _calibration["attn_max"]
MLP_MIN, MLP_MAX = _calibration["mlp_min"], _calibration["mlp_max"]


def normalize_fen(fen: str) -> str:
    """Pad a partial FEN with default fields if missing."""
    parts = fen.strip().split()
    defaults = ["w", "-", "-", "0", "1"]
    while len(parts) < 6:
        parts.append(defaults[len(parts) - 1])
    return " ".join(parts)


def get_ensemble_prediction(fen: str) -> float:
    """Get raw 3-way ensemble prediction for a FEN. Returns value in [0, ~1] range."""
    M = _legacy_models(); device = M["device"]
    fen = normalize_fen(fen)
    cnn_tensor = fen_to_tensor(fen).unsqueeze(0).to(device)
    mlp_tensor = torch.tensor(fen_encoder(fen), dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        sd_pred = M["cnn_sd"](cnn_tensor).squeeze().item()
        attn_pred = M["attn"](cnn_tensor).squeeze().item()
        mlp_pred = M["mlp"](mlp_tensor).squeeze().item() * 100  # sigmoid → raw scale

    sd_norm = _minmax_normalize(sd_pred, SD_MIN, SD_MAX)
    attn_norm = _minmax_normalize(attn_pred, ATTN_MIN, ATTN_MAX)
    mlp_norm = _minmax_normalize(mlp_pred, MLP_MIN, MLP_MAX)
    return (sd_norm + attn_norm + mlp_norm) / 3


def get_complexity_score(fen: str) -> int:
    """Get the complexity score (1-100) for a given FEN using the ensemble model.

    Uses percentile-based calibration: score N means the position is more complex
    than N% of positions in the calibration dataset (35,739 OTB games, Elo 2000+).

    1 = simplest positions (forced moves, clear advantages)
    100 = most complex positions (sharp middlegames, unclear compensation)
    """
    ensemble_pred = get_ensemble_prediction(fen)
    score = bisect.bisect_left(BREAKPOINTS, ensemble_pred) + 1
    return max(1, min(100, score))


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Elocator API!",
        "model": "elocator-v3",
    }

# The original 3-network ensemble, kept for comparison and rollback. Since 2026-12-07 the default
# endpoints (/complexity/, /analyze-game/) serve Elocator v2 in the same response format.
@app.post("/legacy/complexity/")
def legacy_complexity(request: ComplexityRequest):
    '''v1 complexity score (1-100) for a given FEN.'''
    return {"complexity_score": get_complexity_score(request.fen), "model": "elocator-v1"}

@app.post("/legacy/analyze-game/")
def legacy_analyze_game(request: GameRequest):
    '''v1 complexity scores for every position of a PGN.'''
    headers, FENs = parse_pgn(request.pgn)
    return {
        "model": "elocator-v1",
        "gameHeaders": headers,
        "positionAnalysis": [{"fen": fen, "complexity": get_complexity_score(fen)} for fen in FENs],
    }

# ---------------------------------------------------------------------------
# Elocator (the default model; the v1 ensemble above serves /legacy/ only). Expected Win% loss of the move a strong human
# (OTB 2000+) plays, from the position alone (board features, Maia-2 and a depth-10 Stockfish search of the position), and
# its percentile among validation positions. Endpoints keep their /v2/ paths; responses name the model ("elocator-v3").
# Models load in a background thread so v1 startup is not delayed; v2 requests wait for it.
# ---------------------------------------------------------------------------
import threading
sys.path.append(str(Path(__file__).resolve().parents[2]))  # make `elocator` importable when run from api/
from fastapi.concurrency import run_in_threadpool

_v2 = {"scorer": None, "error": None, "ready": threading.Event()}
MODEL = "elocator-v3"  # elocator.v2.scorer.MODEL_NAME (kept literal so v1-only startup never imports the v2 package)


def _load_v2():
    try:
        from elocator.v2 import Scorer
        t0 = time.time()
        _v2["scorer"] = Scorer()
        logger.info(f"Elocator v2 loaded in {time.time() - t0:.1f}s")
    except Exception as e:  # v1 keeps serving if v2 cannot load
        logger.exception("Elocator v2 failed to load")
        _v2["error"] = repr(e)
    finally:
        _v2["ready"].set()


threading.Thread(target=_load_v2, name="elocator-v2-loader", daemon=True).start()


def _v2_scorer():
    if not _v2["ready"].wait(timeout=120) or _v2["scorer"] is None:
        raise HTTPException(status_code=503, detail=f"Elocator v2 model unavailable: {_v2['error'] or 'still loading'}")
    return _v2["scorer"]


def _v2_score(fens):
    from elocator.v2 import InvalidFEN
    try:
        return _v2_scorer().score(fens)
    except InvalidFEN as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/v2/")
def v2_info():
    '''Elocator v2 status and the provenance summary of its artifacts.'''
    s = _v2["scorer"]
    m = s.manifest if s else {}
    return {
        "model": MODEL,
        "status": "ready" if s else ("error" if _v2["error"] else "loading"),
        "target": m.get("target"),
        "ledger_ids": m.get("ledger_ids"),
        "harness_test_metrics": {k: m["harness_test_metrics"][k] for k in ("spearman", "pearson", "lift", "rmse", "mae")} if m else None,
    }


@app.post("/v2/complexity/")
async def v2_complexity(request: ComplexityRequest):
    '''Expected Win% loss (0-100 scale) and difficulty percentile (1-100) for one FEN.'''
    result = (await run_in_threadpool(_v2_score, [request.fen]))[0]
    if result is None:
        raise HTTPException(status_code=422, detail="position has no legal moves (checkmate or stalemate)")
    return {**result, "model": MODEL}


@app.post("/v2/analyze-game/")
async def v2_analyze_game(request: GameRequest):
    '''Per-position v2 outputs for every position of a PGN (same input and layout as /analyze-game/).

    Positions with no legal move (a final checkmate or stalemate) get null outputs.'''
    try:
        headers, FENs = parse_pgn(request.pgn)
    except Exception:
        raise HTTPException(status_code=422, detail="could not parse PGN")
    results = await run_in_threadpool(_v2_score, FENs)
    game_analysis = [{
        "fen": fen,
        "expected_loss": r["expected_loss"] if r else None,
        "difficulty_percentile": r["difficulty_percentile"] if r else None,
    } for fen, r in zip(FENs, results)]
    return {"model": MODEL, "gameHeaders": headers, "positionAnalysis": game_analysis}


# Default endpoints: Elocator v2 in the original response format, so existing clients need no change.
# complexity_score / complexity = v2 difficulty percentile (1-100). A position with no legal move
# (checkmate, stalemate) has no move to get wrong and scores 1, the minimum.
@app.post("/complexity/")
async def get_complexity(request: ComplexityRequest):
    '''Difficulty score (1-100) for a given FEN, plus v2's expected Win% loss.'''
    r = (await run_in_threadpool(_v2_score, [request.fen]))[0]
    return {"complexity_score": r["difficulty_percentile"] if r else 1,
            "expected_loss": r["expected_loss"] if r else 0.0, "model": MODEL}


@app.post("/analyze-game/")
async def analyze_game(request: GameRequest):
    '''Difficulty score (1-100) for every position of a PGN.'''
    try:
        headers, FENs = parse_pgn(request.pgn)
    except Exception:
        raise HTTPException(status_code=422, detail="could not parse PGN")
    results = await run_in_threadpool(_v2_score, FENs)
    return {
        "model": MODEL,
        "gameHeaders": headers,
        "positionAnalysis": [{"fen": fen, "complexity": r["difficulty_percentile"] if r else 1,
                              "expected_loss": r["expected_loss"] if r else 0.0} for fen, r in zip(FENs, results)],
    }

if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser(description="Run the FastAPI application")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the FastAPI application on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the FastAPI application on")
    args = parser.parse_args()

    uvicorn.run("app:app", host=args.host, port=args.port)
