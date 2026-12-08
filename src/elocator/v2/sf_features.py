"""Shallow Stockfish search features (31 columns), computed from the position only.

For each position Stockfish 19 runs one MultiPV-3 search to depth 10 (1 thread, 16 MB hash, cleared with `ucinewgame`
before every position so the result does not depend on what was searched before), and reports its static evaluation
(the `eval` command: NNUE, no search). The lines at the end of iterations 6, 8 and 10 of the same search give three
depths for the price of one. Training used research/fleet/jobs/sf_d10mpv_chunk.py + research/sfd10/build_feats.py;
this module reproduces both (see tests/test_sf_features.py for the parity check against the stored training rows).

    pool = SFPool(n=2)                  # n Stockfish processes; path from $ELOCATOR_STOCKFISH or `stockfish` on PATH
    X = pool.features(["<fen>", ...])   # float32 (len, 31), column order NAMES
"""
import os
import queue
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import chess
import numpy as np

DEPTHS = (6, 8, 10)
MAX_DEPTH = 10
MULTIPV = 3
HASH_MB = 16
VERSION = "Stockfish 19"
NAMES = (["sf_static_cp", "sf_static_win", "sf_static_decided", "sf_static_none"]
         + [f"sf_d{d}_{k}" for d in DEPTHS
            for k in ("cp", "win", "decided", "mate_for", "mate_against", "gap12", "gap13", "gap12_cp", "nlines")])
MATE = 100000  # mate in n (moves) -> +-(100000 - n), as python-chess Mate.score(mate_score=100000)
_FINAL = re.compile(r"Final evaluation\s+([+-]?[0-9.]+)")


def win(cp):
    """Eq. 1: Win% (0-100) from centipawns."""
    return 50 + 50 * (2 / (1 + 10 ** (-np.clip(cp, -1e5, 1e5) / 400)) - 1)


def stockfish_path():
    p = os.environ.get("ELOCATOR_STOCKFISH") or shutil.which("stockfish")
    if not p:
        raise FileNotFoundError("Stockfish not found: set ELOCATOR_STOCKFISH or put `stockfish` on PATH")
    return p


class Engine:
    """One Stockfish process driven over UCI."""

    def __init__(self, path=None):
        self.p = subprocess.Popen([path or stockfish_path()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.name = None
        self._send("uci")
        for line in self._until("uciok"):
            if line.startswith("id name "):
                self.name = line[8:].strip()
        if not (self.name or "").startswith(VERSION):
            raise RuntimeError(f"expected {VERSION}, got {self.name!r}")
        self._send(f"setoption name Threads value 1\nsetoption name Hash value {HASH_MB}\n"
                   f"setoption name MultiPV value {MULTIPV}\nisready")
        list(self._until("readyok"))

    def _send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def _until(self, prefix):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited")
            line = line.rstrip("\n")
            yield line
            if line.startswith(prefix):
                return

    def analyse(self, fen):
        """Raw record: {"static": cp or None, "d6"/"d8"/"d10": {"cp": [...]}}; cp from the mover's view."""
        b = chess.Board(fen)
        sign = 1 if b.turn == chess.WHITE else -1
        nl = b.legal_moves.count()
        k = min(MULTIPV, nl)
        self._send(f"ucinewgame\nposition fen {fen}\neval\nisready")
        rec = {"static": None}
        for line in self._until("readyok"):
            m = _FINAL.match(line)
            if m:  # pawns from White's side; absent when in check
                rec["static"] = round(float(m.group(1)) * 100) * sign
        if not nl:
            return rec
        self._send(f"go depth {MAX_DEPTH}")
        cur = {}
        for line in self._until("bestmove"):
            t = line.split()
            if not t or t[0] != "info" or "depth" not in t or "score" not in t or "pv" not in t:
                continue
            if "upperbound" in t or "lowerbound" in t:
                continue
            d = int(t[t.index("depth") + 1])
            mpv = int(t[t.index("multipv") + 1]) if "multipv" in t else 1
            i = t.index("score")
            kind, v = t[i + 1], int(t[i + 2])
            cp = v if kind == "cp" else (MATE - v if v > 0 else -MATE - v)
            cur.setdefault(d, {})[mpv] = cp
            if d in DEPTHS and len(cur[d]) == k:
                rec[f"d{d}"] = {"cp": [cur[d][j] for j in range(1, k + 1)]}
        return rec

    def close(self):
        try:
            self._send("quit")
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()


def features(recs):
    """Raw records -> float32 (n, 31) in NAMES order (exactly research/sfd10/build_feats.py)."""
    n = len(recs)
    st = np.array([np.nan if r.get("static") is None else r["static"] for r in recs], float)
    cols = [np.clip(st, -1500, 1500), win(st), np.abs(win(st) - 50), np.isnan(st).astype(float)]
    for d in DEPTHS:
        cp = np.full((n, 3), np.nan)
        for i, r in enumerate(recs):
            v = r.get(f"d{d}", {}).get("cp", [])
            cp[i, :len(v)] = v
        w = win(cp)
        nl = (~np.isnan(cp)).sum(1)
        with np.errstate(invalid="ignore"):
            g12 = np.where(nl >= 2, w[:, 0] - w[:, 1], 0.0)
            g13 = np.where(nl >= 3, w[:, 0] - w[:, 2], g12)
            cpc = np.clip(cp, -1500, 1500)
            cols += [cpc[:, 0], w[:, 0], np.abs(w[:, 0] - 50), (cp[:, 0] > 50000).astype(float),
                     (cp[:, 0] < -50000).astype(float), g12, g13, np.where(nl >= 2, cpc[:, 0] - cpc[:, 1], 0.0),
                     nl.astype(float)]
    return np.stack(cols, 1).astype(np.float32).reshape(n, len(NAMES))


class SFPool:
    """n single-threaded Stockfish processes; positions are spread over them."""

    def __init__(self, n=1, path=None):
        self.engines = [Engine(path) for _ in range(max(1, n))]
        self.name = self.engines[0].name
        self.free = queue.Queue()
        for e in self.engines:
            self.free.put(e)
        self.ex = ThreadPoolExecutor(len(self.engines)) if len(self.engines) > 1 else None

    def _one(self, fen):
        e = self.free.get()
        try:
            return e.analyse(fen)
        finally:
            self.free.put(e)

    def records(self, fens):
        return list(self.ex.map(self._one, fens)) if self.ex else [self._one(f) for f in fens]

    def features(self, fens):
        return features(self.records(fens))

    def close(self):
        for e in self.engines:
            e.close()
