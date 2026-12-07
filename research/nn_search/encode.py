"""Board-only encoder for the NN search (no FEN move counters, no engine output).

Every position is put in the side-to-move frame with python-chess `Board.mirror()` when Black is to move
(vertical flip + color swap, an exact symmetry of chess including castling and en passant), so "us" always
moves up the board and owns pieces 1-6. Per position (square index 0 = a1 in that frame):

  sq   uint8 [64]      0 empty, 1-6 our P N B R Q K, 7-12 their P N B R Q K
  att  uint8 [12, 64]  attack counts per square: rows 0-5 by our P N B R Q K, 6-11 by theirs (pseudo-attacks,
                       pins ignored)
  leg  uint8 [2, 64]   number of our legal moves from / to each square
  meta uint8 [6]       castling us-K, us-Q, them-K, them-Q; en-passant square in our frame (64 = none);
                       original side to move (1 = White)

Fixes vs v1: the tower sees the side-to-move frame and the castling/EP planes (v1's tower saw only White-absolute
piece planes); EP is a full square index (v1 used 7 file indicators with the h-file colliding with "none").
Writes research/nn_search/data/enc.npz (dataset order).
"""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, chess

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"
OUT = Path(__file__).resolve().parent / "data"


def _bits(masks):
    a = np.array(masks, dtype="<u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(a, axis=1, bitorder="little")  # (k, 64)


def enc(fen):
    b = chess.Board(fen)
    stm_white = int(b.turn == chess.WHITE)
    if not stm_white:
        b = b.mirror()
    sq = np.zeros(64, np.uint8)
    masks, groups = [], []
    for s, p in b.piece_map().items():
        code = p.piece_type + (0 if p.color == chess.WHITE else 6)
        sq[s] = code
        masks.append(int(b.attacks_mask(s))); groups.append(code - 1)
    att = np.zeros((12, 64), np.uint8)
    if masks:
        np.add.at(att, np.array(groups), _bits(masks))
    leg = np.zeros((2, 64), np.uint8)
    for m in b.legal_moves:
        leg[0, m.from_square] += 1; leg[1, m.to_square] += 1
    cr = b.castling_rights
    meta = np.array([bool(cr & chess.BB_H1), bool(cr & chess.BB_A1), bool(cr & chess.BB_H8), bool(cr & chess.BB_A8),
                     64 if b.ep_square is None else b.ep_square, stm_white], np.uint8)
    return sq, att, leg, meta


def _chunk(fens):
    r = [enc(f) for f in fens]
    return (np.stack([x[0] for x in r]), np.stack([x[1] for x in r]), np.stack([x[2] for x in r]), np.stack([x[3] for x in r]))


if __name__ == "__main__":
    fens = [json.loads(l)["fen"] for l in open(SRC)]
    if len(sys.argv) > 1:
        fens = fens[: int(sys.argv[1])]
    t0 = time.time()
    chunks = [fens[i:i + 5000] for i in range(0, len(fens), 5000)]
    with Pool(8) as pool:
        parts = pool.map(_chunk, chunks)
    sq, att, leg, meta = (np.concatenate([p[k] for p in parts]) for k in range(4))
    np.savez(OUT / "enc.npz", sq=sq, att=att, leg=leg, meta=meta)
    print(f"encoded {len(fens)} in {time.time()-t0:.0f}s: sq{sq.shape} att{att.shape} leg{leg.shape} meta{meta.shape}")
