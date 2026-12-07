"""Richer board-only chess features (no engine) for all 1.18M positions, in dataset order.
Everything is from the side-to-move's perspective ('us') vs the opponent ('them')."""
import json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, chess

ROOT = Path(__file__).resolve().parents[2]
V = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
NAMES = ["fullmove", "n_pieces", "mat_us", "mat_them", "mat_diff", "phase",
         "n_legal", "n_captures", "n_checks", "n_promos", "in_check", "n_king_moves",
         "n_capt_undefended", "n_capt_higher", "them_mobility", "them_captures", "them_checks",
         "hang_us", "hang_them", "att_by_lower_us", "att_by_lower_them", "pinned_us", "pinned_them",
         "kzone_att_us", "kzone_att_them", "shield_us", "shield_them", "queens_us", "queens_them",
         "rooks", "minors", "bpair_us", "bpair_them", "ocb", "passed_us", "passed_them",
         "doubled", "isolated", "open_files", "halfopen_files", "pawns_total", "castling_rights", "ep"]

def _side(b, color):
    them = not color; hang = att_low = pinned = 0
    for sq, p in b.piece_map().items():
        if p.color != color or p.piece_type == chess.KING: continue
        atk = b.attackers(them, sq)
        if atk:
            if not b.is_attacked_by(color, sq): hang += 1
            if any(V[b.piece_type_at(a)] < V[p.piece_type] for a in atk): att_low += 1
        if b.is_pinned(color, sq): pinned += 1
    k = b.king(color); kz = chess.SquareSet(chess.BB_KING_ATTACKS[k]) | chess.SquareSet.from_square(k)
    kzatt = sum(len(b.attackers(them, s)) for s in kz)
    fwd = 8 if color == chess.WHITE else -8
    shield = sum(1 for s in kz if 0 <= s + fwd < 64 and b.piece_at(s) == chess.Piece(chess.PAWN, color))
    return hang, att_low, pinned, kzatt, shield

def _passed(b, color):
    n = 0; them = not color
    for sq in b.pieces(chess.PAWN, color):
        f, r = chess.square_file(sq), chess.square_rank(sq); ok = True
        for s in b.pieces(chess.PAWN, them):
            fs, rs = chess.square_file(s), chess.square_rank(s)
            if abs(fs - f) <= 1 and ((rs > r) if color == chess.WHITE else (rs < r)): ok = False; break
        n += ok
    return n

def feats(fen):
    b = chess.Board(fen); us = b.turn; them = not us; pm = b.piece_map()
    mat = {c: sum(V[p.piece_type] for p in pm.values() if p.color == c) for c in (True, False)}
    legal = list(b.legal_moves)
    caps = [m for m in legal if b.is_capture(m)]
    capt_undef = sum(1 for m in caps if not b.is_en_passant(m) and not b.is_attacked_by(them, m.to_square))
    capt_high = sum(1 for m in caps if not b.is_en_passant(m) and V[b.piece_type_at(m.to_square)] > V[b.piece_type_at(m.from_square)])
    checks = sum(b.gives_check(m) for m in legal)
    kmoves = sum(1 for m in legal if b.piece_type_at(m.from_square) == chess.KING)
    t = b.copy(stack=False); t.turn = them; t.ep_square = None
    if t.is_check():  # opponent 'to move' while we give check: illegal setup; approximate
        tm = tc = tch = 0
    else:
        tl = list(t.legal_moves); tm = len(tl); tc = sum(t.is_capture(m) for m in tl); tch = sum(t.gives_check(m) for m in tl)
    hu, alu, pu, kau, shu = _side(b, us); ht, alt, pt, kat, sht = _side(b, them)
    files_p = [[sum(1 for s in b.pieces(chess.PAWN, c) if chess.square_file(s) == f) for f in range(8)] for c in (True, False)]
    doubled = sum(max(0, n - 1) for c in files_p for n in c)
    isolated = sum(n for c in files_p for f, n in enumerate(c) if n and not ((f > 0 and c[f-1]) or (f < 7 and c[f+1])))
    open_f = sum(1 for f in range(8) if files_p[0][f] == 0 and files_p[1][f] == 0)
    half_f = sum(1 for f in range(8) if (files_p[0][f] == 0) != (files_p[1][f] == 0))
    bish = {c: [s for s in b.pieces(chess.BISHOP, c)] for c in (True, False)}
    ocb = int(len(bish[True]) == 1 and len(bish[False]) == 1 and (chess.square_file(bish[True][0]) + chess.square_rank(bish[True][0])) % 2 != (chess.square_file(bish[False][0]) + chess.square_rank(bish[False][0])) % 2)
    minors = len(b.pieces(chess.KNIGHT, True) | b.pieces(chess.KNIGHT, False)) + len(bish[True]) + len(bish[False])
    phase = min(24, minors + 2 * len(b.pieces(chess.ROOK, True) | b.pieces(chess.ROOK, False)) + 4 * len(b.pieces(chess.QUEEN, True) | b.pieces(chess.QUEEN, False)))
    return [b.fullmove_number, len(pm), mat[us], mat[them], mat[us] - mat[them], phase,
            len(legal), len(caps), checks, sum(1 for m in legal if m.promotion), int(b.is_check()), kmoves,
            capt_undef, capt_high, tm, tc, tch, hu, ht, alu, alt, pu, pt, kau, kat, shu, sht,
            len(b.pieces(chess.QUEEN, us)), len(b.pieces(chess.QUEEN, them)),
            len(b.pieces(chess.ROOK, True) | b.pieces(chess.ROOK, False)), minors,
            int(len(bish[us]) >= 2), int(len(bish[them]) >= 2), ocb, _passed(b, us), _passed(b, them),
            doubled, isolated, open_f, half_f, len(b.pieces(chess.PAWN, True) | b.pieces(chess.PAWN, False)),
            bin(b.castling_rights).count("1"), int(b.ep_square is not None)]

if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"data/eval_d20_t10s/train_dedup_final.jsonl"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent/"out/feats_v2.npy"
    fens = [json.loads(l)["fen"] for l in open(src)]
    assert len(feats(fens[0])) == len(NAMES)
    t0 = time.time()
    with Pool(8) as pool:
        F = np.array(pool.map(feats, fens, chunksize=2000), dtype=np.float32)
    np.save(out, F); json.dump(NAMES, open(out.with_suffix(".names.json"), "w"))
    print(f"done {F.shape} in {time.time()-t0:.0f}s -> {out}", flush=True)
