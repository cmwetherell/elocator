"""Re-derive (fen, move) for games in shuffled positions [lo, hi) of the original labeling, for EVERY deduplicated row
(first game in shuffled order with that FEN, which is the game whose label the dedup kept), skipping rows already
relabeled with SF19 in sf19-testrel. Output feeds the full SF19 relabel (EXP-20261207-sf19-relabel)."""
import json, random, sys, os, glob
import chess.pgn
ROOT = "/Users/caleb/dev/elocator"
lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
offsets = json.load(open(f"{ROOT}/data/game_index.json"))
order = list(range(len(offsets))); random.Random(42).shuffle(order)
done = {json.loads(l)["row"] for f in glob.glob(f"{ROOT}/research/fleet/out/sf19-testrel/c*/labels.jsonl") for l in open(f)}
want = {}
for i, l in enumerate(open(f"{ROOT}/data/eval_d20_t10s/train_dedup_final.jsonl")):
    r = json.loads(l)
    if i not in done: want.setdefault(r["fen"], (i, r["accuracy"]))
rows, seen = [], set()
with open(f"{ROOT}/data/filtered.pgn", errors="replace") as f:
    for p in range(lo, hi):
        gi = order[p]; f.seek(offsets[gi]); g = chess.pgn.read_game(f)
        moves = list(g.mainline_moves()) if g else []
        if len(moves) < 10: continue
        rng = random.Random(42 + gi); a = min(4, len(moves) - 1); b_ = max(a + 1, len(moves) - 2); k = rng.randint(a, b_)
        b = g.board()
        for mv in moves[:k]: b.push(mv)
        fen = b.fen()
        if fen in want and fen not in seen:
            seen.add(fen); i, acc = want[fen]
            rows.append(dict(game_idx=gi, p=p, ply=k, fen=fen, move=moves[k].uci(), old_acc=acc, row=i))
os.makedirs(out, exist_ok=True)
with open(f"{out}/part_{lo:08d}.jsonl", "w") as w:
    for r in rows: w.write(json.dumps(r) + "\n")
print(f"[{lo},{hi}): {len(rows)} rows", flush=True)
