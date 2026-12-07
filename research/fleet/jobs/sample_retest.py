"""Re-derive (fen, move) for already-labeled games with the original sampling rule and keep those whose FEN matches
the stored label, so the same position+move can be relabeled with SF19 (cross-version test-retest)."""
import json, random, sys, os
import chess.pgn
ROOT = "/Users/caleb/dev/elocator"
n_games, out = int(sys.argv[1]), sys.argv[2]
offsets = json.load(open(f"{ROOT}/data/game_index.json"))
order = list(range(len(offsets))); random.Random(42).shuffle(order)
lab = {}
for l in open(f"{ROOT}/data/eval_d20_t10s/train_final.jsonl"):
    r = json.loads(l); lab[r["fen"]] = r["accuracy"]
pick = random.Random(7).sample(range(1_400_000), n_games)
rows = []; miss = 0
with open(f"{ROOT}/data/filtered.pgn", errors="replace") as f:
    for p in pick:
        gi = order[p]; f.seek(offsets[gi]); g = chess.pgn.read_game(f)
        moves = list(g.mainline_moves()) if g else []
        if len(moves) < 10: continue
        rng = random.Random(42 + gi); lo = min(4, len(moves) - 1); hi = max(lo + 1, len(moves) - 2); k = rng.randint(lo, hi)
        b = g.board()
        for mv in moves[:k]: b.push(mv)
        if b.fen() not in lab: miss += 1; continue
        rows.append(dict(game_idx=gi, ply=k, fen=b.fen(), move=moves[k].uci(), old_acc=lab[b.fen()]))
os.makedirs(out, exist_ok=True)
for c in range(0, len(rows), 250):
    with open(f"{out}/chunk_{c // 250:05d}.jsonl", "w") as w:
        for r in rows[c:c + 250]: w.write(json.dumps(r) + "\n")
print(f"{len(rows)} matched, {miss} not found in train_final (of {n_games} sampled games)")
