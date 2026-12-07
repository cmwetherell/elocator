"""Re-derive (fen, move) for games in shuffled positions [lo, hi) of the original labeling and keep those whose FEN is
in the TEST split (split_v1), with the stored label, for an SF19 relabel of test positions."""
import json, random, sys, os
import numpy as np, chess.pgn
ROOT = "/Users/caleb/dev/elocator"
lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
offsets = json.load(open(f"{ROOT}/data/game_index.json"))
order = list(range(len(offsets))); random.Random(42).shuffle(order)
rows_all = [json.loads(l) for l in open(f"{ROOT}/data/eval_d20_t10s/train_dedup_final.jsonl")]
te = np.load(f"{ROOT}/research/harness/split_v1.npz")["test"]
test = {rows_all[i]["fen"]: (int(i), rows_all[i]["accuracy"]) for i in te}
rows = []
with open(f"{ROOT}/data/filtered.pgn", errors="replace") as f:
    for p in range(lo, hi):
        gi = order[p]; f.seek(offsets[gi]); g = chess.pgn.read_game(f)
        moves = list(g.mainline_moves()) if g else []
        if len(moves) < 10: continue
        rng = random.Random(42 + gi); a = min(4, len(moves) - 1); b_ = max(a + 1, len(moves) - 2); k = rng.randint(a, b_)
        b = g.board()
        for mv in moves[:k]: b.push(mv)
        if b.fen() in test:
            i, acc = test.pop(b.fen()); rows.append(dict(game_idx=gi, ply=k, fen=b.fen(), move=moves[k].uci(), old_acc=acc, row=i))
os.makedirs(out, exist_ok=True)
with open(f"{out}/part_{lo}.jsonl", "w") as w:
    for r in rows: w.write(json.dumps(r) + "\n")
print(f"[{lo},{hi}): {len(rows)} test positions")
