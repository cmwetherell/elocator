"""Sample one position per game from games the original D20 labeling never reached, with the original rule
(ply index uniform in [min(4, n-1), max(lo+1, n-2)], rng = Random(42 + game_idx)).
The original run walked random.Random(42)-shuffled game order and stopped at 1,410,000; we take games from
shuffled position START onward. FENs already present in train_final.jsonl are dropped."""
import json, random, sys
import chess.pgn
ROOT = "/Users/caleb/dev/elocator"
start, n_games, out, per_chunk = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
offsets = json.load(open(f"{ROOT}/data/game_index.json"))
order = list(range(len(offsets))); random.Random(42).shuffle(order)
seen = set(json.loads(l)["fen"] for l in open(f"{ROOT}/data/eval_d20_t10s/train_final.jsonl"))
rows = []
with open(f"{ROOT}/data/filtered.pgn", errors="replace") as f:
    for gi in order[start:start + n_games]:
        f.seek(offsets[gi]); g = chess.pgn.read_game(f)
        if g is None: continue
        moves = list(g.mainline_moves())
        if len(moves) < 10: continue
        rng = random.Random(42 + gi); lo = min(4, len(moves) - 1); hi = max(lo + 1, len(moves) - 2); k = rng.randint(lo, hi)
        b = g.board()
        for mv in moves[:k]: b.push(mv)
        fen = b.fen()
        if fen in seen: continue
        h = g.headers
        rows.append(dict(game_idx=gi, ply=k, fen=fen, move=moves[k].uci(), white_elo=h.get("WhiteElo"), black_elo=h.get("BlackElo"),
                         date=h.get("Date"), event=h.get("Event"), result=h.get("Result")))
import os; os.makedirs(out, exist_ok=True)
for c in range(0, len(rows), per_chunk):
    with open(f"{out}/chunk_{c // per_chunk:05d}.jsonl", "w") as w:
        for r in rows[c:c + per_chunk]: w.write(json.dumps(r) + "\n")
print(f"{len(rows)} positions from {n_games} games -> {(len(rows) + per_chunk - 1) // per_chunk} chunks")
