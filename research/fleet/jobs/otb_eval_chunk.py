"""Fleet chunk for the OTB fair-play screen: for each game in a JSONL chunk, evaluate every position (before each move,
and the final position) with Stockfish 19 (1 thread, depth 18, 3 s cap, hash kept within a game), and score every position
with the deployed Elocator model. Output games.jsonl with cp (side to move's view, mate = +-100000) and el per position."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/opt/el/final/src")
import chess, chess.engine, torch
torch.set_num_threads(1)
from elocator.v2.scorer import Scorer
src, out = sys.argv[1], Path(sys.argv[2])
games = [json.loads(l) for l in open(src)]
eng = chess.engine.SimpleEngine.popen_uci("/opt/el/stockfish"); eng.configure({"Threads": 1, "Hash": 128})
lim = chess.engine.Limit(depth=18, time=3.0); t0 = time.time()
allfens = []
for g in games:
    b = chess.Board(); fens = [b.fen()]
    for m in g["moves"]: b.push_uci(m); fens.append(b.fen())
    cps = []
    for f in fens:
        bb = chess.Board(f)
        if bb.is_game_over(): cps.append(None); continue
        info = eng.analyse(bb, lim); cps.append(info["score"].pov(bb.turn).score(mate_score=100000))
    g["fens"] = fens; g["cp"] = cps; allfens += [f for f in fens if not chess.Board(f).is_game_over()]
eng.quit()
s = Scorer(model_dir="/opt/el/final/src/elocator/api/model/v2", threads=1, batch_size=512, sf_procs=1)
uniq = sorted(set(allfens)); el = {}
for i in range(0, len(uniq), 2048):
    c = s.components(uniq[i:i + 2048]); el.update(zip(uniq[i:i + 2048], map(float, c["expected_loss"])))
with open(out / "games.jsonl", "w") as w:
    for g in games:
        g["el"] = [el.get(f) for f in g.pop("fens")]; w.write(json.dumps(g) + "\n")
(out / "meta.txt").write_text(f"{len(games)} games {len(allfens)} positions {time.time()-t0:.0f}s\n")
print(f"{len(games)} games in {time.time()-t0:.0f}s")
