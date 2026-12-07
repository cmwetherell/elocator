"""Every pre-move position + played move of the finished WCC 2026 classical games, labeled like the D20 training labels
(local Stockfish 19, depth 20, 10 s cap, 1 thread, Hash 64; loss = max(0, W_before - W_after), label curve)."""
import json, sys, io
from multiprocessing import Pool
import chess, chess.pgn, chess.engine
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)
def label(r):
    eng = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish"); eng.configure({"Threads": 1, "Hash": 64})
    b = chess.Board(r["fen"]); me = b.turn; lim = chess.engine.Limit(depth=20, time=10)
    cb = eng.analyse(b, lim)["score"].pov(me).score(mate_score=100000)
    b.push(chess.Move.from_uci(r["move"])); ca = eng.analyse(b, lim)["score"].pov(me).score(mate_score=100000); eng.quit()
    return dict(r, cp_before=cb, cp_after=ca, loss=round(max(0, W(cb) - W(ca)), 4))
if __name__ == "__main__":
    rows = []
    with open(sys.argv[1]) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            if g.headers.get("Result") == "*": continue
            gno = int(g.headers["Round"].split(".")[0]); b = g.board()
            for ply, mv in enumerate(g.mainline_moves()):
                rows.append(dict(game=gno, ply=ply, mover="white" if b.turn else "black",
                                 player=g.headers["White"] if b.turn else g.headers["Black"], fen=b.fen(), move=mv.uci()))
                b.push(mv)
    print(len(rows), "positions from", len({r["game"] for r in rows}), "games", flush=True)
    with Pool(int(sys.argv[3])) as p: out = p.map(label, rows, chunksize=4)
    with open(sys.argv[2], "w") as w:
        for r in out: w.write(json.dumps(r) + "\n")
    print("done")
