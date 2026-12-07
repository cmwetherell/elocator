"""Fleet chunk: label positions with Stockfish (1 thread, fixed depth + time cap), like the original D20 labels.
Input JSONL rows {fen, move, ...}; output JSONL with cp before/after (mover's view, mate=100000 as the original),
depth/seldepth/nodes/time per search, and the loss under both Win% formulas:
  acc_elo  = max(0, W(before) - W(after)), W = 50+50*(2/(1+10^(-cp/400))-1)   (what the 1.41M D20 labels use)
  acc_lich = same with the Lichess slope 0.00368208 (what the paper's Eq. 1 states)."""
import json, math, sys, time
import chess, chess.engine
src, out, sf = sys.argv[1], sys.argv[2], sys.argv[3]
depth, tcap = int(sys.argv[4]) if len(sys.argv) > 4 else 20, float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
W_elo = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)
W_li = lambda cp: 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)
eng = chess.engine.SimpleEngine.popen_uci(sf); eng.configure({"Threads": 1, "Hash": 64})
ver = eng.id.get("name", "?"); lim = chess.engine.Limit(depth=depth, time=tcap)
with open(out + "/labels.jsonl", "w") as w:
    for line in open(src):
        r = json.loads(line); b = chess.Board(r["fen"]); me = b.turn; res = {}
        for tag in ("before", "after"):
            if tag == "after": b.push(chess.Move.from_uci(r["move"]))
            t0 = time.time(); info = eng.analyse(b, lim)
            cp = info["score"].pov(me).score(mate_score=100000)
            res[tag] = dict(cp=cp, depth=info.get("depth"), seldepth=info.get("seldepth"), nodes=info.get("nodes"), secs=round(time.time() - t0, 3),
                            mate=info["score"].is_mate())
        cb, ca = res["before"]["cp"], res["after"]["cp"]
        r.update(sf=ver, depth_limit=depth, time_cap=tcap, cp_before=cb, cp_after=ca, acc_elo=round(max(0, W_elo(cb) - W_elo(ca)), 4),
                 acc_lich=round(max(0, W_li(cb) - W_li(ca)), 4), search=res)
        w.write(json.dumps(r) + "\n")
eng.quit()
