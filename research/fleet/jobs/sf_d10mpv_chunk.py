"""Fleet chunk (EXP-20261207-sfd10): Stockfish MultiPV-3 search to depth 10 on each FEN, 1 thread, 16 MB hash cleared
(ucinewgame) before every position so results do not depend on order, as at inference. Records the 3 lines at the end of
iterations 6, 8 and 10 of the same search (cheaper settings for free).
Also Stockfish's static evaluation ("static", cp mover's view, null in check).
Output JSONL per position: {"d6": {"cp": [...], "mv": [...]}, "d8": ..., "d10": ..., "nodes": {depth: nodes}};
cp from the mover's view, mate = +-(100000 - plies)."""
import json, re, subprocess, sys, time
import chess, chess.engine
src, out, sf = sys.argv[1], sys.argv[2], sys.argv[3]
DEPTHS = (6, 8, 10)
eng = chess.engine.SimpleEngine.popen_uci(sf); eng.configure({"Threads": 1, "Hash": 16}); ver = eng.id.get("name", "?")
raw = subprocess.Popen([sf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def static_eval(fen, me):
    """Stockfish's static evaluation (no search), 'Final evaluation' in pawns from White's side -> cp from the mover's view; None in check."""
    raw.stdin.write(f"position fen {fen}\neval\nisready\n"); v = None
    while True:
        l = raw.stdout.readline()
        if l.startswith("readyok"): return v
        m = re.match(r"Final evaluation\s+([+-]?[0-9.]+)", l)
        if m: v = round(float(m.group(1)) * 100) * (1 if me == chess.WHITE else -1)
t0 = time.time(); n = 0
with open(out + "/sfd10.jsonl", "w") as w:
    for line in open(src):
        fen = line.strip()
        if not fen: continue
        b = chess.Board(fen); me = b.turn; nl = b.legal_moves.count(); k = min(3, nl); rec = {"nodes": {}, "static": static_eval(fen, me)}
        if nl:
            cur = {}
            with eng.analysis(b, chess.engine.Limit(depth=max(DEPTHS)), multipv=3, game=object()) as an:
                for info in an:
                    d, m = info.get("depth"), info.get("multipv", 1)
                    if d is None or "score" not in info or "pv" not in info or info.get("upperbound") or info.get("lowerbound"): continue
                    cur.setdefault(d, {})[m] = (info["score"].pov(me).score(mate_score=100000), info["pv"][0].uci())
                    if d in DEPTHS and len(cur[d]) == k:
                        rec[f"d{d}"] = {"cp": [cur[d][j][0] for j in range(1, k + 1)], "mv": [cur[d][j][1] for j in range(1, k + 1)]}
                        rec["nodes"][d] = info.get("nodes", 0)
        w.write(json.dumps(rec, separators=(",", ":")) + "\n"); n += 1
eng.quit(); raw.stdin.write("quit\n")
json.dump({"n": n, "secs": round(time.time() - t0, 1), "sf": ver}, open(out + "/meta.json", "w"))
