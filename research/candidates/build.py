"""Candidates 2026 (Open + Women, Lichess broadcasts BLA70Vds, xj4qM8Nw): every move with a broadcast %eval before and after.
Loss = max(0, W(before) - W(after)) for the mover, W = label curve (as training), mate = +-100000 cp."""
import json, re, sys
from pathlib import Path
import chess.pgn
D = Path(__file__).parent
W = lambda cp: 50 + 50 * (2 / (1 + 10 ** (-cp / 400)) - 1)
def cp_of(s):
    s = s.strip()
    if s.startswith("#"): return 100000 if not s[1:].startswith("-") else -100000
    return float(s) * 100
rows = []
for tid, section in (("BLA70Vds", "Open"), ("xj4qM8Nw", "Women")):
    with open(D / "raw" / f"{tid}.pgn") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            h = g.headers; rnd = int(h.get("Round", "0").split(".")[0]); prev = None; b = g.board(); ply = 0
            for node in g.mainline():
                m = re.search(r"\[%eval ([^\]]+)\]", node.comment or ""); after = cp_of(m.group(1)) if m else None
                if prev is not None and after is not None:
                    white = b.turn == chess.WHITE; sgn = 1 if white else -1
                    loss = max(0.0, W(sgn * prev) - W(sgn * after))
                    rows.append(dict(section=section, round=rnd, game=f"{section}-R{rnd}-{h['White'].split(',')[0]}-{h['Black'].split(',')[0]}",
                                     ply=ply, mover=h["White"] if white else h["Black"], elo=int(h.get("WhiteElo" if white else "BlackElo", 0) or 0),
                                     fen=b.fen(), move=node.move.uci(), loss=round(loss, 4)))
                b.push(node.move); ply += 1; prev = after
with open(D / "positions.jsonl", "w") as w:
    for r in rows: w.write(json.dumps(r) + "\n")
print(len(rows), "moves;", len({r['game'] for r in rows}), "games")
