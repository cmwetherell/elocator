"""Pull games from CaissaBase for the OTB fair-play screen: every game of the target players (Hans Niemann; and, as a
benchmark, players sanctioned for OTB engine use: Igors Rausis, Gaioz Nigalidze; and Borislav Ivanov, banned by the
Bulgarian federation) plus a random reference sample of 2015-2023 games with both players rated 2200-2800.
Writes games.jsonl: {id, white, black, welo, belo, date, event, result, target_side, moves (uci list)}."""
import io, json, random, re, subprocess, sys
import chess.pgn
TARGETS = {"niemann": re.compile(r"^Niemann, Hans"), "rausis": re.compile(r"^Rausis, Igor"),
           "nigalidze": re.compile(r"^Nigalidze, Gaioz"), "ivanov_b": re.compile(r"^Ivanov, Borislav")}
REF_N = 7000
rng = random.Random(0)
p = subprocess.Popen(["zstdcat", sys.argv[1]], stdout=subprocess.PIPE, text=True, errors="replace")
out = open(sys.argv[2], "w"); buf = []; n = nt = 0; ref_seen = 0; reservoir = []
def flush(text):
    global n, nt, ref_seen
    h = dict(re.findall(r'^\[(\w+) "(.*)"\]$', text, re.M)); n += 1
    w, b = h.get("White", ""), h.get("Black", "")
    tag = [(k, side) for k, rx in TARGETS.items() for side, nm in (("w", w), ("b", b)) if rx.match(nm)]
    if tag:
        nt += 1; emit(text, h, tag); return
    try: we, be, yr = int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0)), int(h.get("Date", "0")[:4])
    except ValueError: return
    if 2200 <= we <= 2800 and 2200 <= be <= 2800 and 2015 <= yr <= 2023:
        ref_seen += 1
        if len(reservoir) < REF_N: reservoir.append(text)
        else:
            j = rng.randrange(ref_seen)
            if j < REF_N: reservoir[j] = text
def emit(text, h, tag):
    g = chess.pgn.read_game(io.StringIO(text))
    if g is None: return
    mv = [m.uci() for m in g.mainline_moves()]
    if len(mv) < 20: return
    out.write(json.dumps(dict(id=f"{h.get('Date')}|{h.get('White')}|{h.get('Black')}|{h.get('Round')}", white=h.get("White"), black=h.get("Black"),
        welo=h.get("WhiteElo"), belo=h.get("BlackElo"), date=h.get("Date"), event=h.get("Event"), site=h.get("Site"), result=h.get("Result"),
        group=[t[0] for t in tag] if tag else ["ref"], sides=[t[1] for t in tag] if tag else ["w", "b"], moves=mv)) + "\n")
for line in p.stdout:
    if line.startswith("[Event ") and buf:
        flush("".join(buf)); buf = []
    buf.append(line)
if buf: flush("".join(buf))
for t in reservoir:
    h = dict(re.findall(r'^\[(\w+) "(.*)"\]$', t, re.M)); emit(t, h, None)
print(f"scanned {n:,} games; target games {nt:,}; reference pool {ref_seen:,}, sampled {len(reservoir):,}")
