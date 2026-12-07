"""Unique pre-move positions (first 4 FEN fields; counters dropped) in the Lichess raw game data, in first-seen order."""
import io, json, sys, time
import zstandard as zstd
src, out = sys.argv[1], sys.argv[2]
seen = {}; t0 = time.time(); n = 0
with open(src, "rb") as fh:
    for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
        for m in json.loads(line)["moves"]:
            k = " ".join(m["fen_before"].split()[:4]); n += 1
            if k not in seen: seen[k] = len(seen)
with open(out, "w") as f:
    for k in seen: f.write(k + " 0 1\n")
print(f"{n} moves, {len(seen)} unique positions in {time.time()-t0:.0f}s")
