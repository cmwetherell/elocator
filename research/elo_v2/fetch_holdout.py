"""Temporal holdout: stream the start of a later Lichess month and build records in the March raw format.

    curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst | zstd -dc | \
        python3 research/elo_v2/fetch_holdout.py --n-games 60000 --out research/elo_v2/cache/holdout/oct_raw.jsonl.zst

Keeps games with %eval annotations, extracts per-move Win% loss exactly as src/elocator/lichess_gather.py does,
and stores the v1 ensemble scores (same models) so the v1 fast path works. Stops after --n-games kept games
(closing the pipe ends the download). Then: build_moves.py --raw <out> --out-prefix oct_ ; holdout_eval.py.
"""
import argparse, io, json, sys, time
from pathlib import Path
import chess.pgn, zstandard as zstd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/elocator"))


def pgn_games(stream):
    buf = []
    for line in stream:
        if line.startswith("[Event ") and buf:
            yield "".join(buf); buf = []
        buf.append(line)
    if buf:
        yield "".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-games", type=int, default=60000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import lichess_gather as lg
    models = lg.load_ensemble()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    w = zstd.ZstdCompressor(level=3).stream_writer(open(out, "wb"))
    t0 = time.time(); scanned = kept = 0
    pending = []

    def flush():
        fens = [m["fen_before"] for _, mv in pending for m in mv]
        preds = lg.batch_ensemble_predict(fens, *models, batch_size=1024)
        k = 0
        for h, mv in pending:
            for m in mv:
                e = preds[k]; k += 1
                m.update(ensemble=round(e["ensemble"], 4), complexity=e["complexity"], sd_raw=round(e["sd_raw"], 4),
                         attn_raw=round(e["attn_raw"], 4), mlp_raw=round(e["mlp_raw"], 4))
            w.write((json.dumps({"headers": h, "moves": mv}) + "\n").encode())
        pending.clear()

    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    for text in pgn_games(stdin):
        scanned += 1
        if "%eval" not in text:
            continue
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            continue
        mv = lg.extract_evals_from_game(game)
        if mv is None:
            continue
        pending.append((dict(game.headers), mv)); kept += 1
        if len(pending) >= 500:
            flush()
            print(f"  scanned {scanned:,} kept {kept:,} ({time.time() - t0:.0f}s)", flush=True)
        if kept >= a.n_games:
            break
    if pending:
        flush()
    w.close()
    print(f"done: scanned {scanned:,}, kept {kept:,} games with evals ({time.time() - t0:.0f}s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
