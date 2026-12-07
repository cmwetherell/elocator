"""Engine-assisted reference: expected Win% loss under Maia-2's move distribution (NOT board-only).

Stages:
  maia   (venv python)   pick 3,000 test positions (seed 0), Maia-2 rapid policy at Elo >=2000, keep top moves
                         until >= 95% mass (cap 12); writes out/engine_maia.json and out/engine_subset.npz
  sf     (system python3) Stockfish depth 16, Threads=1, Hash 64 MB, 5 processes: root + each candidate move;
                         writes out/engine_sf.jsonl (resumable)
  score  (system python3) expected loss under two Win% curves, metrics on the subset for all methods
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SPLIT = ROOT / "research/harness/split_v1.npz"
SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"
N_SUB, MASS, CAP, DEPTH, NPROC = 3000, 0.95, 12, 16, 5
SF = "/opt/homebrew/bin/stockfish"
MATE = 100000  # as in src/elocator/sharded_eval.py


def subset():
    te = np.load(SPLIT)["test"]
    j = np.sort(np.random.default_rng(0).choice(len(te), N_SUB, replace=False))
    return j, te[j]


def stage_maia():
    import torch, chess
    sys.path.insert(0, str(HERE))
    import extract as X
    from maia2.utils import mirror_move
    j, rows = subset()
    np.savez(OUT / "engine_subset.npz", test_pos=j, rows=rows)
    allf = X.load_fens(); fens = [allf[r] for r in rows]
    res, lat = [], {}
    for devname in ("cpu", "mps"):
        dev = torch.device(devname); m = X.load_model(dev); t = []
        for k, fen in enumerate(fens):
            t0 = time.perf_counter()
            x, L = X.encode(fen)
            with torch.no_grad():
                logits, val, _ = X.head(m, X.trunk(m, x[None].to(dev)), 2000)
                _, p = X.policy(logits, L[None].to(dev))
                p = p[0].cpu().numpy()
            t.append(time.perf_counter() - t0)
            if devname == "cpu":
                order = np.argsort(-p); keep, cum = [], 0.0
                for i in order[:CAP]:
                    if p[i] <= 0: break
                    keep.append(int(i)); cum += float(p[i])
                    if cum >= MASS: break
                white = chess.Board(fen).turn
                mv = [X.ALL_MOVES[i] if white else mirror_move(X.ALL_MOVES[i]) for i in keep]
                b = chess.Board(fen); assert all(chess.Move.from_uci(u) in b.legal_moves for u in mv), fen
                res.append(dict(row=int(rows[k]), fen=fen, moves=mv, probs=[float(p[i]) for i in keep], covered=cum,
                                n_legal=b.legal_moves.count()))
        t = np.array(t[20:])  # drop warm-up
        lat[devname] = dict(median_ms=float(np.median(t) * 1000), mean_ms=float(t.mean() * 1000))
        print(devname, lat[devname], flush=True)
    json.dump(dict(positions=res, maia_latency_one_elo=lat), open(OUT / "engine_maia.json", "w"))
    cov = np.array([r["covered"] for r in res]); nm = np.array([len(r["moves"]) for r in res])
    print(f"covered mass mean {cov.mean():.4f} median {np.median(cov):.4f}; moves mean {nm.mean():.2f}; "
          f"hit cap with <95%: {(cov < MASS).mean():.3f}")


_eng = None


def _sf_init():
    global _eng
    import chess.engine
    _eng = chess.engine.SimpleEngine.popen_uci(SF)
    _eng.configure({"Threads": 1, "Hash": 64})


def _cp(info, mover):
    return info["score"].pov(mover).score(mate_score=MATE)


def _sf_one(r):
    import chess, chess.engine
    t0 = time.perf_counter()
    b = chess.Board(r["fen"]); mover = b.turn; lim = chess.engine.Limit(depth=DEPTH)
    cb = _cp(_eng.analyse(b, lim, game=r["row"]), mover)
    after = []
    for u in r["moves"]:
        b.push(chess.Move.from_uci(u))
        if b.is_checkmate():
            ca = MATE
        elif b.is_stalemate() or b.is_insufficient_material():
            ca = 0
        else:
            ca = _cp(_eng.analyse(b, lim, game=r["row"]), mover)
        after.append(ca); b.pop()
    return dict(row=r["row"], cp_before=cb, cp_after=after, sf_sec=time.perf_counter() - t0)


def stage_sf():
    from multiprocessing import Pool
    P = json.load(open(OUT / "engine_maia.json"))["positions"]
    outf = OUT / "engine_sf.jsonl"
    done = {json.loads(l)["row"] for l in open(outf)} if outf.exists() else set()
    todo = [r for r in P if r["row"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    t0 = time.time()
    with Pool(NPROC, initializer=_sf_init) as pool, open(outf, "a") as f:
        for k, res in enumerate(pool.imap_unordered(_sf_one, todo, chunksize=1)):
            f.write(json.dumps(res) + "\n"); f.flush()
            if (k + 1) % 100 == 0:
                print(f"{k+1}/{len(todo)} in {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"stockfish stage wall {(time.time()-t0)/60:.1f} min for {len(todo)} positions with {NPROC} procs")


def winp(cp, k):
    return 50 + 50 * (2 / (1 + np.exp(-k * np.asarray(cp, float))) - 1)


def stage_score():
    sys.path.insert(0, str(ROOT / "research/harness"))
    import harness as H
    from scipy.stats import spearmanr
    M = json.load(open(OUT / "engine_maia.json")); P = {r["row"]: r for r in M["positions"]}
    S = {json.loads(l)["row"]: json.loads(l) for l in open(OUT / "engine_sf.jsonl")}
    z = np.load(OUT / "engine_subset.npz"); j, rows = z["test_pos"], z["rows"]
    assert all(int(r) in S for r in rows), "stockfish stage incomplete"
    tr, va, te, y = H.load_split(); ys = y[rows]
    curves = {"lichess_k0.00368": 0.00368208, "label_400": math.log(10) / 400}
    preds, extra = {}, {}
    for cname, k in curves.items():
        el, eln, top = [], [], []
        for r in rows:
            p = np.array(P[int(r)]["probs"]); s = S[int(r)]
            loss = np.maximum(0, winp(s["cp_before"], k) - winp(s["cp_after"], k))
            el.append((p * loss).sum()); eln.append((p * loss).sum() / p.sum()); top.append(loss[0])
        preds[f"engine_EL[{cname}]"] = np.array(el)
        preds[f"engine_EL_renorm[{cname}]"] = np.array(eln)
        preds[f"engine_maia_top1_loss[{cname}]"] = np.array(top)
    for name in ("v1_deployed", "board42_gbm_ref", "board42_maia2_gbm", "maia2_only", "gbm_v3m_l511"):
        f = ROOT / f"research/harness/preds/{name}.npz"
        if f.exists():
            preds[name] = np.load(f)["test"][j].astype(float)
    rowsout = {}
    for name, p in preds.items():
        rowsout[name] = H.rank_metrics(p, ys)
        print(f"{name:40s} " + " ".join(f"{a}={b:.4f}" for a, b in rowsout[name].items()))
    cov = np.array([P[int(r)]["covered"] for r in rows]); nm = np.array([len(P[int(r)]["moves"]) for r in rows])
    sfs = np.array([S[int(r)]["sf_sec"] for r in rows])
    summ = dict(n=len(rows), covered_mean=float(cov.mean()), covered_median=float(np.median(cov)),
                covered_min=float(cov.min()), frac_cap_below_95=float((cov < MASS).mean()), moves_mean=float(nm.mean()),
                sf_sec_per_position_mean=float(sfs.mean()), sf_sec_per_position_median=float(np.median(sfs)),
                sf_evals_per_position_mean=float(1 + nm.mean()), maia_latency_one_elo=M["maia_latency_one_elo"])
    print(json.dumps(summ, indent=1))
    # paired bootstrap on the subset: engine EL vs the best board-only model
    boots = {}
    for a in [f"engine_EL{v}[{c}]" for c in curves for v in ("", "_renorm")]:
        for b in ("board42_maia2_gbm", "gbm_v3m_l511", "board42_gbm_ref", "v1_deployed"):
            if b in preds:
                boots[f"{a} - {b}"] = H.paired_boot(preds[a], preds[b], ys, n=1000)
                print(a, "-", b, boots[f"{a} - {b}"])
    json.dump(dict(metrics=rowsout, summary=summ, paired_boot=boots), open(OUT / "engine_ref_results.json", "w"), indent=1)


if __name__ == "__main__":
    dict(maia=stage_maia, sf=stage_sf, score=stage_score)[sys.argv[1]]()
