"""Maia-2 (rapid) board-only features for the Elocator D20 dataset.

Run with the isolated venv:  research/maia2/.venv/bin/python research/maia2/extract.py {bench,fit_pca,run,merge}

Board-only: Maia-2's encoder (maia2.utils.board_to_tensor) reads only piece placement, side to move,
castling rights and the en-passant square; Black-to-move positions are mirrored. The FEN move counters
are never read. Elo is a categorical conditioning input (buckets <1100, 1100-1199, ..., 1900-1999, >=2000),
so 2000 and 2400 are the same input. We use self = opponent Elo at three buckets: <1100 (we feed 1000),
1500-1599 (1500) and >=2000 (2000).

The CNN trunk does not depend on Elo, so it runs once per position; the transformer and heads run once per
Elo bucket. `check` verifies this decomposition against model.forward.

Features per Elo e in {1000, 1500, 2000} (mover's perspective):
  ent_e     policy entropy (nats) over legal moves
  top1_e    probability of the most likely move
  top3_e    probability mass of the three most likely moves
  n90_e     number of moves needed to cover 90% of the mass
  val_e     raw value-head output (about -1..1, mover's perspective; maia2 maps v/2+0.5 to a win prob)
Cross-Elo:
  kl_2000_1000, kl_2000_1500   KL(p_2000 || p_e)
  top1diff_2000_1000           top1_2000 - top1_1000
  agree_2000_1000              argmax at 2000 == argmax at 1000
  p1000_at_top2000             probability the 1000 model gives to the 2000 model's top move
  valdiff_2000_1000            val_2000 - val_1000
Embedding: 1024-d penultimate layer (after last_ln) at Elo 2000, PCA to 32 dims (PCA fitted on 40,000
random train positions, seed 0).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch, chess
from maia2 import model as maia_model
from maia2.utils import board_to_tensor, get_all_possible_moves, create_elo_dict, map_to_category

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "data/eval_d20_t10s/train_dedup_final.jsonl"
SPLIT = ROOT / "research/harness/split_v1.npz"
OUT = HERE / "out"
CHUNKS = OUT / "chunks"
ELOS = [1000, 1500, 2000]
NPCA = 32
BATCH = 1024
NWORK = 4  # + main process = 5 processes

ALL_MOVES = get_all_possible_moves()
MOVE_IDX = {m: i for i, m in enumerate(ALL_MOVES)}
ELO_DICT = create_elo_dict()
NAMES = ([f"{k}_{e}" for e in ELOS for k in ("ent", "top1", "top3", "n90", "val")]
         + ["kl_2000_1000", "kl_2000_1500", "top1diff_2000_1000", "agree_2000_1000", "p1000_at_top2000",
            "valdiff_2000_1000"] + [f"pca{i}" for i in range(NPCA)])


def encode(fen):
    b = chess.Board(fen)
    if not b.turn:
        b = b.mirror()
    x = board_to_tensor(b)
    legal = np.zeros(len(ALL_MOVES), np.bool_)
    legal[[MOVE_IDX[m.uci()] for m in b.legal_moves]] = True
    return x, torch.from_numpy(legal)


class DS(torch.utils.data.Dataset):
    def __init__(self, fens): self.fens = fens
    def __len__(self): return len(self.fens)
    def __getitem__(self, i): return encode(self.fens[i])


def load_fens():
    return [json.loads(l)["fen"] for l in open(SRC)]


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(dev):
    m = maia_model.from_pretrained(type="rapid", device="cpu", save_root=str(HERE / "models"))
    return m.to(dev).eval()


@torch.no_grad()
def trunk(m, boards):
    B = boards.size(0)
    e = m.chess_cnn(boards.view(B, m.cfg.input_channels, 8, 8))
    x = m.to_patch_embedding(e.view(B, e.size(1), 64))
    return x + m.pos_embedding


@torch.no_grad()
def head(m, x0, elo):
    B = x0.size(0)
    c = torch.full((B,), map_to_category(elo, ELO_DICT), dtype=torch.long, device=x0.device)
    ee = m.elo_embedding(c)
    h = m.last_ln(m.transformer(x0, torch.cat((ee, ee), dim=1)).mean(dim=1))
    logits = m.fc_1(h)
    val = m.fc_3(torch.relu(m.fc_3_1(h))).squeeze(-1)
    return logits, val, h


def policy(logits, legal):
    lp = torch.log_softmax(logits.masked_fill(~legal, float("-inf")), dim=-1)
    return lp, lp.exp()


@torch.no_grad()
def batch_features(m, boards, legal, pca=None):
    x0 = trunk(m, boards)
    out, lps, ps = {}, {}, {}
    emb = None
    for e in ELOS:
        logits, val, h = head(m, x0, e)
        lp, p = policy(logits, legal)
        lps[e], ps[e] = lp, p
        plogp = torch.where(legal, p * lp, torch.zeros_like(p))
        sp, _ = torch.sort(p, dim=-1, descending=True)
        cs = sp.cumsum(-1)
        nleg = legal.sum(-1)
        out[f"ent_{e}"] = -plogp.sum(-1)
        out[f"top1_{e}"] = sp[:, 0]
        out[f"top3_{e}"] = cs[:, 2]
        out[f"n90_{e}"] = torch.minimum((cs < 0.9).sum(-1) + 1, nleg).float()
        out[f"val_{e}"] = val
        if e == 2000:
            emb = h
    def kl(a, b):
        return torch.where(legal, ps[a] * (lps[a] - lps[b]), torch.zeros_like(ps[a])).sum(-1)
    out["kl_2000_1000"] = kl(2000, 1000)
    out["kl_2000_1500"] = kl(2000, 1500)
    out["top1diff_2000_1000"] = out["top1_2000"] - out["top1_1000"]
    a_hi, a_lo = ps[2000].argmax(-1), ps[1000].argmax(-1)
    out["agree_2000_1000"] = (a_hi == a_lo).float()
    out["p1000_at_top2000"] = ps[1000].gather(1, a_hi[:, None])[:, 0]
    out["valdiff_2000_1000"] = out["val_2000"] - out["val_1000"]
    cols = [out[n] for n in NAMES if not n.startswith("pca")]
    F = torch.stack(cols, 1)
    if pca is not None:
        mu, W = pca
        F = torch.cat([F, (emb - mu) @ W], 1)
    return F.float().cpu().numpy(), emb


def loader(fens, nwork=NWORK):
    return torch.utils.data.DataLoader(DS(fens), batch_size=BATCH, shuffle=False, num_workers=nwork,
                                       persistent_workers=False, prefetch_factor=4 if nwork else None)


def cmd_check():
    dev = device(); m = load_model(dev); fens = load_fens()[:512]
    xs, ls = zip(*[encode(f) for f in fens]); b = torch.stack(xs).to(dev); L = torch.stack(ls).to(dev)
    with torch.no_grad():
        for e in ELOS:
            c = torch.full((len(fens),), map_to_category(e, ELO_DICT), dtype=torch.long, device=dev)
            lm, _, v = m(b, c, c)
            l2, v2, _ = head(m, trunk(m, b), e)
            print(e, "max |dlogit|", (lm - l2).abs().max().item(), "max |dval|", (v - v2).abs().max().item())
    # cross-check one position against the package's own inference
    from maia2 import inference
    prep = inference.prepare()
    mp, wp = inference.inference_each(m, prep, fens[0], 2000, 2000)
    _, p = policy(head(m, trunk(m, b[:1]), 2000)[0], L[:1])
    print("package top move prob", next(iter(mp.values())), "ours", round(p.max().item(), 4))


def cmd_bench(n=20480):
    dev = device(); m = load_model(dev)
    fens = load_fens(); rng = np.random.default_rng(1); fens = [fens[i] for i in rng.choice(len(fens), n, replace=False)]
    t0 = time.time(); k = 0
    for xs, L in loader(fens):
        batch_features(m, xs.to(dev), L.to(dev)); k += len(xs)
    torch.mps.synchronize() if dev.type == "mps" else None
    dt = time.time() - t0
    print(f"{k} positions in {dt:.1f}s = {k/dt:.0f}/s; full 1,182,286 would take {1182286/(k/dt)/3600:.2f} h")


def cmd_fit_pca(n=40000):
    dev = device(); m = load_model(dev)
    tr = np.load(SPLIT)["train"]; rng = np.random.default_rng(0); idx = np.sort(rng.choice(tr, n, replace=False))
    allf = load_fens(); fens = [allf[i] for i in idx]
    embs = []
    for xs, L in loader(fens):
        _, h = batch_features(m, xs.to(dev), L.to(dev)); embs.append(h.cpu().double())
    E = torch.cat(embs); mu = E.mean(0); U, S, V = torch.linalg.svd(E - mu, full_matrices=False)
    ev = (S ** 2) / (S ** 2).sum()
    np.savez(OUT / "pca.npz", mu=mu.numpy().astype(np.float32), W=V[:NPCA].T.numpy().astype(np.float32),
             explained=ev[:NPCA].numpy(), idx=idx)
    print(f"PCA fitted on {n}; explained variance of {NPCA} comps = {ev[:NPCA].sum():.3f}")


def cmd_run(rows_file, chunk=65536):
    dev = device(); m = load_model(dev)
    z = np.load(OUT / "pca.npz"); pca = (torch.from_numpy(z["mu"]).to(dev), torch.from_numpy(z["W"]).to(dev))
    rows = np.load(rows_file); allf = load_fens(); CHUNKS.mkdir(parents=True, exist_ok=True)
    nchunk = math.ceil(len(rows) / chunk); t_all = time.time()
    for c in range(nchunk):
        f = CHUNKS / f"part_{c:04d}.npy"
        if f.exists():
            continue
        r = rows[c * chunk:(c + 1) * chunk]; fens = [allf[i] for i in r]; parts = []; t0 = time.time()
        for xs, L in loader(fens):
            F, _ = batch_features(m, xs.to(dev), L.to(dev), pca); parts.append(F)
        np.save(str(f) + ".tmp.npy", np.concatenate(parts)); Path(str(f) + ".tmp.npy").rename(f)
        print(f"chunk {c+1}/{nchunk}: {len(r)} rows in {time.time()-t0:.0f}s (elapsed {(time.time()-t_all)/60:.1f} min)", flush=True)


def cmd_merge(rows_file):
    rows = np.load(rows_file); parts = sorted(CHUNKS.glob("part_*.npy"))
    F = np.concatenate([np.load(p) for p in parts]); assert len(F) == len(rows), (len(F), len(rows))
    N = sum(1 for _ in open(SRC))
    full = np.full((N, F.shape[1]), np.nan, np.float32); full[rows] = F
    np.save(OUT / "maia2_feats.npy", full)
    json.dump(NAMES, open(OUT / "maia2_feats.names.json", "w"))
    have = np.zeros(N, bool); have[rows] = True; np.save(OUT / "maia2_rows_mask.npy", have)
    print("wrote", full.shape, "covered rows", have.sum(), "nan in covered", np.isnan(F).sum())


if __name__ == "__main__":
    torch.set_num_threads(1)
    c = sys.argv[1]
    if c == "check": cmd_check()
    elif c == "bench": cmd_bench()
    elif c == "fit_pca": cmd_fit_pca()
    elif c == "run": cmd_run(sys.argv[2])
    elif c == "merge": cmd_merge(sys.argv[2])
