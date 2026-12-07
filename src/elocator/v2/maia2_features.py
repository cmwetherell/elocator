"""Maia-2 (rapid) board-only features: 53 floats per position (EXP-20261206-maia2).

Inference copy of research/maia2/extract.py (`encode`, `trunk`, `head`, `policy`, `batch_features`) on top of the
vendored model in maia2_model.py. Elo is a categorical input; we use self = opponent at the buckets <1100 (fed
1000), 1500-1599 (1500) and >=2000 (2000). The CNN trunk does not depend on Elo, so it runs once per position.
Black-to-move boards are mirrored (as Maia-2 does); FEN move counters are never read.
"""
import numpy as np
import torch
import chess

from .maia2_model import MAIA2Model, board_to_tensor, create_elo_dict, get_all_possible_moves, map_to_category

ELOS = [1000, 1500, 2000]
NPCA = 32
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


def load_model(weights_path):
    m = MAIA2Model(len(ALL_MOVES), ELO_DICT)
    m.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return m.eval()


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
def batch_features(m, boards, legal, pca):
    """boards (B,18,8,8), legal (B,1880) bool, pca = (mu, W) tensors. Returns (B, 53) float32."""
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
    Fm = torch.stack(cols, 1)
    mu, W = pca
    Fm = torch.cat([Fm, (emb - mu) @ W], 1)
    return Fm.float().cpu().numpy()
