"""The v2 neural network: a 13-member seed/recipe ensemble of side-to-move ResNets (EXP-20261206-nn-search).

Inference-only copy of research/nn_search/{encode.py, train_nn.py, infer.py}. Every member in `nn_ens13` uses the
same recipe (arch resnet, planes full, feats both, loss tweedie, frame stm, 128 channels x 6 blocks), so only that
path is kept; anything else is rejected at load time. Members are combined as the geometric mean of their
predictions (mean of log predictions, each clamped at 1e-4), exactly as `infer.Scorer.score` does.

Board-only: `encode` reads piece placement, side to move, castling rights and the en passant square; the 42 board
features are feats_v2 without `fullmove`.
"""
import json
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- encoder (research/nn_search/encode.py)
def _bits(masks):
    a = np.array(masks, dtype="<u8").view(np.uint8).reshape(-1, 8)
    return np.unpackbits(a, axis=1, bitorder="little")  # (k, 64)


def enc(fen):
    b = chess.Board(fen)
    stm_white = int(b.turn == chess.WHITE)
    if not stm_white:
        b = b.mirror()
    sq = np.zeros(64, np.uint8)
    masks, groups = [], []
    for s, p in b.piece_map().items():
        code = p.piece_type + (0 if p.color == chess.WHITE else 6)
        sq[s] = code
        masks.append(int(b.attacks_mask(s))); groups.append(code - 1)
    att = np.zeros((12, 64), np.uint8)
    if masks:
        np.add.at(att, np.array(groups), _bits(masks))
    leg = np.zeros((2, 64), np.uint8)
    for m in b.legal_moves:
        leg[0, m.from_square] += 1; leg[1, m.to_square] += 1
    cr = b.castling_rights
    meta = np.array([bool(cr & chess.BB_H1), bool(cr & chess.BB_A1), bool(cr & chess.BB_H8), bool(cr & chess.BB_A8),
                     64 if b.ep_square is None else b.ep_square, stm_white], np.uint8)
    return sq, att, leg, meta


def planes(sq, att, leg, meta):
    """train_nn.Data.batch for planes="full", frame="stm", hflip=False: (B, 32, 8, 8) float32."""
    B = sq.shape[0]
    pc = F.one_hot(sq.long(), 13)[..., 1:].float().transpose(1, 2)        # (B,12,64)
    cast = meta[:, :4].float()[:, :, None].expand(B, 4, 64)
    ep = F.one_hot(meta[:, 4].long(), 65)[:, :64].float()[:, None]
    stm = meta[:, 5].float()[:, None, None].expand(B, 1, 64)
    x = torch.cat([pc, cast, ep, stm, att.float() / 2, leg.float() / 4], 1)
    return x.view(B, -1, 8, 8)


# ---------------------------------------------------------------- model (research/nn_search/train_nn.py)
class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__(); self.a = nn.Linear(c, c // r); self.b = nn.Linear(c // r, 2 * c)

    def forward(self, x):
        s = self.b(F.relu(self.a(x.mean((2, 3)))))
        w, b = s.chunk(2, 1)
        return x * torch.sigmoid(w)[..., None, None] + b[..., None, None]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(c); self.se = SE(c)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.se(self.b2(self.c2(h))))


class Head(nn.Module):
    def __init__(self, emb, nf, feats, nout, drop):
        super().__init__()
        self.feats = feats
        fin = nf if feats in ("in", "both") else 0
        self.mlp = nn.Sequential(nn.Linear(emb + fin, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Dropout(drop), nn.Linear(128, nout))
        self.aux = nn.Linear(emb, nf) if feats in ("aux", "both") else None  # auxiliary target; unused at inference

    def forward(self, e, f):
        h = torch.cat([e, f], 1) if self.feats in ("in", "both") else e
        return self.mlp(h)


class ResNet(nn.Module):
    def __init__(self, cin, ch, nb, nf, feats, nout, drop):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.tower = nn.Sequential(*[Block(ch) for _ in range(nb)])
        self.red = nn.Sequential(nn.Conv2d(ch, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.emb = nn.Sequential(nn.Flatten(), nn.Linear(32 * 64, 256), nn.ReLU())
        self.head = Head(256, nf, feats, nout, drop)

    def forward(self, x, f):
        return self.head(self.emb(self.red(self.tower(self.stem(x)))), f)


_RECIPE = dict(arch="resnet", planes="full", feats="both", loss="tweedie", frame="stm", pool="spatial", offset=0)


class NNEnsemble:
    """Loads every <name>.json/<name>.pt pair in `model_dir` plus feats42_norm.npz."""

    def __init__(self, model_dir):
        md = Path(model_dir)
        z = np.load(md / "feats42_norm.npz"); self.mu, self.sd = z["mu"], z["sd"]
        self.members = []
        for js in sorted(md.glob("*.json")):
            a = json.load(open(js))["args"]
            bad = {k: a.get(k, v) for k, v in _RECIPE.items() if a.get(k, v) != v}
            if bad:
                raise ValueError(f"{js.name}: unsupported recipe {bad}")
            m = ResNet(32, a["ch"], a["blocks"], 42, "both", 1, a["drop"])
            m.load_state_dict(torch.load(js.with_suffix(".pt"), map_location="cpu"))
            self.members.append((js.stem, m.eval()))
        if not self.members:
            raise FileNotFoundError(f"no checkpoints in {md}")

    @torch.no_grad()
    def score(self, encs, f42, bs=256):
        """encs: list of enc() tuples; f42: (N, 42) float32 raw feats_v2[1:]. Returns (N,) predicted Win% loss."""
        f = torch.from_numpy(((np.asarray(f42, np.float32) - self.mu) / self.sd).astype(np.float32))
        sq, att, leg, meta = (torch.from_numpy(np.stack([e[k] for e in encs])) for k in range(4))
        out = []
        for i in range(0, len(encs), bs):
            x = planes(sq[i:i + bs], att[i:i + bs], leg[i:i + bs], meta[i:i + bs]); fb = f[i:i + bs]
            logs = [torch.log(torch.exp(m(x, fb)[:, 0].float().clamp(-12, 6)).clamp(min=1e-4)) for _, m in self.members]
            out.append(torch.exp(torch.stack(logs).mean(0)).numpy())
        return np.concatenate(out)
