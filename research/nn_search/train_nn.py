"""NN trainer for the Elocator move-difficulty search (research/nn_search). Board-only inputs.

Data (from prep_data.py): data/enc.npz (encode.py), data/feats42.npy (feats_v2 minus fullmove), data/y.npy,
data/split_v1.npz (harness split). Everything is put on the device as uint8/float16 and batches are built there.

Input planes (side-to-move frame, [C, 8 ranks, 8 files]):
  basic: 12 piece planes, 4 castling planes, 1 EP-square plane, 1 original-side-to-move plane      (18)
  full : basic + 12 attack-count planes (by piece type and side, /2) + 2 legal-move from/to planes (/4) (32)
Feature vector (feats42, standardized on train): `--feats in` concatenates it into the head; `--feats aux`
predicts it from the trunk as an auxiliary target; `--feats both`; `--feats none`.
`--sf-file sf31.npy` (EXP-20261208-nn-sf) appends the 31 Stockfish search features to that vector (73 wide):
NaN -> per-column fill, then (x - mu) / sd, both from <stem>_norm.npz in --data (build_data_v3.py).
`--final-fp32 1`: after training, the selected epoch's val/test preds are recomputed in fp32 (no autocast, no TF32,
fp32 features) -> preds/<name>_fp32.npz, so the saved predictions equal what fp32 CPU inference serves.
Augmentation: horizontal mirror only for positions with no castling rights (`--hflip`).
Losses: tweedie (log link, p=1.5), mse, hurdle (BCE on y>0.1 + gamma deviance on the positives).
Selection: best val Spearman over epochs (EMA weights); val/test preds of that epoch go to preds/<name>.npz.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr

D = Path(__file__).resolve().parent


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, dev, ddir, split_file="split_v1.npz", y_file="y.npy", sf_file=""):
        z = np.load(ddir / "enc.npz")
        self.sq = torch.from_numpy(z["sq"]).to(dev)                      # (N,64) u8
        self.att = torch.from_numpy(z["att"]).to(dev)                    # (N,12,64)
        self.leg = torch.from_numpy(z["leg"]).to(dev)                    # (N,2,64)
        self.meta = torch.from_numpy(z["meta"]).to(dev)                  # (N,6)
        s = np.load(ddir / split_file)
        self.tr, self.va, self.te = s["train"], s["val"], s["test"]
        self.w = s["w"].astype(np.float64) if "w" in s.files else None  # per-row training weight (dedup group size)
        f = np.load(ddir / "feats42.npy").astype(np.float32)
        mu, sd = f[self.tr].mean(0), f[self.tr].std(0) + 1e-6
        f = (f - mu) / sd
        if sf_file:  # Stockfish search features: fixed NaN fill + train mean/sd from build_data_v3.py
            nz = np.load(ddir / (Path(sf_file).stem + "_norm.npz"))
            s_ = np.load(ddir / sf_file).astype(np.float32)
            s_ = np.where(np.isnan(s_), nz["fill"], s_).astype(np.float32)
            f = np.concatenate([f, ((s_ - nz["mu"]) / nz["sd"]).astype(np.float32)], 1); del s_
        self.f32 = f  # fp32 copy (CPU) for --final-fp32
        self.f = torch.from_numpy(f).to(dev).half()
        self.y = torch.from_numpy(np.load(ddir / y_file).astype(np.float32)).to(dev)
        self.ynp = np.load(ddir / y_file)
        o = ddir / "gbm42_oof.npy"  # residual offset: log of the GBM's out-of-fold prediction
        self.off = torch.from_numpy(np.log(np.clip(np.load(o), 0.05, None)).astype(np.float32)).to(dev) if o.exists() else None

    def batch(self, idx, planes, hflip=False, frame="stm"):
        B = len(idx)
        sq = self.sq[idx].long()
        pc = F.one_hot(sq, 13)[..., 1:].float().transpose(1, 2)        # (B,12,64)
        m = self.meta[idx]
        cast = m[:, :4].float()[:, :, None].expand(B, 4, 64)
        ep = F.one_hot(m[:, 4].long(), 65)[:, :64].float()[:, None]
        stm = m[:, 5].float()[:, None, None].expand(B, 1, 64)
        xs = [pc, cast, ep, stm]
        if planes == "full":
            xs += [self.att[idx].float() / 2, self.leg[idx].float() / 4]
        x = torch.cat(xs, 1).view(B, -1, 8, 8)
        if frame == "abs":  # ablation: back to the White-absolute frame (v1 style) for Black-to-move rows
            perm = list(range(6, 12)) + list(range(6)) + [14, 15, 12, 13, 16, 17]
            if planes == "full": perm += list(range(24, 30)) + list(range(18, 24)) + [30, 31]
            blk = m[:, 5] == 0
            x = torch.where(blk[:, None, None, None], x[:, perm].flip(-2), x)
        if hflip:
            nocast = m[:, :4].sum(1) == 0
            flip = nocast & (torch.rand(B, device=x.device) < 0.5)
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        return x, self.f[idx].float(), self.y[idx]


# ---------------------------------------------------------------- models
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
    """Trunk embedding (+ optional feats) -> main output(s); optional aux feats prediction from the trunk only."""
    def __init__(self, emb, nf, feats, nout, drop):
        super().__init__()
        self.feats = feats
        fin = nf if feats in ("in", "both") else 0
        self.mlp = nn.Sequential(nn.Linear(emb + fin, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Dropout(drop), nn.Linear(128, nout))
        self.aux = nn.Linear(emb, nf) if feats in ("aux", "both") else None

    def forward(self, e, f):
        h = torch.cat([e, f], 1) if self.feats in ("in", "both") else e
        return self.mlp(h), (self.aux(e) if self.aux is not None else None)


class ResNet(nn.Module):
    def __init__(self, cin, ch, nb, nf, feats, nout, drop, pool="spatial"):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.tower = nn.Sequential(*[Block(ch) for _ in range(nb)])
        self.red = nn.Sequential(nn.Conv2d(ch, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.emb = nn.Sequential(nn.Flatten(), nn.Linear(32 * 64, 256), nn.ReLU())  # spatial head, no global pooling
        if pool == "gap":  # ablation: v1-style global average pooling
            self.red = nn.Identity(); self.emb = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, 256), nn.ReLU())
        self.head = Head(256, nf, feats, nout, drop)

    def forward(self, x, f):
        return self.head(self.emb(self.red(self.tower(self.stem(x)))), f)


class Transformer(nn.Module):
    def __init__(self, cin, d, nl, nf, feats, nout, drop, nh=8):
        super().__init__()
        self.inp = nn.Linear(cin, d); self.pos = nn.Parameter(torch.zeros(1, 64, d)); nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, nl); self.ln = nn.LayerNorm(d)
        self.emb = nn.Sequential(nn.Linear(64 * 32, 256), nn.ReLU()); self.red = nn.Linear(d, 32)
        self.head = Head(256 + d, nf, feats, nout, drop)

    def forward(self, x, f):
        t = x.flatten(2).transpose(1, 2)                                  # (B,64,C)
        h = self.ln(self.enc(self.inp(t) + self.pos))
        e = torch.cat([self.emb(F.relu(self.red(h)).flatten(1)), h.mean(1)], 1)
        return self.head(e, f)


class FeatMLP(nn.Module):
    def __init__(self, nf, nout, drop):
        super().__init__()
        self.head = Head(0, nf, "in", nout, drop)

    def forward(self, x, f):
        return self.head(f.new_zeros(len(f), 0), f)


# ---------------------------------------------------------------- losses
P = 1.5
ADT = torch.bfloat16


def wmean(l, w):
    return l.mean() if w is None else (l * w).sum() / w.sum()


def loss_fn(kind, out, y, w=None):
    if kind == "tweedie":
        eta = out[:, 0].float().clamp(-12, 6)
        return wmean(-y * torch.exp((1 - P) * eta) / (1 - P) + torch.exp((2 - P) * eta) / (2 - P), w)
    if kind == "mse":
        return wmean((out[:, 0].float() - y) ** 2, w)
    if kind == "hurdle":
        z, m = out[:, 0].float(), out[:, 1].float().clamp(-8, 6)
        pos = (y > 0.1).float()
        ww = torch.ones_like(y) if w is None else w
        bce = wmean(F.binary_cross_entropy_with_logits(z, pos, reduction="none"), w)
        gam = ((y / torch.exp(m) + m) * pos * ww).sum() / (pos * ww).sum().clamp(min=1e-6)
        return bce + gam
    raise ValueError(kind)


def score(kind, out):
    if kind == "tweedie":
        return torch.exp(out[:, 0].float().clamp(-12, 6))  # mu
    if kind == "mse":
        return out[:, 0].float()
    return torch.sigmoid(out[:, 0].float()) * torch.exp(out[:, 1].float().clamp(-8, 6))  # P(pos) * E[y|pos]


# ---------------------------------------------------------------- train
def predict(model, data, idx, a, bs=4096):
    model.eval(); outs = []
    with torch.no_grad(), torch.autocast(data.y.device.type, dtype=ADT, enabled=bool(a.amp)):
        for i in range(0, len(idx), bs):
            j = torch.as_tensor(idx[i:i + bs], device=data.y.device)
            x, f, _ = data.batch(j, a.planes, frame=a.frame)
            o = model(x, f)[0].float()
            if a.offset: o = o + data.off[j][:, None]
            outs.append(score(a.loss, o).float().cpu())
    model.train()
    return torch.cat(outs).numpy()


def metrics(p, y):
    order = np.argsort(p, kind="stable"); dec = np.array_split(y[order], 10)
    return dict(spearman=float(spearmanr(p, y)[0]), pearson=float(np.corrcoef(p, y)[0, 1]),
                lift=float(dec[-1].mean() / dec[0].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arch", default="resnet", choices=["resnet", "transformer", "featmlp"])
    ap.add_argument("--planes", default="full", choices=["basic", "full"]); ap.add_argument("--feats", default="in", choices=["none", "in", "aux", "both"])
    ap.add_argument("--loss", default="tweedie", choices=["tweedie", "mse", "hurdle"]); ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=6); ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--drop", type=float, default=0.2); ap.add_argument("--aux-w", type=float, default=0.1)
    ap.add_argument("--hflip", type=int, default=1); ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--amp", type=int, default=1); ap.add_argument("--data", default=str(D / "data"))
    ap.add_argument("--out", default=str(D)); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--frame", default="stm", choices=["stm", "abs"]); ap.add_argument("--pool", default="spatial", choices=["spatial", "gap"])
    ap.add_argument("--split-file", default="split_v1.npz", help="split npz inside --data (train/val/test indices)")
    ap.add_argument("--y-file", default="y.npy", help="label array inside --data")
    ap.add_argument("--offset", type=int, default=0, help="residual on log(GBM OOF pred); tweedie only")
    ap.add_argument("--sf-file", default="", help="Stockfish feature array inside --data, appended to feats42 (see docstring)")
    ap.add_argument("--final-fp32", type=int, default=0, help="recompute the selected epoch's val/test preds in fp32")
    ap.add_argument("--weights", default="none", choices=["none", "repeat", "loss"],
                    help="per-row train weights split['w'] (dedup group size). repeat: each epoch's shuffle holds row i w_i times "
                         "(integer w; stochastic rounding otherwise), so a collapsed duplicate counts as often as it was played; "
                         "loss: per-batch weighted mean of the loss. Val/test are always unweighted.")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev != "cuda": a.amp = 0
    global ADT
    ADT = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=bool(a.amp) and ADT == torch.float16)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(parents=True, exist_ok=True)
    data = Data(dev, Path(a.data), a.split_file, a.y_file, a.sf_file)
    tr = data.tr
    if a.frac < 1:  # nested subsets: fixed permutation (seed 2026), take a prefix
        tr = np.random.default_rng(2026).permutation(tr)[: int(round(a.frac * len(tr)))]
    wtr = None
    if a.weights != "none":
        assert data.w is not None, "--weights needs a split file with 'w'"
        wtr = data.w[tr]; assert (wtr > 0).all()
        wt_dev = torch.as_tensor(data.w, dtype=torch.float32, device=dev)

    def epoch_index():
        if a.weights != "repeat": return np.random.permutation(tr)
        k = np.floor(wtr).astype(np.int64); k += np.random.random(len(wtr)) < (wtr - k)  # exact for integer w
        return np.random.permutation(np.repeat(tr, k))
    nf = data.f.shape[1]; cin = 18 if a.planes == "basic" else 32
    nout = 2 if a.loss == "hurdle" else 1
    if a.arch == "resnet": model = ResNet(cin, a.ch, a.blocks, nf, a.feats, nout, a.drop, a.pool)
    elif a.arch == "transformer": model = Transformer(cin, a.d, a.layers, nf, a.feats, nout, a.drop)
    else: model = FeatMLP(nf, nout, a.drop)
    model.to(dev)
    with torch.no_grad():  # start at the mean
        last = model.head.mlp[-1]; ym = float(np.average(data.ynp[tr], weights=wtr))
        if a.offset: last.weight.mul_(0.1); last.bias.zero_()
        elif a.loss == "tweedie": last.bias.fill_(math.log(ym))
        elif a.loss == "mse": last.bias.fill_(ym)
        else: last.bias.copy_(torch.tensor([0.3, math.log(ym / 0.58)]))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim < 2 or "pos" in n_ else decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.99))
    n_ep = int(round(wtr.sum())) if a.weights == "repeat" else len(tr)  # rows per epoch
    spe = n_ep // a.bs; total = spe * a.epochs; warm = min(1000, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    nparams = sum(p.numel() for p in model.parameters())
    log = dict(args=vars(a), n_train=len(tr), rows_per_epoch=n_ep, params=nparams, device=dev, epochs=[])
    if wtr is not None: log.update(w_sum=float(wtr.sum()), w_max=float(wtr.max()), n_w_gt1=int((wtr > 1).sum()))
    print(f"[{a.name}] dev={dev} params={nparams:,} n_train={len(tr):,} rows/epoch={n_ep:,} steps/epoch={spe} weights={a.weights}", flush=True)
    yv, yt = data.ynp[data.va], data.ynp[data.te]
    best = (-1, None); step = 0; t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.as_tensor(epoch_index(), device=dev); run = 0.0
        for i in range(spe):
            j = perm[i * a.bs:(i + 1) * a.bs]
            x, f, y = data.batch(j, a.planes, hflip=bool(a.hflip), frame=a.frame)
            with torch.autocast("cuda", dtype=ADT, enabled=bool(a.amp)):
                o, aux = model(x, f)
            if a.offset: o = o.float() + data.off[j][:, None]
            wb = wt_dev[j] if a.weights == "loss" else None
            loss = loss_fn(a.loss, o, y, wb)
            if aux is not None:
                loss = loss + a.aux_w * wmean(((aux.float() - f) ** 2).mean(1), wb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); ema.update_parameters(model)
            run += loss.item() if i % 50 == 0 else 0; step += 1
            if a.max_steps and step >= a.max_steps: break
        pv = predict(ema.module, data, data.va, a); mv = metrics(pv, yv)
        row = dict(epoch=ep + 1, train_loss=run / max(1, spe // 50), sec=time.time() - t0, **{f"val_{k}": v for k, v in mv.items()})
        log["epochs"].append(row); print(json.dumps(row), flush=True)
        if mv["spearman"] > best[0]:
            pt = predict(ema.module, data, data.te, a)
            best = (mv["spearman"], ep + 1)
            np.savez(out / "preds" / f"{a.name}.npz", val=pv.astype(np.float32), test=pt.astype(np.float32))
            torch.save(ema.module.state_dict(), out / "logs" / f"{a.name}.pt")
        if a.max_steps and step >= a.max_steps: break
    log.update(best_val_spearman=best[0], best_epoch=best[1], minutes=(time.time() - t0) / 60)
    if a.final_fp32:
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
        m32 = ema.module; m32.load_state_dict(torch.load(out / "logs" / f"{a.name}.pt", map_location=dev)); m32.float()
        data.f = torch.from_numpy(data.f32).to(dev); a.amp = 0
        pv, pt = predict(m32, data, data.va, a), predict(m32, data, data.te, a)
        np.savez(out / "preds" / f"{a.name}_fp32.npz", val=pv.astype(np.float32), test=pt.astype(np.float32))
        pa = np.load(out / "preds" / f"{a.name}.npz")["val"]
        log.update(fp32_val=metrics(pv, yv), fp32_vs_amp_val_max_rel=float(np.abs(pv / pa - 1).max()))
        print(f"[{a.name}] fp32 re-prediction: val spearman {log['fp32_val']['spearman']:.4f}, "
              f"max rel diff vs amp preds {log['fp32_vs_amp_val_max_rel']:.2e}", flush=True)
    json.dump(log, open(out / "logs" / f"{a.name}.json", "w"), indent=1)
    print(f"[{a.name}] best val spearman {best[0]:.4f} at epoch {best[1]} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
