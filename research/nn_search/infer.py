"""Score arbitrary FENs with a saved NN-search checkpoint (CPU or any torch device). Board-only: the FEN move
counters are ignored (feats_v2's fullmove column is dropped; encode.py never reads them).

  python3 infer.py MODEL_DIR "fen1" ["fen2" ...]          # prints predicted Win% loss per FEN
  from infer import Scorer; s = Scorer("research/nn_search/model/<name>"); s.score([fen, ...]) -> np.ndarray

MODEL_DIR holds: <name>.pt (EMA state_dict), <name>.json (training args/log), feats42_norm.npz (train mean/sd of
the 42 board features). Members of an ensemble are combined as the geometric mean (mean of log predictions).
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / "revision_2026-12"))
import encode, train_nn as T, feats_v2  # noqa: E402


class _Batch:  # minimal stand-in for train_nn.Data so the training batch builder is reused verbatim
    def __init__(self, sq, att, leg, meta, f):
        self.sq, self.att, self.leg, self.meta, self.f = sq, att, leg, meta, f
        self.y = torch.zeros(len(sq))


def build_model(a, nf=42):
    cin = 18 if a["planes"] == "basic" else 32; nout = 2 if a["loss"] == "hurdle" else 1
    if a["arch"] == "resnet":
        return T.ResNet(cin, a["ch"], a["blocks"], nf, a["feats"], nout, a["drop"], a.get("pool", "spatial"))
    if a["arch"] == "transformer":
        return T.Transformer(cin, a["d"], a["layers"], nf, a["feats"], nout, a["drop"])
    return T.FeatMLP(nf, nout, a["drop"])


class Scorer:
    def __init__(self, model_dir, device="cpu", threads=None):
        md = Path(model_dir); self.dev = device
        if threads: torch.set_num_threads(threads)
        z = np.load(md / "feats42_norm.npz"); self.mu, self.sd = z["mu"], z["sd"]
        self.members = []
        for js in sorted(md.glob("*.json")):
            a = json.load(open(js))["args"]
            m = build_model(a); m.load_state_dict(torch.load(js.with_suffix(".pt"), map_location="cpu")); m.to(device).eval()
            self.members.append((a, m))
        assert self.members, f"no checkpoints in {md}"

    def features(self, fens):
        enc = [encode.enc(f) for f in fens]
        sq, att, leg, meta = (torch.from_numpy(np.stack([e[k] for e in enc])).to(self.dev) for k in range(4))
        f42 = np.array([feats_v2.feats(f)[1:] for f in fens], np.float32)  # drop fullmove (index 0)
        f = torch.from_numpy((f42 - self.mu) / self.sd).to(self.dev)
        return _Batch(sq, att, leg, meta, f)

    @torch.no_grad()
    def score(self, fens, bs=1024):
        out = []
        for i in range(0, len(fens), bs):
            b = self.features(fens[i:i + bs]); idx = torch.arange(len(b.sq), device=self.dev); logs = []
            for a, m in self.members:
                x, f, _ = T.Data.batch(b, idx, a["planes"], hflip=False, frame=a.get("frame", "stm"))
                o = m(x, f)[0].float()
                logs.append(torch.log(T.score(a["loss"], o).clamp(min=1e-4)))
            out.append(torch.exp(torch.stack(logs).mean(0)).cpu().numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    s = Scorer(sys.argv[1])
    for fen, p in zip(sys.argv[2:], s.score(sys.argv[2:])):
        print(f"{p:.4f}\t{fen}")
