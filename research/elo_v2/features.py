"""Per player-game feature table (vectorized over all moves).

Groups (prefix -> set):
  k_  game context            (in every model)
  a_  accuracy + eval trajectory  (A, C, D)
  b_  exposure: difficulty of positions faced (B, C, D)
  d_  performance relative to expected loss (D)
Leakage-prone quantities are never computed: share of moves ahead/behind, loss when ahead/behind, mean eval
change, color, result, opponent rating.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TC_CATS

PERFECT, GOOD, INACC, MISTAKE, BLUNDER, MAJOR = 0.1, 1.0, 3.0, 7.0, 7.0, 15.0
N_BINS = 5
MIN_MOVES = 5


class Groups:
    """Moves sorted by record (game*2+color), keeping ply order within each record."""

    def __init__(self, moves):
        rec = moves["g"].astype(np.int64) * 2 + moves["color"]
        self.order = np.argsort(rec, kind="stable")
        r = rec[self.order]
        self.starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        self.rec_ids = r[self.starts]
        self.n = np.diff(np.r_[self.starts, len(r)])
        self.gid = np.repeat(np.arange(len(self.starts)), self.n)          # group index per sorted move
        self.idx = np.arange(len(r)) - np.repeat(self.starts, self.n)      # player-move index within record

    def take(self, a):
        return np.asarray(a)[self.order]

    def sum(self, v):
        return np.bincount(self.gid, weights=v, minlength=len(self.n))

    def mean(self, v):
        return self.sum(v) / self.n

    def std(self, v):
        m = self.mean(v)
        return np.sqrt(np.maximum(self.mean(v * v) - m * m, 0))

    def max(self, v):
        return np.maximum.reduceat(v, self.starts)

    def masked_mean(self, v, mask):
        c = np.bincount(self.gid, weights=mask.astype(float), minlength=len(self.n))
        s = np.bincount(self.gid, weights=np.where(mask, v, 0.0), minlength=len(self.n))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, s / np.maximum(c, 1), np.nan), c

    def rate(self, mask):
        return self.sum(mask.astype(float)) / self.n

    def quantile(self, v, q):
        o = np.lexsort((v, self.gid))
        vs = v[o]
        pos = self.starts + q * (self.n - 1)
        lo = np.floor(pos).astype(np.int64); hi = np.ceil(pos).astype(np.int64)
        return vs[lo] + (vs[hi] - vs[lo]) * (pos - lo)

    def slope(self, v):
        x = self.idx.astype(float)
        n = self.n.astype(float)
        sx, sy, sxy, sxx = self.sum(x), self.sum(v), self.sum(x * v), self.sum(x * x)
        den = n * sxx - sx * sx
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (n * sxy - sx * sy) / den
        return np.where((self.n >= 3) & (den > 0), s, 0.0)

    def skew(self, v):
        m = self.mean(v); d = v - m[self.gid]
        m2, m3 = self.mean(d ** 2), self.mean(d ** 3)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = m3 / m2 ** 1.5
        return np.where((self.n >= 3) & (m2 > 1e-12), s, 0.0)

    def longest_run(self, b):
        """Longest consecutive run of True within each record."""
        i = np.arange(len(b))
        brk = np.where(~b, i, -1)
        lb = np.maximum.accumulate(brk)
        lb = np.maximum(lb, np.repeat(self.starts - 1, self.n))
        return np.maximum.reduceat(i - lb, self.starts)


def base_table(moves, games):
    """Records (player-games) with context and accuracy features; independent of the difficulty scorer."""
    G = Groups(moves)
    t = G.take
    loss = t(moves["loss"]).astype(float)
    black = t(moves["color"]).astype(bool)
    sign = np.where(black, -1.0, 1.0)
    cpb = t(moves["cpb"]).astype(float) * sign
    cpa = t(moves["cpa"]).astype(float) * sign
    cpb_c, cpa_c = np.clip(cpb, -1000, 1000), np.clip(cpa, -1000, 1000)
    idx = G.idx

    g = (G.rec_ids // 2).astype(np.int64); col = (G.rec_ids % 2).astype(np.int8)
    gm = games.set_index("g").loc[g]
    f = {}
    f["g"] = g; f["color"] = col
    f["player"] = np.where(col == 0, gm["white"].values, gm["black"].values)
    f["elo"] = np.where(col == 0, gm["white_elo"].values, gm["black_elo"].values)
    f["tc_cat"] = gm["tc_cat"].values
    # --- K: context
    f["k_n_moves"] = G.n
    f["k_game_length"] = gm["n_rec"].values
    f["k_tc_base"] = gm["tc_base"].values
    f["k_tc_inc"] = gm["tc_inc"].values
    f["k_tc_est"] = gm["tc_base"].values + 40 * gm["tc_inc"].values
    f["k_tc_cat"] = gm["tc_cat"].values
    # --- A: accuracy
    f["a_mean_loss"] = G.mean(loss)
    f["a_std_loss"] = G.std(loss)
    f["a_median_loss"] = G.quantile(loss, 0.5)
    f["a_p25_loss"] = G.quantile(loss, 0.25)
    f["a_p75_loss"] = G.quantile(loss, 0.75)
    f["a_p90_loss"] = G.quantile(loss, 0.90)
    f["a_max_loss"] = G.max(loss)
    f["a_skew_loss"] = G.skew(loss)
    for nm, lo, hi in (("opening", 0, 8), ("middlegame", 8, 20), ("late", 20, 10 ** 6)):
        f[f"a_loss_{nm}"], _ = G.masked_mean(loss, (idx >= lo) & (idx < hi))
    f["a_pct_perfect"] = G.rate(loss < PERFECT)
    f["a_pct_minor"] = G.rate((loss >= PERFECT) & (loss < 0.5))
    f["a_pct_good"] = G.rate(loss < GOOD)
    f["a_pct_inacc"] = G.rate((loss >= GOOD) & (loss < INACC))
    f["a_pct_mistake"] = G.rate((loss >= INACC) & (loss < MISTAKE))
    f["a_pct_blunder"] = G.rate(loss >= BLUNDER)
    f["a_pct_major"] = G.rate(loss >= MAJOR)
    f["a_good_streak"] = G.longest_run(loss < GOOD) / G.n
    f["a_perfect_streak"] = G.longest_run(loss < PERFECT) / G.n
    prev_err = np.r_[False, loss[:-1] > 2.0] & (idx > 0)
    f["a_consec_errors"] = G.sum(((loss > 2.0) & prev_err).astype(float))
    f["a_loss_slope"] = G.slope(loss)
    # eval trajectory (sign-symmetric; no ahead/behind information)
    f["a_acpl"] = G.mean(np.maximum(0, cpb_c - cpa_c))
    f["a_std_eval_change"] = G.std(cpa_c - cpb_c)
    f["a_mean_abs_eval"] = G.mean(np.abs(cpb_c))
    bal = np.abs(cpb) < 100
    f["a_pct_balanced"] = G.rate(bal)
    f["a_loss_balanced"], _ = G.masked_mean(loss, bal)
    df = pd.DataFrame(f)
    df = df[(df["k_n_moves"] >= MIN_MOVES) & (df["elo"] > 0)].reset_index(drop=True)
    return df, G


def bin_edges(e):
    return np.quantile(e, np.linspace(0, 1, N_BINS + 1)[1:-1])


def difficulty_table(moves, G, e_move, edges, keep_rec):
    """Exposure (b_) and relative-performance (d_) features for per-move expected loss e_move."""
    t = G.take
    loss = t(moves["loss"]).astype(float)
    e = t(e_move).astype(float)
    idx = G.idx
    b = np.searchsorted(edges, e, side="right")
    f = {}
    # --- B: exposure
    f["b_mean_exp"] = G.mean(e)
    f["b_std_exp"] = G.std(e)
    f["b_max_exp"] = G.max(e)
    f["b_median_exp"] = G.quantile(e, 0.5)
    f["b_slope_exp"] = G.slope(e)
    for nm, lo, hi in (("opening", 0, 8), ("middlegame", 8, 20), ("late", 20, 10 ** 6)):
        f[f"b_exp_{nm}"], _ = G.masked_mean(e, (idx >= lo) & (idx < hi))
    for k in range(N_BINS):
        f[f"b_share_bin{k}"] = G.rate(b == k)
    # --- D: relative to expectation
    res = loss - e
    se = G.sum(e)
    f["d_ratio_sum"] = G.sum(loss) / np.maximum(se, 1e-6)
    f["d_mean_resid"] = G.mean(res)
    f["d_std_resid"] = G.std(res)
    for k in range(N_BINS):
        f[f"d_loss_bin{k}"], _ = G.masked_mean(loss, b == k)
        f[f"d_resid_bin{k}"], _ = G.masked_mean(res, b == k)
    hard, easy = b >= N_BINS - 2, b <= 1
    f["d_perfect_hard"], _ = G.masked_mean((loss < PERFECT).astype(float), hard)
    f["d_perfect_easy"], _ = G.masked_mean((loss < PERFECT).astype(float), easy)
    f["d_good_hard"], _ = G.masked_mean((loss < GOOD).astype(float), hard)
    f["d_blunder_hard"], _ = G.masked_mean((loss >= BLUNDER).astype(float), hard)
    f["d_blunder_easy"], _ = G.masked_mean((loss >= BLUNDER).astype(float), easy)
    f["d_error_easy"], _ = G.masked_mean((loss >= GOOD).astype(float), easy)
    df = pd.DataFrame(f)
    return df[keep_rec].reset_index(drop=True)


def placebo_permute(moves, games, e_move, seed=0):
    """Permute per-move expected loss within strata of phase x |eval| bucket x TC category."""
    ply = moves["ply"].astype(int)
    phase = np.digitize(ply, [20, 60])
    ab = np.abs(moves["cpb"].astype(int))
    evb = np.digitize(ab, [50, 150, 400])
    tcc = games.set_index("g").loc[moves["g"], "tc_cat"].values.astype(int)
    strat = (phase * 4 + evb) * len(TC_CATS) + tcc
    rng = np.random.default_rng(seed)
    o1 = np.argsort(strat, kind="stable")
    o2 = np.lexsort((rng.random(len(strat)), strat))
    out = np.empty_like(e_move)
    out[o1] = e_move[o2]
    return out


def colsets(df):
    K = [c for c in df.columns if c.startswith("k_")]
    A = [c for c in df.columns if c.startswith("a_")]
    B = [c for c in df.columns if c.startswith("b_")]
    D = [c for c in df.columns if c.startswith("d_")]
    return dict(K=K, A=K + A, B=K + B, C=K + A + B, D=K + A + B + D)
