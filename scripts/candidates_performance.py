"""
Candidates 2026 — Actual vs Expected Performance Analysis

Extracts Stockfish evals from Lichess PGN annotations, computes Elocator
complexity scores, and produces per-player performance charts.

Usage:
    python scripts/candidates_performance.py

Outputs:
    data/candidates_analysis/positions.jsonl   — all position data
    data/candidates_analysis/player_summary.json — per-player aggregates
    data/candidates_analysis/*.png              — charts
"""

import sys, os, json, re, bisect, math
from pathlib import Path
from collections import defaultdict

import chess.pgn
import torch
import numpy as np

# ---------------------------------------------------------------------------
# Setup paths & imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "src" / "elocator" / "api"
sys.path.insert(0, str(API_DIR))

PGN_PATH = ROOT / "data" / "lichess" / "lichess_broadcast_fide-candidates-2026-open_BLA70Vds_2026.04.05.pgn"
OUT_DIR = ROOT / "data" / "candidates_analysis"
OUT_DIR.mkdir(exist_ok=True)

MAX_ROUND = 7  # only analyze through this round

# ---------------------------------------------------------------------------
# Load Elocator ensemble
# ---------------------------------------------------------------------------
print("Loading Elocator ensemble...")
from app import get_ensemble_prediction, BREAKPOINTS, normalize_fen
from utils import fen_to_tensor, fen_encoder

# Verify models loaded (app.py prints on import)

# ---------------------------------------------------------------------------
# Win% conversion
# ---------------------------------------------------------------------------
def cp_to_winpct(cp: float) -> float:
    """Convert centipawn eval to win% for white (0-100 scale)."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368 * cp)) - 1)

def parse_eval(eval_str: str) -> float:
    """Parse a Lichess eval string to centipawns. Mate scores → ±10000."""
    if eval_str.startswith("#"):
        mate_in = int(eval_str[1:])
        return 10000 if mate_in > 0 else -10000
    return float(eval_str) * 100  # Lichess evals are in pawns

# ---------------------------------------------------------------------------
# Step 1: Parse PGN — extract positions, evals, players
# ---------------------------------------------------------------------------
print(f"Parsing PGN: {PGN_PATH.name}")
positions = []  # list of dicts

with open(PGN_PATH) as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break

        round_str = game.headers.get("Round", "?")
        round_num = int(round_str.split(".")[0])
        if round_num > MAX_ROUND:
            continue

        white = game.headers.get("White", "?")
        black = game.headers.get("Black", "?")
        result = game.headers.get("Result", "?")
        game_id = f"R{round_num}_{white.split(',')[0]}_{black.split(',')[0]}"

        # Walk through moves, extract evals
        board = game.board()
        node = game
        move_num = 0
        prev_eval_cp = None

        while node.variations:
            node = node.variation(0)
            move = node.move
            # Who made this move? (side to move BEFORE pushing)
            mover_is_white = board.turn == chess.WHITE
            mover = white if mover_is_white else black
            fen_before = board.fen()

            # Extract eval from comment (eval AFTER this move)
            comment = node.comment or ""
            eval_match = re.search(r'\[%eval ([^\]]+)\]', comment)

            board.push(move)
            fen_after = board.fen()
            move_num += 1

            if eval_match is None:
                prev_eval_cp = None
                continue

            eval_after_cp = parse_eval(eval_match.group(1))

            if prev_eval_cp is not None:
                # Win% loss for the mover
                if mover_is_white:
                    wp_before = cp_to_winpct(prev_eval_cp)
                    wp_after = cp_to_winpct(eval_after_cp)
                else:
                    wp_before = 100 - cp_to_winpct(prev_eval_cp)
                    wp_after = 100 - cp_to_winpct(eval_after_cp)

                winpct_loss = wp_before - wp_after
                # Clamp: gaining win% is 0 loss (good move)
                winpct_loss = max(0, winpct_loss)

                positions.append({
                    "game_id": game_id,
                    "round": round_num,
                    "move_num": move_num,
                    "mover": mover,
                    "mover_is_white": mover_is_white,
                    "fen": fen_before,
                    "eval_before_cp": prev_eval_cp,
                    "eval_after_cp": eval_after_cp,
                    "winpct_before": wp_before,
                    "winpct_after": wp_after,
                    "winpct_loss": winpct_loss,
                })

            prev_eval_cp = eval_after_cp

print(f"Extracted {len(positions)} positions with evals from R1-R{MAX_ROUND}")

# ---------------------------------------------------------------------------
# Step 2: Batch Elocator complexity scoring
# ---------------------------------------------------------------------------
print("Computing Elocator complexity scores...")

# Batch in groups for efficiency
BATCH_SIZE = 512
fens = [p["fen"] for p in positions]

all_raws = []
all_scores = []

for i in range(0, len(fens), BATCH_SIZE):
    batch = fens[i:i + BATCH_SIZE]
    batch_raws = []
    batch_scores = []
    for fen in batch:
        raw = get_ensemble_prediction(fen)
        score = max(1, min(100, bisect.bisect_left(BREAKPOINTS, raw) + 1))
        batch_raws.append(raw)
        batch_scores.append(score)
    all_raws.extend(batch_raws)
    all_scores.extend(batch_scores)
    print(f"  Scored {min(i + BATCH_SIZE, len(fens))}/{len(fens)}", flush=True)

for idx, p in enumerate(positions):
    p["complexity_raw"] = all_raws[idx]
    p["complexity_score"] = all_scores[idx]

# ---------------------------------------------------------------------------
# Step 3: Save position data
# ---------------------------------------------------------------------------
positions_path = OUT_DIR / "positions.jsonl"
with open(positions_path, "w") as f:
    for p in positions:
        f.write(json.dumps(p) + "\n")
print(f"Saved {len(positions)} positions to {positions_path}")

# ---------------------------------------------------------------------------
# Step 4: Fit expected winpct_loss ~ complexity curve (pooled)
# ---------------------------------------------------------------------------
# Bin by complexity decile and compute mean winpct_loss
complexity_scores = np.array([p["complexity_score"] for p in positions])
winpct_losses = np.array([p["winpct_loss"] for p in positions])

# Use 10 bins for the calibration curve
bin_edges = list(range(0, 101, 10))
bin_centers = []
bin_means = []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (complexity_scores >= lo) & (complexity_scores < hi)
    if mask.sum() > 0:
        bin_centers.append((lo + hi) / 2)
        bin_means.append(winpct_losses[mask].mean())

# Simple polynomial fit for smooth curve
from numpy.polynomial import polynomial as P
# Fit degree-2 polynomial on all data
coeffs = np.polyfit(complexity_scores, winpct_losses, 2)
poly = np.poly1d(coeffs)

# Compute expected winpct_loss for each position
for p in positions:
    p["expected_winpct_loss"] = max(0, float(poly(p["complexity_score"])))
    p["performance_delta"] = p["winpct_loss"] - p["expected_winpct_loss"]

# Re-save with expected values
with open(positions_path, "w") as f:
    for p in positions:
        f.write(json.dumps(p) + "\n")

# ---------------------------------------------------------------------------
# Step 5: Player summaries
# ---------------------------------------------------------------------------
player_positions = defaultdict(list)
for p in positions:
    player_positions[p["mover"]].append(p)

player_summary = {}
for player, plist in player_positions.items():
    avg_complexity = np.mean([p["complexity_score"] for p in plist])
    avg_winpct_loss = np.mean([p["winpct_loss"] for p in plist])
    avg_expected = np.mean([p["expected_winpct_loss"] for p in plist])
    avg_delta = np.mean([p["performance_delta"] for p in plist])
    median_winpct_loss = np.median([p["winpct_loss"] for p in plist])

    player_summary[player] = {
        "n_positions": len(plist),
        "avg_complexity": round(float(avg_complexity), 2),
        "avg_winpct_loss": round(float(avg_winpct_loss), 3),
        "avg_expected_winpct_loss": round(float(avg_expected), 3),
        "performance_delta": round(float(avg_delta), 3),
        "median_winpct_loss": round(float(median_winpct_loss), 3),
    }

summary_path = OUT_DIR / "player_summary.json"
with open(summary_path, "w") as f:
    json.dump(player_summary, f, indent=2)
print(f"\nPlayer summaries saved to {summary_path}")
for name, s in sorted(player_summary.items(), key=lambda x: x[1]["performance_delta"]):
    last = name.split(",")[0]
    print(f"  {last:20s}  complexity={s['avg_complexity']:5.1f}  "
          f"actual={s['avg_winpct_loss']:.3f}  expected={s['avg_expected_winpct_loss']:.3f}  "
          f"delta={s['performance_delta']:+.3f}  (n={s['n_positions']})")

# ---------------------------------------------------------------------------
# Step 6: Charts
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Color palette for players
PLAYER_COLORS = {}
CMAP = plt.cm.Set2
sorted_players = sorted(player_summary.keys(), key=lambda x: x.split(",")[0])
for i, p in enumerate(sorted_players):
    PLAYER_COLORS[p] = CMAP(i / max(len(sorted_players) - 1, 1))

def short_name(full):
    return full.split(",")[0]

# --- Chart 1: Calibration scatter — complexity vs win% loss with fitted curve ---
fig, ax = plt.subplots(figsize=(10, 6))
for player in sorted_players:
    plist = player_positions[player]
    cx = [p["complexity_score"] for p in plist]
    wy = [p["winpct_loss"] for p in plist]
    ax.scatter(cx, wy, alpha=0.15, s=12, color=PLAYER_COLORS[player], label=short_name(player))

# Fitted curve
x_curve = np.linspace(1, 100, 200)
y_curve = np.clip(poly(x_curve), 0, None)
ax.plot(x_curve, y_curve, "k-", linewidth=2.5, label="Expected (fitted)", zorder=10)

ax.set_xlabel("Elocator Complexity Score", fontsize=12)
ax.set_ylabel("Win% Loss per Move", fontsize=12)
ax.set_title("Position Complexity vs Actual Win% Loss — Candidates 2026 (R1–R7)", fontsize=14)
ax.legend(fontsize=8, ncol=2, loc="upper left")
ax.set_xlim(0, 100)
ax.set_ylim(0, min(40, winpct_losses.max() + 2))
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "calibration_scatter.png", dpi=150)
plt.close()
print("Saved calibration_scatter.png")

# --- Chart 2: Player performance delta bar chart (the hero chart) ---
sorted_by_delta = sorted(player_summary.items(), key=lambda x: x[1]["performance_delta"])
names = [short_name(k) for k, v in sorted_by_delta]
deltas = [v["performance_delta"] for k, v in sorted_by_delta]
colors = ["#2ecc71" if d < 0 else "#e74c3c" for d in deltas]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(names, deltas, color=colors, edgecolor="white", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Performance Delta (Win% Loss: Actual − Expected)", fontsize=12)
ax.set_title("Player Performance vs Expected — Candidates 2026 (R1–R7)", fontsize=14)
ax.invert_yaxis()

# Add value labels
for bar, val in zip(bars, deltas):
    x_pos = bar.get_width()
    ha = "left" if val >= 0 else "right"
    offset = 0.05 if val >= 0 else -0.05
    ax.text(x_pos + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha, fontsize=10, fontweight="bold")

plt.tight_layout()
fig.savefig(OUT_DIR / "performance_delta.png", dpi=150)
plt.close()
print("Saved performance_delta.png")

# --- Chart 3: Complexity distribution by player (box plot) ---
fig, ax = plt.subplots(figsize=(10, 6))
data_for_box = []
labels_for_box = []
for player in sorted(player_summary.keys(), key=lambda x: player_summary[x]["avg_complexity"]):
    data_for_box.append([p["complexity_score"] for p in player_positions[player]])
    labels_for_box.append(short_name(player))

bp = ax.boxplot(data_for_box, labels=labels_for_box, vert=True, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
for patch, player in zip(bp["boxes"], sorted(player_summary.keys(), key=lambda x: player_summary[x]["avg_complexity"])):
    patch.set_facecolor(PLAYER_COLORS[player])
    patch.set_alpha(0.7)

ax.set_ylabel("Elocator Complexity Score", fontsize=12)
ax.set_title("Complexity of Positions Faced — Candidates 2026 (R1–R7)", fontsize=14)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
fig.savefig(OUT_DIR / "complexity_distribution.png", dpi=150)
plt.close()
print("Saved complexity_distribution.png")

# --- Chart 4: Heatmap — player × complexity band → avg win% loss ---
bands = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 100)]
band_labels = ["1–20\n(Simple)", "21–40", "41–60", "61–80", "81–100\n(Complex)"]

# Sort players by overall delta
player_order = [k for k, v in sorted(player_summary.items(), key=lambda x: x[1]["performance_delta"])]
heatmap_data = []

for player in player_order:
    row = []
    for lo, hi in bands:
        vals = [p["winpct_loss"] for p in player_positions[player]
                if lo <= p["complexity_score"] <= hi]
        row.append(np.mean(vals) if vals else 0)
    heatmap_data.append(row)

heatmap_data = np.array(heatmap_data)

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(heatmap_data, cmap="RdYlGn_r", aspect="auto")

ax.set_xticks(range(len(band_labels)))
ax.set_xticklabels(band_labels, fontsize=10)
ax.set_yticks(range(len(player_order)))
ax.set_yticklabels([short_name(p) for p in player_order], fontsize=11)

# Add text annotations
for i in range(len(player_order)):
    for j in range(len(bands)):
        val = heatmap_data[i, j]
        count = len([p for p in player_positions[player_order[i]]
                     if bands[j][0] <= p["complexity_score"] <= bands[j][1]])
        text_color = "white" if val > heatmap_data.mean() + heatmap_data.std() else "black"
        ax.text(j, i, f"{val:.2f}\n(n={count})", ha="center", va="center",
                fontsize=9, color=text_color)

ax.set_xlabel("Complexity Band", fontsize=12)
ax.set_title("Avg Win% Loss by Player × Complexity Band — Candidates 2026 (R1–R7)", fontsize=13)
plt.colorbar(im, ax=ax, label="Avg Win% Loss", shrink=0.8)
plt.tight_layout()
fig.savefig(OUT_DIR / "complexity_heatmap.png", dpi=150)
plt.close()
print("Saved complexity_heatmap.png")

# --- Chart 5: Actual vs Expected dual bar chart ---
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(player_order))
width = 0.35

actual_vals = [player_summary[p]["avg_winpct_loss"] for p in player_order]
expected_vals = [player_summary[p]["avg_expected_winpct_loss"] for p in player_order]

bars1 = ax.bar(x - width/2, actual_vals, width, label="Actual Win% Loss", color="#e74c3c", alpha=0.8)
bars2 = ax.bar(x + width/2, expected_vals, width, label="Expected Win% Loss", color="#3498db", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels([short_name(p) for p in player_order], fontsize=10)
ax.set_ylabel("Avg Win% Loss per Move", fontsize=12)
ax.set_title("Actual vs Expected Win% Loss — Candidates 2026 (R1–R7)", fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
fig.savefig(OUT_DIR / "actual_vs_expected.png", dpi=150)
plt.close()
print("Saved actual_vs_expected.png")

print("\nDone! All outputs in:", OUT_DIR)
