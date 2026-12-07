"""
Candidates 2026 — Actual vs Expected Performance Analysis (v2)

Uses the raw ensemble prediction directly as the expected difficulty,
rather than fitting a calibration curve.

Reads pre-computed positions.jsonl from v1 script.
"""

import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "candidates_analysis"
POSITIONS_PATH = DATA_DIR / "positions.jsonl"

# ---------------------------------------------------------------------------
# Load positions
# ---------------------------------------------------------------------------
positions = []
with open(POSITIONS_PATH) as f:
    for line in f:
        positions.append(json.loads(line))

print(f"Loaded {len(positions)} positions")

# ---------------------------------------------------------------------------
# Use complexity_raw directly as expected difficulty proxy
# Scale: raw prediction is in [0, ~0.8] range
# winpct_loss is in [0, ~30] range
# We need a scaling factor. Use simple ratio: mean(winpct_loss) / mean(raw)
# This gives us: expected_loss = raw * scale
# ---------------------------------------------------------------------------
all_raw = np.array([p["complexity_raw"] for p in positions])
all_loss = np.array([p["winpct_loss"] for p in positions])

# Actually, let's just use raw as a relative measure — rank players by
# how their actual loss compares to the raw difficulty they faced.
# No scaling needed if we compute residuals via z-scores or ratios.

# Simplest approach: for each position, compute
#   ratio = winpct_loss / complexity_raw
# This gives "how much did you lose per unit of difficulty"
# But raw can be very small (opening positions), causing huge ratios.

# Better: use the raw score to compute expected loss via a simple linear fit
# that passes through origin, then compute residuals.
# Or even simpler: just report actual vs mean-raw side by side, and let the
# delta be actual_loss - (raw * scale_factor).

scale = all_loss.mean() / all_raw.mean()
print(f"Scale factor: {scale:.4f}")
print(f"  Mean raw: {all_raw.mean():.4f}")
print(f"  Mean winpct_loss: {all_loss.mean():.4f}")

for p in positions:
    p["expected_loss_raw"] = p["complexity_raw"] * scale
    p["delta_raw"] = p["winpct_loss"] - p["expected_loss_raw"]

# ---------------------------------------------------------------------------
# Player summaries
# ---------------------------------------------------------------------------
player_positions = defaultdict(list)
for p in positions:
    player_positions[p["mover"]].append(p)

player_summary = {}
for player, plist in player_positions.items():
    avg_raw = np.mean([p["complexity_raw"] for p in plist])
    avg_loss = np.mean([p["winpct_loss"] for p in plist])
    avg_expected = np.mean([p["expected_loss_raw"] for p in plist])
    avg_delta = np.mean([p["delta_raw"] for p in plist])

    player_summary[player] = {
        "n": len(plist),
        "avg_raw_complexity": round(float(avg_raw), 4),
        "avg_winpct_loss": round(float(avg_loss), 3),
        "avg_expected_loss": round(float(avg_expected), 3),
        "delta": round(float(avg_delta), 3),
    }

print("\nPlayer summaries (sorted by delta, lower = better):")
for name, s in sorted(player_summary.items(), key=lambda x: x[1]["delta"]):
    last = name.split(",")[0]
    print(f"  {last:20s}  raw_complexity={s['avg_raw_complexity']:.4f}  "
          f"actual={s['avg_winpct_loss']:.3f}  expected={s['avg_expected_loss']:.3f}  "
          f"delta={s['delta']:+.3f}  (n={s['n']})")

with open(DATA_DIR / "player_summary_v2.json", "w") as f:
    json.dump(player_summary, f, indent=2)

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def short_name(full):
    return full.split(",")[0]

PLAYER_COLORS = {}
CMAP = plt.cm.Set2
sorted_players = sorted(player_summary.keys(), key=lambda x: x.split(",")[0])
for i, p in enumerate(sorted_players):
    PLAYER_COLORS[p] = CMAP(i / max(len(sorted_players) - 1, 1))

# Sort by delta for consistent ordering
player_order = [k for k, v in sorted(player_summary.items(), key=lambda x: x[1]["delta"])]

# --- Chart 1: Performance delta bar chart ---
names = [short_name(k) for k in player_order]
deltas = [player_summary[k]["delta"] for k in player_order]
colors = ["#2ecc71" if d < 0 else "#e74c3c" for d in deltas]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(names, deltas, color=colors, edgecolor="white", linewidth=0.5, height=0.6)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Performance Delta (Actual − Expected Win% Loss)", fontsize=12)
ax.set_title("Player Performance vs Complexity-Adjusted Expectation\nFIDE Candidates 2026 — Rounds 1–7", fontsize=14)
ax.invert_yaxis()
for bar, val in zip(bars, deltas):
    x_pos = bar.get_width()
    ha = "left" if val >= 0 else "right"
    offset = 0.02 if val >= 0 else -0.02
    ax.text(x_pos + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha, fontsize=10, fontweight="bold")
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
fig.savefig(DATA_DIR / "v2_performance_delta.png", dpi=150)
plt.close()
print("Saved v2_performance_delta.png")

# --- Chart 2: Actual vs Expected dual bar ---
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(player_order))
width = 0.35
actual_vals = [player_summary[p]["avg_winpct_loss"] for p in player_order]
expected_vals = [player_summary[p]["avg_expected_loss"] for p in player_order]

bars1 = ax.bar(x - width/2, actual_vals, width, label="Actual Win% Loss", color="#e74c3c", alpha=0.85)
bars2 = ax.bar(x + width/2, expected_vals, width, label="Expected (from Elocator)", color="#3498db", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([short_name(p) for p in player_order], fontsize=10)
ax.set_ylabel("Avg Win% Loss per Move", fontsize=12)
ax.set_title("Actual vs Elocator-Expected Win% Loss\nFIDE Candidates 2026 — Rounds 1–7", fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
fig.savefig(DATA_DIR / "v2_actual_vs_expected.png", dpi=150)
plt.close()
print("Saved v2_actual_vs_expected.png")

# --- Chart 3: Scatter — raw complexity vs win% loss, per player with trend lines ---
fig, ax = plt.subplots(figsize=(10, 7))
for player in sorted_players:
    plist = player_positions[player]
    cx = [p["complexity_raw"] for p in plist]
    wy = [p["winpct_loss"] for p in plist]
    ax.scatter(cx, wy, alpha=0.12, s=12, color=PLAYER_COLORS[player], label=short_name(player))

# Overall trend line
x_line = np.linspace(all_raw.min(), all_raw.max(), 200)
ax.plot(x_line, x_line * scale, "k-", linewidth=2.5, label="Expected (linear)", zorder=10)
ax.set_xlabel("Elocator Raw Ensemble Prediction", fontsize=12)
ax.set_ylabel("Win% Loss per Move", fontsize=12)
ax.set_title("Position Difficulty vs Actual Win% Loss\nFIDE Candidates 2026 — Rounds 1–7", fontsize=14)
ax.legend(fontsize=8, ncol=2, loc="upper left")
ax.set_ylim(0, min(35, all_loss.max() + 2))
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(DATA_DIR / "v2_scatter.png", dpi=150)
plt.close()
print("Saved v2_scatter.png")

# --- Chart 4: Complexity distribution by player (box plot) ---
fig, ax = plt.subplots(figsize=(10, 6))
data_for_box = []
labels_for_box = []
for player in sorted(player_summary.keys(), key=lambda x: player_summary[x]["avg_raw_complexity"]):
    data_for_box.append([p["complexity_raw"] for p in player_positions[player]])
    labels_for_box.append(short_name(player))

bp = ax.boxplot(data_for_box, tick_labels=labels_for_box, vert=True, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
for patch, player in zip(bp["boxes"], sorted(player_summary.keys(), key=lambda x: player_summary[x]["avg_raw_complexity"])):
    patch.set_facecolor(PLAYER_COLORS[player])
    patch.set_alpha(0.7)
ax.set_ylabel("Elocator Raw Prediction (Difficulty)", fontsize=12)
ax.set_title("Distribution of Position Difficulty Faced\nFIDE Candidates 2026 — Rounds 1–7", fontsize=14)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
fig.savefig(DATA_DIR / "v2_complexity_boxplot.png", dpi=150)
plt.close()
print("Saved v2_complexity_boxplot.png")

# --- Chart 5: Heatmap — player × difficulty band → avg win% loss ---
# Use raw prediction quintiles
quintile_edges = np.percentile(all_raw, [0, 20, 40, 60, 80, 100])
band_labels = []
for lo, hi in zip(quintile_edges[:-1], quintile_edges[1:]):
    band_labels.append(f"{lo:.2f}–{hi:.2f}")

heatmap_data = []
heatmap_counts = []
for player in player_order:
    row = []
    counts = []
    for lo, hi in zip(quintile_edges[:-1], quintile_edges[1:]):
        vals = [p["winpct_loss"] for p in player_positions[player]
                if lo <= p["complexity_raw"] <= hi]
        row.append(np.mean(vals) if vals else 0)
        counts.append(len(vals))
    heatmap_data.append(row)
    heatmap_counts.append(counts)

heatmap_data = np.array(heatmap_data)
heatmap_counts = np.array(heatmap_counts)

fig, ax = plt.subplots(figsize=(11, 6))
im = ax.imshow(heatmap_data, cmap="RdYlGn_r", aspect="auto")
ax.set_xticks(range(len(band_labels)))
ax.set_xticklabels(band_labels, fontsize=9)
ax.set_yticks(range(len(player_order)))
ax.set_yticklabels([short_name(p) for p in player_order], fontsize=11)

for i in range(len(player_order)):
    for j in range(len(band_labels)):
        val = heatmap_data[i, j]
        n = heatmap_counts[i, j]
        text_color = "white" if val > heatmap_data.mean() + heatmap_data.std() else "black"
        ax.text(j, i, f"{val:.2f}\n(n={n})", ha="center", va="center", fontsize=9, color=text_color)

ax.set_xlabel("Difficulty Band (Elocator Raw Prediction Quintile)", fontsize=11)
ax.set_title("Avg Win% Loss by Player × Difficulty Band\nFIDE Candidates 2026 — Rounds 1–7", fontsize=13)
plt.colorbar(im, ax=ax, label="Avg Win% Loss", shrink=0.8)
plt.tight_layout()
fig.savefig(DATA_DIR / "v2_heatmap.png", dpi=150)
plt.close()
print("Saved v2_heatmap.png")

print("\nDone!")
