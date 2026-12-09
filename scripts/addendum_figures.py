"""Figures for the 2026-12-04 check-in addendum (reads Exp 1/2 outputs; no model calls).

Usage: python scripts/addendum_figures.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts/bair_hf_aux1_v1/addendum_20261204"
E2 = A / "exp2_action_sensitivity_val"
FIG = A / "figures"; FIG.mkdir(exist_ok=True)
DATA = ROOT / "data/processed/bair_hf_aux1_v1"

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
COND = {"aligned": ("#257de0", "Aligned actions"), "zero": ("#f47230", "Zero (training-mean) actions"),
        "shuffled": ("#00b894", "Shuffled across clips")}
PERS = "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlecolor": TEXT, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})

s = pd.read_csv(E2 / "summary_by_condition.csv")

# 1. Horizon curves under each action condition -------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (model, title) in zip(axes, [("model_a_single_step", "Model A (one-step loss)"),
                                     ("model_b_multi_step", "Model B (five-step rollout loss)")]):
    p = s[(s.model == "persistence") & (s.condition == "aligned")]
    ax.plot(p.horizon, p.mse, color=PERS, lw=2, ls="--")
    ends = [(p.mse.iloc[-1], "persistence")]
    for cond, (col, lab) in COND.items():
        g = s[(s.model == model) & (s.condition == cond)]
        ax.plot(g.horizon, g.mse, color=col, lw=2, marker="o", ms=4, label=lab)
        ends.append((g.mse.iloc[-1], cond))
    # Direct labels at line ends, nudged apart.
    ends.sort(); last = -1
    for y, cond in ends:
        y2 = max(y, last + 0.0015); last = y2
        ax.annotate(cond, (10, y), xytext=(10.3, y2), textcoords="data", va="center",
                    color=TEXT2 if cond == "persistence" else TEXT, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Prediction horizon (frames)"); ax.set_xticks(range(1, 11)); ax.set_xlim(0.6, 11.6)
    ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].set_ylabel("Mean full-frame MSE (100 val clips)")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Saved checkpoints with perturbed commands at inference (validation)", x=0.06, ha="left", fontsize=12, color=TEXT)
fig.tight_layout(); fig.savefig(FIG / "exp2_mse_by_horizon_by_condition.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 2. Paired % change vs aligned, with bootstrap intervals ---------------------------------------
pc = pd.read_csv(E2 / "paired_changes_vs_aligned.csv")
fig, ax = plt.subplots(figsize=(8.5, 4))
x = np.arange(3); w = 0.2
bars = [("model_a_single_step", "zero"), ("model_a_single_step", "shuffled"),
        ("model_b_multi_step", "zero"), ("model_b_multi_step", "shuffled")]
cols = ["#f47230", "#00b894", "#f47230", "#00b894"]
for k, ((m, c), col) in enumerate(zip(bars, cols)):
    g = pc[(pc.model == m) & (pc.condition == c) & pc.horizon.isin([1, 5, 10])].sort_values("horizon")
    xs = x + (k - 1.5) * w * 1.05
    ax.bar(xs, g["pct_change"], w, color=col, alpha=1.0 if m.startswith("model_b") else 0.45,
           yerr=[g["pct_change"] - g.pct_ci_low, g.pct_ci_high - g["pct_change"]], ecolor=TEXT2, capsize=2, lw=0)
    for xi, v, top in zip(xs, g["pct_change"], g.pct_ci_high):
        ax.annotate(f"{v:.0f}%", (xi, top), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
ax.axhline(0, color=TEXT2, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(["Horizon 1", "Horizon 5", "Horizon 10"])
ax.set_ylabel("MSE change vs aligned (%)"); ax.grid(axis="y", color=GRID, lw=0.8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#f47230", alpha=0.45, label="A · zero"), Patch(color="#00b894", alpha=0.45, label="A · shuffled"),
                   Patch(color="#f47230", label="B · zero"), Patch(color="#00b894", label="B · shuffled")],
          frameon=False, fontsize=9, ncol=4, loc="upper left")
ax.set_title("Paired per-clip change, 95% clip-bootstrap interval (n = 100)", loc="left", fontsize=11)
ax.set_ylim(top=pc[pc.condition.isin(["zero", "shuffled"])].pct_ci_high.max() * 1.28)
fig.tight_layout(); fig.savefig(FIG / "exp2_pct_change_vs_aligned.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 3. Fixed-clip prediction grid ------------------------------------------------------------------
z = np.load(E2 / "grid_clip0_predictions.npz")
clip_id = pd.read_csv(E2 / "shuffle_mappings.csv").clip_id.iloc[0]
rows = [("Ground truth", z["target"][0]), ("Persistence", z["aligned__persistence"][0])]
for m, short in [("model_a_single_step", "A"), ("model_b_multi_step", "B")]:
    for c in ["aligned", "zero", "shuffled"]:
        rows.append((f"{short} · {c}", z[f"{c}__{m}"][0]))
H = [1, 3, 5, 10]
fig, axes = plt.subplots(len(rows), len(H), figsize=(6.2, 12.2))
for r, (name, fr) in enumerate(rows):
    for c, h in enumerate(H):
        ax = axes[r, c]; ax.imshow(fr[h - 1].transpose(1, 2, 0).clip(0, 1)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0: ax.set_title(f"h = {h}", fontsize=10)
        if c == 0: ax.set_ylabel(name, fontsize=9, color=TEXT, rotation=0, ha="right", va="center")
fig.suptitle(f"Validation clip {clip_id} (first val clip, as in notebook 03)", fontsize=10, color=TEXT)
fig.tight_layout(); fig.savefig(FIG / "exp2_prediction_grid_val_clip0.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 4. Action-pair timing diagnostic ---------------------------------------------------------------
man = pd.read_csv(DATA / "manifest.csv")
acts = np.stack([np.load(DATA / p)["actions"] for p in man.path])
frames = np.stack([np.load(DATA / p)["frames"] for p in man.path[man.split.eq("val")]]).astype(np.float32)
same = np.all(acts[:, 1:] == acts[:, :-1], axis=2).mean(0)
motion = np.abs(np.diff(frames, axis=1)).mean(axis=(2, 3, 4)).mean(0)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].bar(np.arange(len(same)), same * 100, color="#257de0", width=0.8)
axes[0].set(xlabel="t", ylabel="% of clips (all 1,256)")
axes[0].set_title("action[t+1] identical to action[t]", loc="left", fontsize=11)
axes[1].plot(np.arange(len(motion)), motion, color="#257de0", lw=2, marker="o", ms=3)
axes[1].set(xlabel="t (frame t → t+1)", ylabel="Mean |Δ pixel| (0–255)")
axes[1].set_title("True frame-to-frame change (100 val clips)", loc="left", fontsize=11)
for ax in axes:
    ax.grid(axis="y", color=GRID, lw=0.8)
for t in (2, 12):
    axes[1].axvline(t - 0.5 if t == 2 else t - 0.5, color=TEXT2, lw=0.6, ls=":")
axes[1].annotate("eval window\n(actions 2–11)", (6.5, motion.max()), ha="center", va="top", fontsize=8, color=TEXT2)
fig.tight_layout(); fig.savefig(FIG / "data_action_pairing_and_motion.png", dpi=160, bbox_inches="tight"); plt.close(fig)
pd.DataFrame({"t": np.arange(len(same)), "frac_action_t1_equals_t": same}).to_csv(A / "data_action_pairing.csv", index=False)
pd.DataFrame({"t": np.arange(len(motion)), "val_mean_abs_frame_diff": motion}).to_csv(A / "data_val_frame_motion.csv", index=False)

# 5. Conditions table (CSV, reused in report + slides) -------------------------------------------
print("figures written to", FIG)
