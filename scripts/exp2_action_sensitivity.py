"""Experiment 2: inference-time action sensitivity of the saved checkpoints (validation only).

Conditions (checkpoints, context frames, targets, clip order and rollout code fixed):
  aligned    - the clip's own standardized actions (baseline; identical to Exp 1)
  zero       - all-zero standardized actions (= training-mean command at every step)
  shuffled   - whole 10-step standardized action sequences reassigned across clips by a
               seeded derangement (no clip keeps its own); time order preserved.
Primary derangement seed 4620; extra derangement seeds report mapping-to-mapping spread.
Exploratory (not preregistered): timing shifts of the aligned sequence by -1 / +1 steps.

Usage: python scripts/exp2_action_sensitivity.py --out <dir> [--limit N]
"""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy_bair as nb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/bair_hf_aux1_v1"
RUN = ROOT / "artifacts/bair_hf_aux1_v1/run_20261117T163624_197610Z"
MODELS = ["model_a_single_step", "model_b_multi_step"]
PRIMARY_SEED, EXTRA_SEEDS, BOOT_SEED, REPS = 4620, [4621, 4622, 4623, 4624], 4620, 2000

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int)
args = ap.parse_args()
out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
t0 = time.perf_counter()

d = nb.load_split(DATA, "val", 10)
n = args.limit or len(d["clip_id"])
ids = d["clip_id"][:n]
ctx, act, tgt = d["context"][:n], d["actions"][:n].astype(np.float32), d["target"][:n]
models = {m: nb.NumpyActionVideoModel(nb.load_checkpoint(RUN / f"{m}_best.pt")["model_state"]) for m in MODELS}


def derangement(k, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(k)
        if not (p == np.arange(k)).any():
            return p


# Shifted sequences need actions[1:11] and actions[3:13] from the raw clips.
def shifted(offset):
    man = d["manifest"]; rows = man[man.split.eq("val")].sort_values("clip_id").head(n)
    outa = []
    for row in rows.itertuples():
        with np.load(DATA / row.path, allow_pickle=False) as c:
            a = c["actions"][2 + offset:12 + offset]
        assert len(a) == 10
        outa.append((a - d["action_mean"]) / d["action_std"])
    return np.stack(outa).astype(np.float32)


perms = {s: derangement(n, s) for s in [PRIMARY_SEED] + EXTRA_SEEDS}
conditions = {"aligned": act, "zero": np.zeros_like(act),
              "shuffled": act[perms[PRIMARY_SEED]]}
for s in EXTRA_SEEDS:
    conditions[f"shuffled_seed{s}"] = act[perms[s]]
conditions["shift_minus1"] = shifted(-1)
conditions["shift_plus1"] = shifted(+1)

pd.DataFrame({"clip_id": ids, **{f"donor_seed{s}": [ids[j] for j in p] for s, p in perms.items()}}
             ).to_csv(out / "shuffle_mappings.csv", index=False)

records, preds_keep = [], {}
pers = np.repeat(ctx[:, -1:], 10, axis=1)
for cond, a in conditions.items():
    preds = {"persistence": pers}
    for m, model in models.items():
        preds[m] = np.concatenate([nb.rollout(model, ctx[i:i + 25], a[i:i + 25]) for i in range(0, n, 25)])
    if cond in ("aligned", "zero", "shuffled"):
        preds_keep[cond] = {k: v[:1] for k, v in preds.items()}
    for i in range(n):
        for m, p in preds.items():
            for row in nb.score_clip(p[i], tgt[i], ctx[i]):
                records.append(dict(clip_id=ids[i], model=m, condition=cond, **row))
    print(cond, round(time.perf_counter() - t0, 1), flush=True)
scores = pd.DataFrame(records)
scores.to_csv(out / "per_clip_metrics_by_condition.csv", index=False)
summary = scores.groupby(["condition", "model", "horizon"]).agg(
    clips=("mse", "size"), mse=("mse", "mean"), psnr=("psnr", "mean"), ssim=("ssim", "mean"),
    motion_mse=("motion_mse", "mean"), clips_with_motion=("motion_mse", "count")).reset_index()
summary.to_csv(out / "summary_by_condition.csv", index=False)

# Persistence is the invariant control: must be bit-identical across conditions.
pw = scores[scores.model.eq("persistence")].pivot_table(index=["clip_id", "horizon"], columns="condition", values="mse")
persistence_max_abs_change = float((pw.sub(pw["aligned"], axis=0)).abs().to_numpy().max())
assert persistence_max_abs_change == 0.0

# Paired per-clip changes vs aligned, all horizons; bootstrap over clips.
wide = scores.pivot_table(index=["model", "horizon", "clip_id"], columns="condition", values="mse")
rows = []
for (m, h), g in wide.groupby(level=[0, 1]):
    base = g["aligned"].to_numpy()
    for cond in conditions:
        if cond == "aligned":
            continue
        pert = g[cond].to_numpy(); delta = pert - base
        rng = np.random.default_rng(BOOT_SEED)
        bd, bp = [], []
        for _ in range(REPS):
            idx = rng.integers(0, len(base), len(base))
            bd.append(delta[idx].mean()); bp.append(100 * (pert[idx].mean() / base[idx].mean() - 1))
        rows.append(dict(model=m, horizon=h, condition=cond, clips=len(base),
                         aligned_mse=base.mean(), perturbed_mse=pert.mean(),
                         mean_delta=delta.mean(), delta_ci_low=np.percentile(bd, 2.5), delta_ci_high=np.percentile(bd, 97.5),
                         pct_change=100 * (pert.mean() / base.mean() - 1),
                         pct_ci_low=np.percentile(bp, 2.5), pct_ci_high=np.percentile(bp, 97.5),
                         frac_clips_worse=float((delta > 0).mean())))
paired = pd.DataFrame(rows); paired.to_csv(out / "paired_changes_vs_aligned.csv", index=False)

# Per-clip deltas at the reported horizons (long format), for the record.
pc = wide.reset_index(); pc = pc[pc.horizon.isin([1, 5, 10])]
for cond in conditions:
    if cond != "aligned":
        pc[f"delta_{cond}"] = pc[cond] - pc["aligned"]
pc.to_csv(out / "per_clip_deltas_h1_5_10.csv", index=False)

# Does B still beat A / persistence under each condition? (same notebook-03 bootstrap)
comp = []
for cond in ["aligned", "zero", "shuffled"]:
    sc = scores[scores.condition.eq(cond)]
    for ref, cand, h in [("persistence", "model_a_single_step", 5), ("persistence", "model_b_multi_step", 5),
                         ("model_a_single_step", "model_b_multi_step", 10)]:
        comp.append(dict(condition=cond, **nb.paired_comparison(sc, ref, cand, h)))
pd.DataFrame(comp).to_csv(out / "paired_comparisons_by_condition.csv", index=False)

# Context: how far the perturbed command sequences are from the aligned ones (standardized units).
dist = {c: float(np.sqrt(((a - act) ** 2).sum(-1)).mean()) for c, a in conditions.items() if c != "aligned"}
np.savez_compressed(out / "grid_clip0_predictions.npz", **{f"{c}__{m}": v for c, p in preds_keep.items() for m, v in p.items()},
                    target=tgt[:1], context=ctx[:1])
git_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / "run_info.json").write_text(json.dumps(dict(
    experiment="exp2_inference_time_action_sensitivity", smoke_test=n < len(d["clip_id"]), clips=n, split="val",
    git_sha=git_sha, saved_run=str(RUN.relative_to(ROOT)), manifest_sha256=d["manifest_sha256"],
    conditions=list(conditions), primary_derangement_seed=PRIMARY_SEED, extra_derangement_seeds=EXTRA_SEEDS,
    derangement_fixed_points={str(s): int((p == np.arange(n)).sum()) for s, p in perms.items()},
    bootstrap=dict(seed=BOOT_SEED, repetitions=REPS, unit="clip"),
    mean_per_step_l2_distance_from_aligned_standardized=dist,
    persistence_max_abs_change=persistence_max_abs_change,
    note="Inference-time perturbation of checkpoints trained with aligned actions; not a retrained no-action control. "
         "shift_minus1/shift_plus1 are exploratory, not preregistered.",
    implementation="scripts/numpy_bair.py", device="CPU (NumPy float32)", python=platform.python_version(),
    numpy=np.__version__, seconds=round(time.perf_counter() - t0, 1)), indent=2, default=float))
print(paired[paired.horizon.isin([1, 5, 10]) & paired.condition.isin(["zero", "shuffled"])].round(5).to_string())
