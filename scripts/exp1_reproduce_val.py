"""Experiment 1: reproduce the saved validation evaluation with the NumPy port.

Usage (from repo root):
    python scripts/exp1_reproduce_val.py --out artifacts/bair_hf_aux1_v1/addendum_20261204/exp1_repro_val [--limit N]
"""
import argparse, json, platform, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy_bair as nb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/bair_hf_aux1_v1"
RUN = ROOT / "artifacts/bair_hf_aux1_v1/run_20261117T163624_197610Z"
MODELS = ["model_a_single_step", "model_b_multi_step"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=None, help="smoke test on first N val clips")
args = ap.parse_args()
out = ROOT / args.out
out.mkdir(parents=True, exist_ok=False)

t0 = time.perf_counter()
d = nb.load_split(DATA, "val", 10)
n = args.limit or len(d["clip_id"])
config = json.loads((RUN / "config.json").read_text())
assert config["manifest_sha256"] == d["manifest_sha256"]
man = d["manifest"]
counts = man.split.value_counts().to_dict()
assert not set(man[man.split == "train"].clip_id) & set(man[man.split == "val"].clip_id)

models, ck_meta = {}, {}
for name in MODELS:
    ck = nb.load_checkpoint(RUN / f"{name}_best.pt")
    assert ck["config"]["manifest_sha256"] == d["manifest_sha256"]
    assert np.allclose(ck["action_mean"], d["action_mean"]) and np.allclose(ck["action_std"], d["action_std"])
    models[name] = nb.NumpyActionVideoModel(ck["model_state"])
    ck_meta[name] = dict(epoch=ck["epoch"], val_h10_mse=ck["val_h10_mse"], loss_horizon=ck["loss_horizon"])

ctx, act, tgt = d["context"][:n], d["actions"][:n], d["target"][:n]
preds = {"persistence": np.repeat(ctx[:, -1:], 10, axis=1)}
for name, m in models.items():
    preds[name] = np.concatenate([nb.rollout(m, ctx[i:i + 25], act[i:i + 25]) for i in range(0, n, 25)])
records = []
for i in range(n):
    for name, p in preds.items():
        for row in nb.score_clip(p[i], tgt[i], ctx[i]):
            records.append(dict(clip_id=d["clip_id"][i], model=name, split="val", **row))
scores = pd.DataFrame(records)
scores.to_csv(out / "per_clip_metrics.csv", index=False)
summary = scores.groupby(["model", "horizon"]).agg(
    clips=("mse", "size"), mse=("mse", "mean"), psnr=("psnr", "mean"), ssim=("ssim", "mean"),
    motion_mse=("motion_mse", "mean"), clips_with_motion=("motion_mse", "count")).reset_index()
summary.to_csv(out / "summary_metrics.csv", index=False)

# Compare against the saved MPS evaluation.
saved = pd.read_csv(RUN / "evaluation_val/per_clip_metrics.csv")
j = saved.merge(scores, on=["clip_id", "model", "horizon"], suffixes=("_saved", "_numpy"), validate="one_to_one")
assert len(j) == len(scores), "paired join lost rows"
rows = []
for model, g in j.groupby("model"):
    for m in ["mse", "psnr", "ssim", "motion_mse", "motion_pixels"]:
        a, b = g[f"{m}_saved"].to_numpy(float), g[f"{m}_numpy"].to_numpy(float)
        ok = ~np.isnan(a)
        assert (np.isnan(a) == np.isnan(b)).all(), f"NaN pattern differs: {model} {m}"
        diff = np.abs(a[ok] - b[ok]); rel = diff / np.maximum(np.abs(a[ok]), 1e-12)
        rows.append(dict(model=model, metric=m, rows=int(ok.sum()), max_abs_diff=diff.max(),
                         max_rel_diff=rel.max(), median_rel_diff=np.median(rel)))
cmp = pd.DataFrame(rows); cmp.to_csv(out / "agreement_vs_saved.csv", index=False)

checks = {}
if n == len(d["clip_id"]):
    s_saved = pd.read_csv(RUN / "evaluation_val/summary_metrics.csv")
    sj = s_saved.merge(summary, on=["model", "horizon"], suffixes=("_saved", "_numpy"))
    sj.to_csv(out / "summary_vs_saved.csv", index=False)
    pc = pd.DataFrame([nb.paired_comparison(scores, "persistence", "model_a_single_step", 5),
                       nb.paired_comparison(scores, "persistence", "model_b_multi_step", 5),
                       nb.paired_comparison(scores, "model_a_single_step", "model_b_multi_step", 10)])
    pc.to_csv(out / "paired_comparisons.csv", index=False)
    for name in MODELS:  # checkpoint's own training-time selection metric
        checks[f"{name}_h10_vs_checkpoint_val_h10"] = dict(
            checkpoint=ck_meta[name]["val_h10_mse"],
            numpy=float(summary.query("model==@name and horizon==10").mse.iloc[0]))

git_sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / "run_info.json").write_text(json.dumps(dict(
    experiment="exp1_reproduce_saved_val", smoke_test=n < len(d["clip_id"]), clips=n,
    git_sha=git_sha, saved_run=str(RUN.relative_to(ROOT)), manifest_sha256=d["manifest_sha256"],
    split_counts=counts, checkpoints=ck_meta, window_start=0, context=3, horizons=list(range(1, 11)),
    action_convention="actions[2:12] drive frame[2]->frame[3] ... frame[11]->frame[12]",
    implementation="scripts/numpy_bair.py (NumPy float32 forward; SciPy uniform-filter SSIM)",
    device="CPU (NumPy) — original evaluation: PyTorch 2.9.1 on Apple MPS",
    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
    pandas=pd.__version__, platform=platform.platform(), checks=checks,
    seconds=round(time.perf_counter() - t0, 1)), indent=2, default=float))
print(cmp.to_string()); print(json.dumps(checks, indent=1)); print("seconds", round(time.perf_counter() - t0, 1))
