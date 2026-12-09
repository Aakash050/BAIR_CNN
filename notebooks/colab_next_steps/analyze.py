"""Summarize all finished jobs: per-run MSE/PSNR/SSIM, seed spread, and the no-action control."""
import glob, json
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/content/BAIR_CNN")
ART = REPO / "artifacts/bair_hf_aux1_v1"
ORIG = "run_20261117T163624_197610Z"
M = ["persistence", "model_a_single_step", "model_b_multi_step"]
out = {"runs": {}, "notes": []}

runs = {"4620_mps_original": ORIG}
for f in sorted(glob.glob("/content/status_*.json")):
    st = json.load(open(f))
    key = f"{st['seed']}_{st['condition']}"
    out["runs"][key] = {k: st.get(k) for k in ["state", "minutes", "train_minutes", "gpu", "run_dir", "error"]}
    if st.get("state") == "done":
        runs[key] = Path(st["run_dir"]).name

def per_clip(run):
    return pd.read_csv(ART / run / "evaluation_val/per_clip_metrics.csv")

summ = []
for key, run in runs.items():
    s = pd.read_csv(ART / run / "evaluation_val/summary_metrics.csv")
    s = s[s.horizon.isin([1, 5, 10])].assign(run=key)
    summ.append(s)
    p = pd.read_csv(ART / run / "evaluation_val/paired_comparisons.csv")
    out["runs"].setdefault(key, {})["paired"] = p[["reference", "candidate", "horizon", "improvement_percent", "ci_low", "ci_high"]].round(2).to_dict("records")
    h = pd.read_csv(ART / run / "training_history.csv") if (ART / run / "training_history.csv").exists() else None
    if h is not None:
        best = h.loc[h.groupby("model").val_h10_mse.idxmin(), ["model", "epoch", "val_h10_mse"]]
        out["runs"][key]["selected_epochs"] = best.round(6).to_dict("records")
summ = pd.concat(summ)
summ.to_csv("/content/all_summaries.csv", index=False)
out["summary"] = summ[["run", "model", "horizon", "mse", "psnr", "ssim", "motion_mse"]].round(6).to_dict("records")

# Seed spread over aligned runs (training seeds), kept separate from clip bootstrap.
aligned = [k for k in runs if k.endswith("_aligned")]
if aligned:
    a = summ[summ.run.isin(aligned)]
    ss = a.groupby(["model", "horizon"])[["mse", "psnr", "ssim"]].agg(["mean", "std", "min", "max"]).round(6)
    ss.columns = ["_".join(c) for c in ss.columns]
    out["seed_spread_aligned"] = ss.reset_index().to_dict("records")
    rows = []
    for k in aligned:
        sc = per_clip(runs[k])
        for metric in ["mse", "psnr", "ssim"]:
            w = sc.pivot_table(index=["clip_id", "horizon"], columns="model", values=metric).reset_index()
            for ref, cand, h in [("persistence", "model_b_multi_step", 5), ("model_a_single_step", "model_b_multi_step", 10),
                                 ("persistence", "model_a_single_step", 5)]:
                g = w[w.horizon == h]
                if metric == "mse":
                    val = 100 * (1 - g[cand].mean() / g[ref].mean())
                else:
                    val = g[cand].mean() - g[ref].mean()
                rows.append(dict(run=k, metric=metric, reference=ref, candidate=cand, horizon=h, value=val))
    sp = pd.DataFrame(rows)
    out["headline_by_seed"] = sp.round(4).to_dict("records")
    out["headline_seed_mean_sd"] = sp.groupby(["metric", "reference", "candidate", "horizon"]).value.agg(["mean", "std", "min", "max", "count"]).round(4).reset_index().to_dict("records")
    out["notes"].append("MSE headline = % lower MSE (positive = candidate better); PSNR/SSIM headline = candidate minus reference (positive = candidate better).")

# No-action control vs aligned, same seed 4620, same device.
if "4620_noaction" in runs and "4620_aligned" in runs:
    al, na = per_clip(runs["4620_aligned"]), per_clip(runs["4620_noaction"])
    j = al.merge(na, on=["clip_id", "model", "horizon"], suffixes=("_al", "_na"), validate="one_to_one")
    rows = []
    rng = np.random.default_rng(4620)
    for model in ["model_a_single_step", "model_b_multi_step"]:
        for h in [1, 5, 10]:
            g = j[(j.model == model) & (j.horizon == h)]
            idx = [rng.integers(0, len(g), len(g)) for _ in range(2000)]
            r = dict(model=model, horizon=h, clips=len(g))
            for metric in ["mse", "psnr", "ssim"]:
                a, n = g[f"{metric}_al"].to_numpy(), g[f"{metric}_na"].to_numpy()
                if metric == "mse":
                    f = lambda ii: 100 * (n[ii].mean() / a[ii].mean() - 1)
                else:
                    f = lambda ii: n[ii].mean() - a[ii].mean()
                boot = [f(ii) for ii in idx]
                r.update({f"{metric}_aligned": a.mean(), f"{metric}_noaction": n.mean(), f"{metric}_change": f(np.arange(len(g))),
                          f"{metric}_ci_low": np.percentile(boot, 2.5), f"{metric}_ci_high": np.percentile(boot, 97.5)})
            rows.append(r)
    out["noaction_vs_aligned_seed4620"] = pd.DataFrame(rows).round(5).to_dict("records")
    out["notes"].append("noaction change: MSE = % change no-action vs aligned (positive = worse without commands); PSNR/SSIM = no-action minus aligned (negative = worse without commands). 95% clip bootstrap.")
    pers = per_clip(runs["4620_noaction"])
    w = pers[pers.horizon.isin([5, 10])].pivot_table(index=["clip_id", "horizon"], columns="model", values="mse").reset_index()
    out["noaction_B_vs_persistence_h5_mse_pct"] = round(100 * (1 - w[w.horizon == 5].model_b_multi_step.mean() / w[w.horizon == 5].persistence.mean()), 3)
    out["noaction_B_vs_A_h10_mse_pct"] = round(100 * (1 - w[w.horizon == 10].model_b_multi_step.mean() / w[w.horizon == 10].model_a_single_step.mean()), 3)

Path("/content/results_summary.json").write_text(json.dumps(out, indent=1, default=float))
print("RESULTS_JSON_START")
print(json.dumps(out, default=float))
print("RESULTS_JSON_END")
