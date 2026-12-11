"""Summarize the BAIR follow-up validation runs and freeze the final test choice."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/bair_hf_aux1_v1"
A, B = "model_a_single_step", "model_b_multi_step"
METRICS = ["mse", "psnr", "ssim"]
T4_RUNS = {
    4620: "run_20261209T032417_595828Z",
    4621: "run_20261209T032417_606274Z",
    4622: "run_20261209T032417_537644Z",
}


def compute_matched():
    rows = []
    for seed, run in T4_RUNS.items():
        history = pd.read_csv(ART / run / "training_history.csv")
        single = history[history.model == A]
        multi = history[history.model == B]
        a = single.loc[single.val_h10_mse.idxmin()]
        a_last = single.iloc[-1]
        for budget, eligible in {
            "equal model-step evaluations": multi[multi.updates * 5 <= a_last.updates],
            "same elapsed-time cap": multi[multi.elapsed_seconds <= a_last.elapsed_seconds],
        }.items():
            b = eligible.loc[eligible.val_h10_mse.idxmin()]
            rows.append(dict(seed=seed, budget=budget, a_epoch=int(a.epoch), b_epoch=int(b.epoch),
                             b_last_epoch=int(eligible.epoch.max()), a_h10_mse=a.val_h10_mse,
                             b_h10_mse=b.val_h10_mse, mse_percent_lower=100 * (1 - b.val_h10_mse / a.val_h10_mse),
                             a_budget_seconds=a_last.elapsed_seconds,
                             b_budget_seconds=eligible.elapsed_seconds.max()))
    return pd.DataFrame(rows)


def completed(status_dir, seed, condition):
    path = status_dir / f"status_{seed}_{condition}.json"
    status = json.loads(path.read_text())
    if status["state"] != "done":
        raise RuntimeError(f"{path.name} reports {status['state']}")
    run = ROOT / status["run_dir"]
    settings = json.loads((run / "action_condition.json").read_text())
    if settings["smoke_test"] or (settings["seed"], settings["condition"]) != (seed, condition):
        raise ValueError(f"Unexpected run configuration at {run}")
    return run


def scores(run, split="val"):
    frame = pd.read_csv(run / f"evaluation_{split}" / "per_clip_metrics.csv")
    if not frame.split.eq(split).all():
        raise ValueError(f"Unexpected split for {run}")
    return frame[frame.horizon.isin([5, 10])]


def paired(reference, candidate, experiment, seed):
    keys = ["model", "horizon", "clip_id"]
    left, right = reference.set_index(keys).sort_index(), candidate.set_index(keys).sort_index()
    if not left.index.equals(right.index) or not left.index.is_unique:
        raise ValueError(f"Unmatched evaluation clips for {experiment}, seed {seed}")
    rng = np.random.default_rng(seed)
    rows = []
    for (model, h), group in left.groupby(level=["model", "horizon"]):
        same = right.loc[group.index]
        idx = rng.integers(0, len(group), size=(2000, len(group)))
        for metric in METRICS:
            a, b = group[metric].to_numpy(), same[metric].to_numpy()
            if metric == "mse":
                point = (b.mean() / a.mean() - 1) * 100
                distribution = (b[idx].mean(axis=1) / a[idx].mean(axis=1) - 1) * 100
            else:
                point = b.mean() - a.mean()
                distribution = b[idx].mean(axis=1) - a[idx].mean(axis=1)
            low, high = np.percentile(distribution, [2.5, 97.5])
            rows.append(dict(experiment=experiment, seed=seed, model=model, horizon=h, metric=metric,
                             reference=a.mean(), candidate=b.mean(), change=point,
                             ci_low=low, ci_high=high, clips=len(a)))
    return pd.DataFrame(rows)


def freeze(status_dir, output):
    conditions = {4621: ["aligned", "noaction", "ssim", "scaled"], 4622: ["aligned", "noaction"]}
    runs = {(seed, cond): completed(status_dir, seed, cond)
            for seed, values in conditions.items() for cond in values}
    configs = {key: json.loads((run / "config.json").read_text()) for key, run in runs.items()}
    for (seed, cond), config in configs.items():
        baseline = configs[seed, "aligned"]
        keys = ["device", "torch_version", "width", "batch_size", "epochs", "learning_rate", "train_horizon"]
        if cond != "scaled":
            keys.append("manifest_sha256")
        if any(config[key] != baseline[key] for key in keys):
            raise ValueError(f"Inconsistent protocol for seed {seed}, condition {cond}")
    frames = {key: scores(run) for key, run in runs.items()}
    for key, frame in frames.items():
        if not frame.groupby(["model", "horizon"]).size().eq(100).all():
            raise ValueError(f"Expected 100 validation clips per model and horizon for {key}")
    changes = []
    for (seed, cond), candidate in frames.items():
        if cond != "aligned":
            changes.append(paired(frames[seed, "aligned"], candidate, cond, seed))
    comparisons = pd.concat(changes, ignore_index=True)
    comparisons.to_csv(output / "paired_validation.csv", index=False)
    comparisons[comparisons.experiment == "noaction"].groupby(
        ["model", "horizon", "metric"]).change.agg(["mean", "std", "count"]).to_csv(
            output / "noaction_seed_spread.csv")
    summaries = []
    for (seed, cond), frame in frames.items():
        summaries.append(frame.groupby(["model", "horizon"])[METRICS].mean().reset_index().assign(seed=seed, condition=cond))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(output / "validation_summary.csv", index=False)

    candidates = summary[(summary.seed == 4621) & (summary.model == B) & (summary.horizon == 10)
                         & summary.condition.isin(["aligned", "ssim", "scaled"])]
    choice = candidates.sort_values(["mse", "condition"]).iloc[0]
    run = runs[4621, choice.condition]
    settings = json.loads((run / "action_condition.json").read_text())
    frozen = dict(seed=4621, condition=choice.condition, run_dir=str(run.relative_to(ROOT)),
                  data=settings["data"], validation_h10_mse=choice.mse,
                  rule="Lowest Model B validation h10 MSE among aligned baseline, SSIM loss and expanded data; seed 4621.",
                  checkpoint_sha256={name: hashlib.sha256((run / f"{name}_best.pt").read_bytes()).hexdigest()
                                     for name in (A, B)})
    with (output / "frozen_test_choice.json").open("x") as stream:
        json.dump(frozen, stream, indent=2)
    return frozen


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def report(output):
    raw = json.loads((output / "action_timing.json").read_text())
    budget = pd.read_csv(output / "compute_matched_validation.csv")
    matched = budget[budget.budget == "equal model-step evaluations"].mse_percent_lower
    timed = budget[budget.budget == "same elapsed-time cap"].mse_percent_lower
    parts = [
        "# BAIR follow-up experiments",
        "## Action timing in the original TFRecords",
        f"All {raw['exact_action_sequences']} action sequences in the official 256-clip shard "
        "match the community re-encode exactly, in clip order. The original shard has 255 clips "
        "with even-phase command pairs and one with odd-phase pairs. The repetition is already "
        "present in the original release.",
        "At lag zero, the X and Y commands correlate with the next recorded end-effector displacement "
        "at 0.886 and 0.768, respectively. This was the strongest correlation on both axes "
        "across lags −3 through +3. The timing check used commands and recorded positions "
        "without evaluating predictions on the held-out clips.",
        "## Compute-matched Models A and B",
        f"Using the three existing T4 training histories, Model B had {matched.mean():.1f}% ± "
        f"{matched.std():.1f} percentage points lower validation h10 MSE under an equal budget "
        "of model-step evaluations. Two epochs of the five-step rollout equal ten epochs of "
        "one-step training under this budget. Each model used the lowest validation h10 MSE "
        "available within its cap. With a common elapsed-time cap based on A’s ten epochs, "
        f"B had {timed.mean():.1f}% ± {timed.std():.1f} percentage points lower MSE. "
        "The elapsed times include validation and came from concurrent T4 jobs. The model-step "
        "budget matches the dominant network work. Optimizer steps and validation passes differ.",
        "The values are mean ± sample SD across seeds. These retrospective comparisons use logged "
        "validation MSE. PSNR and SSIM were unavailable at the budget-limited checkpoints.",
    ]
    choice_file = output / "frozen_test_choice.json"
    if not choice_file.exists():
        parts.extend([
            "## Training in progress",
            "The Mac GPU runs use paired aligned and no-command conditions for seeds 4621 and 4622. "
            "The SSIM-loss and expanded-data runs use seed 4621. The expanded training set has "
            "1,900 clips and shares the original 100 validation clips and 256 test clips.",
            "The final model choice will use the lowest Model B validation h10 MSE among the aligned "
            "baseline, MSE + 0.1 × (1 − SSIM), and expanded-data runs. The script records the choice "
            "and checkpoint hashes before evaluating it once on the test split.",
        ])
    else:
        freeze_record = json.loads(choice_file.read_text())
        comparisons = pd.read_csv(output / "paired_validation.csv")
        spread = pd.read_csv(output / "noaction_seed_spread.csv")
        summary = pd.read_csv(output / "validation_summary.csv")
        parts.extend([
            "## No-command controls",
            "Both conditions were retrained on the same Apple M2 GPU for each of seeds 4621 and 4622. "
            "The earlier seed 4620 T4 control is reported in the December 8 write-up. MSE changes "
            "are relative percentages. PSNR and SSIM changes are absolute. Each table entry gives "
            "the mean change ± sample SD across the paired seeds. Per-seed 95% clip-bootstrap "
            "intervals are in the accompanying CSV.",
            markdown_table(["Model", "Horizon", "MSE change (%)", "PSNR change (dB)", "SSIM change"],
                           ((model, h, *(f"{group.loc[m, 'mean']:+.3f} ± {group.loc[m, 'std']:.3f}"
                                         for m in METRICS))
                            for (model, h), values in spread.groupby(["model", "horizon"])
                            for group in [values.set_index("metric")])),
            "## SSIM loss and training-set scaling",
            "All comparisons use seed 4621 and the same 100 validation clips. The SSIM run adds "
            "0.1 × (1 − SSIM) to Model B’s training loss. The scaling run increases training from "
            "900 to 1,900 clips and keeps the epoch count fixed, increasing the number of updates. "
            "Checkpoint selection uses validation h10 MSE for every run.",
            markdown_table(["Condition", "Horizon", "MSE change (%)", "PSNR change (dB)", "SSIM change"],
                           ((condition, h, *(f"{group.loc[m, 'change']:+.3f} "
                                            f"[{group.loc[m, 'ci_low']:+.3f}, {group.loc[m, 'ci_high']:+.3f}]"
                                            for m in METRICS))
                            for (condition, h), values in comparisons[
                                comparisons.model.eq(B) & comparisons.experiment.isin(["ssim", "scaled"])
                            ].groupby(["experiment", "horizon"])
                            for group in [values.set_index("metric")])),
        ])
        h5 = summary[(summary.seed == 4621) & (summary.horizon == 5)]
        persistence = h5[h5.condition.eq("ssim") & h5.model.eq("persistence")].ssim.item()
        baseline = h5[h5.condition.eq("aligned") & h5.model.eq(B)].ssim.item()
        variant = h5[h5.condition.eq("ssim") & h5.model.eq(B)].ssim.item()
        parts.extend([
            f"At h5, persistence SSIM was {persistence:.3f}. Model B scored {baseline:.3f} "
            f"with MSE loss and {variant:.3f} with the SSIM term.",
            "## Frozen test evaluation",
            f"The validation rule selected **{freeze_record['condition']}** at h10 MSE "
            f"{freeze_record['validation_h10_mse']:.6f}. The test used the frozen run "
            f"`{freeze_record['run_dir']}`.",
        ])
        test_run = ROOT / freeze_record["run_dir"]
        test = scores(test_run, split="test")
        groups = test.groupby(["model", "horizon"])
        if len(groups) != 6 or not groups.clip_id.nunique().eq(256).all():
            raise ValueError("Expected 256 scored test clips per model and horizon")
        test_summary = groups[METRICS].mean().reset_index()
        parts.append(markdown_table(["Model", "Horizon", "MSE", "PSNR (dB)", "SSIM"],
                                    ((row.model, row.horizon, f"{row.mse:.6f}", f"{row.psnr:.3f}", f"{row.ssim:.3f}")
                                     for row in test_summary.itertuples())))
        test_pairs = pd.read_csv(test_run / "evaluation_test" / "paired_comparisons.csv")
        for ref, h, label in [("persistence", 5, "persistence"), (A, 10, "Model A")]:
            pair = test_pairs[(test_pairs.reference == ref) & (test_pairs.candidate == B)
                              & (test_pairs.horizon == h)].iloc[0]
            parts.append(f"At h{h}, Model B had {pair.improvement_percent:.1f}% lower MSE than "
                         f"{label} (95% clip bootstrap {pair.ci_low:.1f}% to {pair.ci_high:.1f}%).")
        parts.append("On the test split, Model B also beat persistence on PSNR. Persistence "
                     "had higher SSIM at both horizons.")
    parts.append("[Official BAIR TFRecord reference](https://www.tensorflow.org/hub/tutorials/tweening_conv3d)")
    (ROOT / "BAIR_followup_report_20261210.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--status-dir", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = compute_matched()
    data.to_csv(args.output / "compute_matched_validation.csv", index=False)
    print(data.to_string(index=False))
    if args.status_dir:
        print(json.dumps(freeze(args.status_dir, args.output)))

    if args.report:
        report(args.output)
