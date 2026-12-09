# BAIR video prediction — check-in addendum (2026-12-04)

This addendum extends [`BAIR_first_draft_report.md`](BAIR_first_draft_report.md), which is unchanged. Everything new here is **validation-only** (100 clips) and uses the **saved seed-4620 checkpoints** from `artifacts/bair_hf_aux1_v1/run_20261117T163624_197610Z/`. No model was retrained and no new test-set evaluation was run.

| | |
|---|---|
| Branch | `experiments/action-ablation-repro` (local; not pushed) |
| Base commit | `ea06fb57a1ac84ffe00da973b758fd0e3255b311` (= check-in commit) |
| Manifest SHA-256 | `4f5a0a961871b4df1fa7ce0d28d2eb9d434cd7f51a00ece6ab0f4e05253da94a` (verified) |
| Splits | 900 train / 100 val / 256 test (test untouched) |
| New outputs | `artifacts/bair_hf_aux1_v1/addendum_20261204/` |
| Compute | Linux CPU, Python 3.13, NumPy/SciPy/pandas. **PyTorch was not available**, so evaluation used a NumPy port (`scripts/numpy_bair.py`) validated against the saved MPS outputs (Experiment 1). |

## Status of the planned experiments

| # | Experiment | Status |
|---|---|---|
| 1 | Reproduce saved validation evaluation | **Done** — reproduced within float32 tolerance |
| 2 | Inference-time action sensitivity (aligned / zero / shuffled) | **Done** — 100 val clips, both models, persistence control |
| 3 | Retrained no-action control | **Not run** — needs PyTorch training |
| 4 | Additional training seeds (4621, 4622) | **Not run** — needs PyTorch training |
| 5 | Compute-matched A vs B | **Not run** |

Seed variation across *training* runs is therefore still unmeasured. All intervals below are clip-bootstrap intervals conditional on the single seed-4620 run.

## Experiment 1 — the saved validation evaluation reproduces

The NumPy port reads the `.pt` checkpoints directly (zip + restricted unpickler, no code execution), reimplements `ActionVideoModel` and `rollout` from notebook 02 in float32, and reimplements notebook 03's `score_clip` with skimage-equivalent SSIM (7×7 uniform window, sample covariance, data range 1, channel mean).

- **Inputs checked:** manifest hash matches `metadata.json` and both checkpoint configs; train/val clip IDs are disjoint; checkpoint action mean/std equal `action_stats.npz`; actions `[2:12]` drive frames `2→3 … 11→12` with context frames `0–2` (window start 0), as in notebook 03. Rollouts feed back only the model's own predictions, so no target frames enter the inputs.
- **Per-clip agreement (3,000 rows per model, joined on clip ID × model × horizon):** max relative difference 2.3e-6 (MSE), 4.9e-7 (PSNR), 4.2e-6 (SSIM), 3.4e-6 (motion MSE); motion-pixel counts and empty-mask patterns identical.
- **Summary and paired comparisons:** summary metrics within 1.0e-6 relative; paired improvements and bootstrap bounds within 4e-6 percentage points (A vs persistence h5 23.11% [12.24, 32.13]; B vs persistence h5 51.45% [45.15, 56.37]; B vs A h10 45.79% [41.50, 49.86]).
- **Independent check:** recomputed horizon-10 MSE equals each checkpoint's stored training-time `val_h10_mse` (A 0.0239911, epoch 2; B 0.0130053, epoch 8). The evaluation pipeline therefore matches the one used for checkpoint selection.

Remaining differences are float32 summation order (MPS vs CPU BLAS). I treat a relative tolerance of 1e-5 as "reproduced".

Outputs: `addendum_20261204/exp1_repro_val/` (`agreement_vs_saved.csv`, `summary_vs_saved.csv`, `paired_comparisons.csv`, `run_info.json`).

## Experiment 2 — the checkpoints rely on the commands, Model B most

Checkpoints, context frames, targets, clip order and rollout code are fixed; only the 10-step command sequence changes.

| Condition | Definition |
|---|---|
| aligned | The clip's own standardized actions (the baseline) |
| zero | All-zero standardized actions = the training-mean command at every step |
| shuffled | Whole sequences reassigned by a seeded derangement (seed 4620; no clip keeps its own; time order preserved). Mapping in `shuffle_mappings.csv` |
| shuffled, seeds 4621–4624 | Four further derangements, to show mapping-to-mapping spread |
| shift −1 / +1 *(exploratory, not preregistered)* | The clip's own actions taken one step earlier/later |

Persistence was bit-identical across all conditions (max |Δ| = 0), as required for the invariant control.

**Paired change in MSE vs aligned (100 val clips; 95% clip-bootstrap interval, 2,000 resamples):**

| Model | Horizon | Aligned MSE | Zero | Shuffled (seed 4620) | Shuffled, 5 mappings (range) |
|---|---:|---:|---:|---:|---:|
| A | 1 | 0.00635 | +1.7% [−4.0, +6.7] | +19.4% [+11.3, +28.7] | +16.6 to +21.3% |
| A | 5 | 0.01375 | +59.3% [+46.6, +73.2] | +69.0% [+54.4, +86.0] | +69.0 to +77.1% |
| A | 10 | 0.02399 | +30.2% [+22.6, +38.1] | +32.4% [+23.0, +42.2] | +32.4 to +37.3% |
| B | 1 | 0.00629 | −2.8% [−9.2, +3.4] | +24.7% [+15.3, +35.6] | +20.6 to +24.7% |
| B | 5 | 0.00868 | +100.5% [+82.6, +117.8] | +136.0% [+111.0, +162.9] | +136.0 to +154.8% |
| B | 10 | 0.01301 | +74.6% [+58.0, +92.8] | +104.7% [+81.0, +129.1] | +95.6 to +113.0% |

At horizons 5 and 10, 80–92% of clips got worse under zero or shuffled commands.

**What this does to the headline comparisons (notebook-03 bootstrap):**

| Condition | A vs persistence, h5 | B vs persistence, h5 | B vs A, h10 |
|---|---:|---:|---:|
| aligned | 23.1% [12.2, 32.1] | 51.5% [45.2, 56.4] | 45.8% [41.5, 49.9] |
| zero | −22.5% [−31.9, −15.2] | 2.7% [−1.7, 6.3] | 27.3% [23.8, 30.9] |
| shuffled | −30.0% [−46.4, −16.4] | −14.6% [−30.6, −1.2] | 16.2% [12.2, 20.4] |

(Positive = candidate has lower MSE.)

**Interpretation, scoped to this run:**

1. Both checkpoints use the commands. With wrong or uninformative commands, multi-step MSE rises by 30–155%. Model B's advantage over persistence disappears with mean commands (h5 interval includes 0) and reverses with shuffled ones.
2. Model B depends on the commands more than A does. Some of B's advantage over A survives without informative commands (27% with zero, 16% with shuffled, versus 46% aligned). By this rough reading, about 40–65% of the B-vs-A gap at h10 (18–30 of 46 points) comes from better use of the commands, and the rest is command-independent (for example, better-calibrated blur under self-fed rollouts). The retrained no-action control (Experiment 3) is needed to separate these properly.
3. At horizon 1, mean commands cost nothing measurable (both intervals include 0), but shuffled commands do (+19–25%). An "average" command is a reasonable one-step guess, while a confidently wrong one is not.
4. These are **inference-time sensitivity** results for checkpoints trained with aligned commands. They show the trained models rely on the commands. They do not show how well a model trained without commands would do.

Outputs: `addendum_20261204/exp2_action_sensitivity_val/` (per-clip metrics for every condition, `paired_changes_vs_aligned.csv` for all horizons, `per_clip_deltas_h1_5_10.csv`, `paired_comparisons_by_condition.csv`, `shuffle_mappings.csv`, `run_info.json`).

Figures (`addendum_20261204/figures/`):
- `exp2_mse_by_horizon_by_condition.png` — full horizon curves per model and condition
- `exp2_pct_change_vs_aligned.png` — paired % change with intervals at h1/5/10
- `exp2_prediction_grid_val_clip0.png` — fixed clip `01b0b58af2c6b76321b9` (notebook 03's grid clip), all conditions

## Data finding — commands are held for two frames

While checking the timing shifts, I found that every clip in this subset repeats each command for two consecutive steps: 1,250 of 1,256 clips have `action[2k] == action[2k+1]`, and the other 6 have the same pattern offset by one. Mean true frame-to-frame change alternates in step with this pattern (about 3–4 vs 7–8 intensity units on a 0–255 scale; `figures/data_action_pairing_and_motion.png`).

Consequences:
- The one-step `action[t] → frame[t]→frame[t+1]` convention can only be checked at two-step resolution in this subset. Shifting commands +1 step is a no-op at horizon 1 for 99% of clips by construction, while −1 is not (+13–14% h1 MSE). This is consistent with the paired structure, not evidence that the alignment is correct.
- Both shifts degrade multi-step MSE (B: −1 gives +27% at h5, +1 gives +56% at h5), so the models are sensitive to timing at this resolution.
- Whether the repetition comes from the original collection rate or from the community re-encode is not established here. It should be checked against the original BAIR TFRecords before any claim about physical timing.

## Limitations

- One training seed (4620), one camera (`image_aux1`), a 1,000-clip source-order subset of community-reencoded video. All intervals are clip-level, conditional on this single training run.
- Experiment 2 perturbs inputs at inference only. Out-of-distribution commands (shuffled) and the mean command (zero) test reliance on the commands, not the value of the commands for learning.
- Evaluation ran in a NumPy port on CPU, not PyTorch/MPS. Agreement with the saved outputs is about 1e-6 relative, so this does not affect any reported digit.
- The test split was not re-evaluated, and the historical test figures in the first-draft report stand as written. Comparisons and selection rules for Experiments 3–5 should be frozen on validation before any new test run.
- The timing shifts and the extra shuffle mappings are exploratory additions, not part of the preregistered plan.

## Remaining work (needs a PyTorch environment)

1. **Experiment 3:** train A and B with standardized-zero commands in training, selection and evaluation (same initialization, windows, order and hyperparameters), paired with aligned-command training. Run `notebooks/02` with the action tensor zeroed in `BAIRWindows.__getitem__` behind a config flag, then evaluate with `notebooks/03` on `SPLIT="val"`.
2. **Experiment 4:** seeds 4621 and 4622 with the committed split and action stats. Report per-seed results, mean and spread, kept separate from clip-bootstrap intervals. Training took about 23 min (A) and 35 min (B) per seed on MPS.
3. Check action pairing against the original BAIR TFRecords.
4. Optional Experiment 5 (compute-matched A vs B).

## Reproduce

From the repository root (Python ≥ 3.11 with numpy, scipy, pandas, matplotlib; PyTorch not required):

```bash
git checkout experiments/action-ablation-repro
python scripts/exp1_reproduce_val.py   --out artifacts/bair_hf_aux1_v1/addendum_20261204/exp1_repro_val
python scripts/exp2_action_sensitivity.py --out artifacts/bair_hf_aux1_v1/addendum_20261204/exp2_action_sensitivity_val
python scripts/addendum_figures.py
```

Each script refuses to overwrite an existing output directory. Smoke tests are kept, labeled, in `addendum_20261204/smoke_exp1_val5/` (5 clips) and `smoke_exp2_val8/` (8 clips). Run time on 2 CPU cores: about 13 s (Exp 1) and 2 min (Exp 2).
