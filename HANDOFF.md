# BAIR CNN — handoff (8 Dec 2026)

For anyone picking this project up. Branch: `experiments/action-ablation-repro` (based on `main` at `ea06fb5`). `main` and the first-draft report are unchanged.

## Where things stand

| Item | Status | Where |
|---|---|---|
| First-draft results (seed 4620, Apple MPS) | Unchanged | `BAIR_first_draft_report.md`, `artifacts/.../run_20261117T163624_197610Z/` |
| Exp 1: reproduce saved validation eval | **Done**, matches to ~1e-6 | `artifacts/bair_hf_aux1_v1/addendum_20261204/exp1_repro_val/` |
| Exp 2: inference-time action sensitivity (real / average / shuffled commands) | **Done**, 100 val clips | `.../addendum_20261204/exp2_action_sensitivity_val/` |
| Data check: commands held for two frames | **Done** | `.../addendum_20261204/data_*.csv`, figure in `figures/` |
| Exp 4: training seeds 4621, 4622 (+ 4620 re-run on the same GPU) | **Running** on Colab T4, 8 Dec | `notebooks/colab_next_steps/` |
| Exp 3: retrained no-command control (A and B, seed 4620) | **Running** on Colab T4, 8 Dec | same notebook |
| Exp 5: compute-matched A vs B; scaling beyond the subset | Not started | — |
| Check command pairing against original BAIR TFRecords | Not started | — |

Write-up of Exp 1–2 with numbers, commands and limitations: `BAIR_checkin_addendum_20261204.md`.

## Key results so far (validation, 100 clips, seed 4620)

- With real commands, Model B has 51.5% lower MSE than persistence at h5 and 45.8% lower than Model A at h10.
- With the training-mean command at every step, B vs persistence at h5 drops to 2.7% (CI −1.7 to 6.3, a tie). With shuffled commands B is 14.6% worse than persistence. B still beats A at h10 (27.3% and 16.2%).
- **Metric caveat:** persistence wins SSIM at every horizon, even against B with real commands (h5: 0.837 vs 0.782). B beats persistence on MSE and PSNR (h5 PSNR 20.89 vs 18.58 dB), not on SSIM. Report MSE, PSNR and SSIM together.
- Every clip repeats each command for two consecutive steps (1,250/1,256 even-phase, 6 odd-phase), so frame/action alignment can only be checked to within two frames.
- The dataset is the community re-encoded `guyuchao/BAIR` subset (shards 0 and 4, `image_aux1`), not the original TFRecords.

## Code added on this branch

| File | What it does |
|---|---|
| `scripts/numpy_bair.py` | Torch-free port of `ActionVideoModel`, `rollout` and notebook-03 metrics; reads `.pt` checkpoints directly. Used where PyTorch was unavailable. |
| `scripts/exp1_reproduce_val.py` | Re-evaluates saved checkpoints on val and compares with saved CSVs. |
| `scripts/exp2_action_sensitivity.py` | Aligned / zero / shuffled (seeded derangement) / ±1-shift commands; paired per-clip bootstrap. |
| `scripts/addendum_figures.py` | Figures in `addendum_20261204/figures/`. |
| `notebooks/colab_next_steps/BAIR_next_steps_colab.ipynb` | Colab GPU notebook for Exp 3 and Exp 4: smoke test, then 4 jobs in parallel, then `analyze.py`. |
| `notebooks/colab_next_steps/run_job.py` | Runs notebooks 02 and 03 unchanged except seed, run path, in-memory clip cache (same values) and, for `noaction`, standardized-zero commands in training, selection and evaluation. |
| `notebooks/colab_next_steps/analyze.py` | Per-run MSE/PSNR/SSIM, seed spread, headline comparisons in all three metrics, no-command vs aligned with 95% clip bootstrap. |

## How to run

```bash
# Exp 1-2 (CPU, no PyTorch needed; ~2 min)
python scripts/exp1_reproduce_val.py --out artifacts/bair_hf_aux1_v1/<new_dir>/exp1
python scripts/exp2_action_sensitivity.py --out artifacts/bair_hf_aux1_v1/<new_dir>/exp2
```

Exp 3–4: open `notebooks/colab_next_steps/BAIR_next_steps_colab.ipynb` in Colab with a GPU runtime and Run all. On a T4 the four jobs run in parallel; Model A trained in about 5 minutes, and the full set should take well under an hour. Keep the tab open. The last cells print a JSON summary and zip the run folders without checkpoints.

## Conventions and gotchas

- `action[t]` drives `frame[t] → frame[t+1]`; evaluation uses window start 0, 3 context frames, 10 targets, actions `[2:12]`.
- Checkpoint selection is val h10 MSE (preregistered); keep it so runs stay comparable.
- Test split untouched since the first draft. Freeze comparisons on val before any new test run.
- **Windows:** clone with `git clone -c core.autocrlf=false ...`. Otherwise Git rewrites `manifest.csv` with CRLF line endings, the SHA-256 check in notebook 02 fails, and nothing trains (this happened on 4 Dec).
- Seed variation (between training runs) and clip-bootstrap intervals (within one run) answer different questions; report them separately.
- The seed 4620 re-run on the T4 is on a different device from the original MPS run. Compare seeds using runs from the same device.
- Use new run/output directories; scripts refuse to overwrite. Keep `.pt` checkpoints out of commits.

## Open questions

1. Do the gaps (B vs A, B vs persistence) hold across training seeds? (Exp 4, results pending.)
2. How much do commands help when a model is trained without them? (Exp 3, results pending.)
3. Is the two-frame command repetition in the robot data or introduced by the re-encode?
4. Why does B lose to persistence on SSIM: blur from MSE training? A perceptual or SSIM term in the loss would test that.
