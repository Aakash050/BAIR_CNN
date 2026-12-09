# BAIR video prediction — seed repeats and no-command control (8 Dec 2026)

Follows `BAIR_checkin_addendum_20261204.md`. All numbers are on the **validation split (100 clips)**; the test split is still untouched. Metrics: MSE (lower is better), PSNR in dB (higher is better), SSIM (higher is better), at horizons 5 and 10.

## Setup

| | |
|---|---|
| Where | Google Colab, Tesla T4, PyTorch 2.14.1+cu130; four jobs in parallel, about 24 minutes each |
| Code | `notebooks/colab_next_steps/` (runs notebooks 02 and 03 unchanged except seed, run path, an in-memory clip cache with identical values, and the zero-command switch) |
| Base commit of training code | `ea06fb5` |
| Smoke test | 1 epoch × 3 batches, seed 1, no-command path: `run_20261209T032349_491413Z` (labelled `smoke_test: true`; not a result) |
| Check | Persistence matches the original run to within 1.5e-8 MSE on every clip and horizon, in every new run |

| Run folder (`artifacts/bair_hf_aux1_v1/`) | Seed | Commands | Device |
|---|---|---|---|
| `run_20261117T163624_197610Z` | 4620 | aligned | Apple MPS (original, 17 Nov) |
| `run_20261209T032417_595828Z` | 4620 | aligned | T4 |
| `run_20261209T032417_606274Z` | 4621 | aligned | T4 |
| `run_20261209T032417_537644Z` | 4622 | aligned | T4 |
| `run_20261209T032416_433236Z` | 4620 | **none** (standardized zero in training, selection and evaluation) | T4 |

## 1. Seed repeats: the headline results hold

Three training seeds on the same T4. Seed spread is between training runs (mean ± SD, n = 3), separate from the clip-bootstrap intervals inside each run.

| Comparison | Metric | 4620 | 4621 | 4622 | Mean ± SD |
|---|---|---:|---:|---:|---:|
| B vs persistence, h5 | MSE, % lower | 53.8 | 54.2 | 48.2 | **52.1 ± 3.4** |
| | PSNR, dB gain | +2.51 | +2.53 | +2.06 | **+2.37 ± 0.27** |
| | SSIM difference | −0.041 | −0.048 | −0.062 | **−0.050 ± 0.010** |
| B vs A, h10 | MSE, % lower | 45.3 | 46.4 | 39.9 | **43.9 ± 3.5** |
| | PSNR, dB gain | +2.77 | +2.89 | +2.33 | **+2.66 ± 0.29** |
| | SSIM difference | +0.133 | +0.152 | +0.126 | **+0.137 ± 0.014** |
| A vs persistence, h5 | MSE, % lower | 34.5 | 31.6 | 35.4 | 33.8 ± 1.9 |
| | SSIM difference | −0.101 | −0.128 | −0.120 | −0.116 ± 0.014 |

- **B beats A in every seed on all three metrics.** The smallest gap is still about 40% lower MSE at h10.
- **B beats persistence on MSE and PSNR in every seed, but loses on SSIM in every seed.** B's predictions are blurrier than the real frames; MSE and PSNR reward a good blurry average, while SSIM penalizes the blur. A claim of "better than persistence" has to say which metric.
- Each seed's clip-bootstrap intervals for B vs persistence (h5) and B vs A (h10) exclude zero and clear the proposal's 10% target (lowest bound 35.9%, seed 4622 B vs A).

**Device difference.** The same seed (4620) gives different numbers on the T4 than on the original Mac. Model A changes most: the T4 run selected epoch 10 rather than epoch 2, and its h5 MSE is 0.0117 vs 0.0138. Model B is close: h10 MSE 0.0124 vs 0.0130, B vs A 45.3% vs 45.8%. Device and nondeterminism matter about as much as the seed for Model A, so only compare runs from the same device.

## 2. No-command control: commands help, and B's lead is partly independent of them

Models A and B retrained from the same seed (4620), on the same windows and in the same order, with the command input set to standardized zero throughout. Changes are relative to the aligned T4 run of seed 4620, with a 95% clip bootstrap.

| Model | Horizon | MSE change without commands | PSNR change (dB) | SSIM change |
|---|---:|---:|---:|---:|
| A | 5 | +55.1% [43.6, 67.3] | −1.75 [−2.01, −1.49] | −0.063 [−0.070, −0.056] |
| A | 10 | +25.9% [18.9, 33.9] | −1.00 [−1.23, −0.77] | −0.044 [−0.050, −0.037] |
| B | 5 | +64.1% [53.3, 75.3] | −1.94 [−2.19, −1.68] | −0.042 [−0.049, −0.036] |
| B | 10 | +49.0% [38.9, 60.7] | −1.63 [−1.89, −1.36] | −0.043 [−0.050, −0.037] |

Headline comparisons for the models trained **without** commands (from notebook 03's own paired comparisons):

| Comparison | With commands (T4, 4620) | Without commands |
|---|---:|---:|
| B vs persistence, h5, MSE % lower | 53.8 [47.4, 58.7] | **24.1 [17.2, 29.8]** |
| A vs persistence, h5, MSE % lower | 34.5 [24.7, 42.3] | −1.7 [−10.3, 5.1] |
| B vs A, h10, MSE % lower | 45.3 [42.1, 48.5] | **35.3 [31.9, 38.5]** |

What this shows:

1. **Commands make both models better on every metric.** Every interval excludes zero. Training without them raises B's MSE by about 50–64% at h5–h10.
2. **A model trained without commands learns to compensate.** On 4 Dec, giving the trained B the average command at test time left it tied with persistence (+2.7% at h5). B trained without commands from the start still beats persistence by 24%. The test-time perturbation overstated how much of B's lead depends on the commands. Model A trained without commands only ties persistence.
3. **Most of B's advantage over A comes from multi-step training itself.** Without commands, B still beats A by 35% at h10, against 45% with commands. On this measure the commands add about 10 of the 45 points. That is less than the 40–65% suggested by the test-time perturbation, which measured something different (reliance on commands, not their value during training).
4. Without commands, B still loses to persistence on SSIM (h5: 0.754 vs 0.837).

## Limitations

- Three training seeds on one device; the no-command control has one seed.
- Validation only; one camera; the community re-encoded 1,000-clip subset.
- Commands repeat for two frames in this subset (see the 4 Dec addendum), so timing is only checked to within two steps.
- Checkpoint selection is val h10 MSE (preregistered). Selecting on SSIM could change the SSIM picture.

## Next steps

1. Seeds for the no-command control (4621, 4622) to put a seed spread on section 2.
2. Check the command pairing against the original BAIR TFRecords.
3. Test whether a loss term that rewards sharpness (SSIM or perceptual) closes the SSIM gap with persistence.
4. Compute-matched A vs B; scale beyond the subset. Then freeze choices and run the test split once.
