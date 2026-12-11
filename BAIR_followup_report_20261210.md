# BAIR follow-up experiments

## Action timing in the original TFRecords

All 256 action sequences in the official 256-clip shard match the community re-encode exactly, in clip order. The original shard has 255 clips with even-phase command pairs and one with odd-phase pairs. The repetition is already present in the original release.

At lag zero, the X and Y commands correlate with the next recorded end-effector displacement at 0.886 and 0.768, respectively. This was the strongest correlation on both axes across lags −3 through +3. The timing check used commands and recorded positions without evaluating predictions on the held-out clips.

## Compute-matched Models A and B

Using the three existing T4 training histories, Model B had 26.8% ± 0.9 percentage points lower validation h10 MSE under an equal budget of model-step evaluations. Two epochs of the five-step rollout equal ten epochs of one-step training under this budget. Each model used the lowest validation h10 MSE available within its cap. With a common elapsed-time cap based on A’s ten epochs, B had 30.7% ± 3.0 percentage points lower MSE. The elapsed times include validation and came from concurrent T4 jobs. The model-step budget matches the dominant network work. Optimizer steps and validation passes differ.

The values are mean ± sample SD across seeds. These retrospective comparisons use logged validation MSE. PSNR and SSIM were unavailable at the budget-limited checkpoints.

## No-command controls

Both conditions were retrained on the same Apple M2 GPU for each of seeds 4621 and 4622. The earlier seed 4620 T4 control is reported in the December 8 write-up. MSE changes are relative percentages. PSNR and SSIM changes are absolute. Each table entry gives the mean change ± sample SD across the paired seeds. Per-seed 95% clip-bootstrap intervals are in the accompanying CSV.

| Model | Horizon | MSE change (%) | PSNR change (dB) | SSIM change |
| --- | --- | --- | --- | --- |
| model_a_single_step | 5 | +50.404 ± 5.753 | -1.519 ± 0.158 | -0.041 ± 0.020 |
| model_a_single_step | 10 | +24.244 ± 7.589 | -0.869 ± 0.304 | -0.020 ± 0.014 |
| model_b_multi_step | 5 | +64.201 ± 3.673 | -1.942 ± 0.124 | -0.043 ± 0.012 |
| model_b_multi_step | 10 | +42.965 ± 5.518 | -1.444 ± 0.090 | -0.032 ± 0.009 |
| persistence | 5 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| persistence | 10 | +0.000 ± 0.000 | +0.000 ± 0.000 | +0.000 ± 0.000 |

## SSIM loss and training-set scaling

All comparisons use seed 4621 and the same 100 validation clips. The SSIM run adds 0.1 × (1 − SSIM) to Model B’s training loss. The scaling run increases training from 900 to 1,900 clips and keeps the epoch count fixed, increasing the number of updates. Checkpoint selection uses validation h10 MSE for every run.

| Condition | Horizon | MSE change (%) | PSNR change (dB) | SSIM change |
| --- | --- | --- | --- | --- |
| scaled | 5 | -12.042 [-16.553, -7.336] | +0.674 [+0.504, +0.841] | +0.023 [+0.019, +0.027] |
| scaled | 10 | -16.229 [-21.793, -9.619] | +0.766 [+0.527, +0.988] | +0.028 [+0.022, +0.033] |
| ssim | 5 | -5.722 [-9.222, -2.439] | +0.282 [+0.161, +0.411] | +0.040 [+0.037, +0.043] |
| ssim | 10 | +0.916 [-2.697, +4.557] | +0.017 [-0.136, +0.165] | +0.049 [+0.045, +0.053] |

At h5, persistence SSIM was 0.837. Model B scored 0.788 with MSE loss and 0.828 with the SSIM term.

## Frozen test evaluation

The validation rule selected **scaled** at h10 MSE 0.010807. The test used the frozen run `artifacts/bair_hf_aux1_v1/run_20261210T220121_133570Z`.

| Model | Horizon | MSE | PSNR (dB) | SSIM |
| --- | --- | --- | --- | --- |
| model_a_single_step | 5 | 0.012665 | 19.286 | 0.710 |
| model_a_single_step | 10 | 0.022545 | 16.774 | 0.581 |
| model_b_multi_step | 5 | 0.008604 | 21.018 | 0.788 |
| model_b_multi_step | 10 | 0.011846 | 19.624 | 0.722 |
| persistence | 5 | 0.020114 | 18.407 | 0.822 |
| persistence | 10 | 0.025239 | 17.315 | 0.782 |

At h5, Model B had 57.2% lower MSE than persistence (95% clip bootstrap 53.7% to 60.5%).

At h10, Model B had 47.5% lower MSE than Model A (95% clip bootstrap 44.9% to 49.9%).

On the test split, Model B also beat persistence on PSNR. Persistence had higher SSIM at both horizons.

[Official BAIR TFRecord reference](https://www.tensorflow.org/hub/tutorials/tweening_conv3d)
