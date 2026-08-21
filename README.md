# Seed42 TRAK/LDS Experiment Files

This note explains the main files used in the seed42 random-32 TRAK/LDS noise experiment.

## `baseline_subset1000.py`

Trains the original baseline model once.

- Dataset: `OCT2017_subset1000/train`
- Model: ImageNet-pretrained ResNet18 with a 4-class final layer
- Optimizer: Adam
- Epochs: 10
- Seed: 0

This baseline is the reference model used by later TRAK/LDS scripts.

## `trak-lds-1000-sub50.py`

Uses the baseline from `baseline_subset1000.py` to run the original sub50 TRAK/LDS setup.

Modes:

- `RUN_MODE=prepare`: loads the baseline, prepares TRAK reference checkpoints, computes TRAK-related artifacts, and creates 100 LDS subsets.
- `RUN_MODE=lds`: trains one LDS model for each subset removal mask.
- `RUN_MODE=merge`: merges original LDS results and computes the original TRAK-vs-LDS summary.

This file creates the original LDS models and subset masks that later analyses reuse.

## `analyze_random32_fulltest_seed42_sub50.py`

Builds the seed42 random-32 target analysis.

It does not train new models. It:

- randomly selects 32 test examples from the full test set using seed 42
- re-evaluates the existing baseline and LDS models on those 32 targets
- computes target-wise TRAK scores for those 32 targets
- saves the original TRAK-vs-LDS correlation results


## `run_lds_noise_diagnostic_seed42.py`

Runs the repeated-training noise diagnostic for the fixed seed42 random-32 targets.

Modes:

- `RUN_MODE=baseline`: trains repeated no-removal baselines, default 10 repeats.
- `RUN_MODE=lds`: trains repeated LDS models, default 100 subsets x 10 repeats.
- `RUN_MODE=analyze`: merges repeated results and computes noise, SNR, and TRAK-vs-repeated-LDS correlations.


For every trained baseline or LDS model, it evaluates the 32 fixed targets and saves:

```text
ce_loss
negative_log_odds
margin
true_probability
prediction
correct
```

LDS effects are computed against the mean repeated baseline:

```text
delta_ce_loss = lds_ce_loss - baseline_ce_loss_mean
delta_negative_log_odds = lds_negative_log_odds - baseline_negative_log_odds_mean
delta_negative_margin = baseline_margin_mean - lds_margin
delta_probability_drop = baseline_true_probability_mean - lds_true_probability
```

SNR calculation:

```text
effect(subset, repeat) = mean delta over 32 targets
mean_effect(subset) = mean effect over LDS repeats

signal = std over subsets of mean_effect(subset)

lds_noise_single = mean over subsets of std over repeats of effect(subset, repeat)
baseline_noise_single = std over baseline repeats of mean target metric over 32 targets

averaged_lds_noise = lds_noise_single / sqrt(LDS_REPEATS)
averaged_baseline_noise = baseline_noise_single / sqrt(BASELINE_REPEATS)

combined_single_noise = sqrt(lds_noise_single^2 + baseline_noise_single^2)
combined_averaged_noise = sqrt(averaged_lds_noise^2 + averaged_baseline_noise^2)
```

The SNR from this script is direct signal-over-noise:

```text
signal = std over subsets of repeated-average LDS effect
noise = combined_averaged_noise

snr_signal_over_averaged_combined_noise =
    signal / combined_averaged_noise
```

This SNR uses the observed across-subset signal directly. It does not subtract noise from the signal.

## `analyze_paired_repeat_noise_diagnostics.py`

Post-processes paired repeated baseline/LDS results. It does not train models.


It pairs baseline and LDS by the same `repeat_id`:

```text
paired_delta(subset, repeat) = LDS(subset, repeat) - baseline(repeat)
```

For each subset and metric:

```text
mean_effect = mean over repeats of paired_delta
std_effect = std over repeats of paired_delta
sem_effect = std_effect / sqrt(n_repeats)
```

This script reports two paired-repeat SNRs: one using the observed signal and one using the noise-corrected signal.

Noise-corrected signal and SNR calculation:

```text
observed_signal = observed_across_subset_std
    = std over subsets of mean_effect

noise = rms_sem
    = sqrt(mean over subsets of sem_effect^2)

corrected_signal = noise_corrected_signal_std
    = sqrt(max(observed_signal^2 - noise^2, 0))

observed_snr_over_rms_sem = observed_signal / noise
noise_corrected_snr_over_rms_sem = corrected_signal / noise
reliability_fraction = corrected_signal^2 / observed_signal^2
```

It also computes Spearman and Pearson correlations between TRAK predicted score and paired mean effect.


## Order

Run them in this order:

```text
baseline_subset1000.py
trak-lds-1000-sub50.py
analyze_random32_fulltest_seed42_sub50.py
run_lds_noise_diagnostic_seed42.py
analyze_paired_repeat_noise_diagnostics.py  # optional post-processing
```

In short:

```text
train baseline
-> create original TRAK/LDS setup
-> analyze seed42 random-32 targets
-> repeat training to measure noise
-> optionally compute paired SE and noise-corrected signal
```
