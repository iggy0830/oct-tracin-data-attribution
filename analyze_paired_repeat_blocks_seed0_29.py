#!/usr/bin/env python3
"""Combine paired-repeat seed blocks 0..29 and run noise diagnostics.

Inputs are the three independent block directories:
- random32_fulltest_seed42_noise_analysis_paired_repeats
- random32_fulltest_seed42_noise_analysis_paired_repeats_seed10_19
- random32_fulltest_seed42_noise_analysis_paired_repeats_seed20_29

The global repeat key is the stored seed column, so baseline(seed=k) is paired
with LDS(subset, seed=k).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path("/projects/bgjy/zyu24/Resnet18")
EXP_DIR = ROOT / "results" / "trak_lds_1000_subset50"
SOURCE_DIR = EXP_DIR / "random32_fulltest_seed42"
BLOCK_DIRS = [
    EXP_DIR / "random32_fulltest_seed42_noise_analysis_paired_repeats",
    EXP_DIR / "random32_fulltest_seed42_noise_analysis_paired_repeats_seed10_19",
    EXP_DIR / "random32_fulltest_seed42_noise_analysis_paired_repeats_seed20_29",
]
OUT_DIR = EXP_DIR / "random32_fulltest_seed42_noise_analysis_paired_repeats_seed0_29"

TRAK_EFFECTS_PATH = SOURCE_DIR / "subset_targetwise_predictions_and_effects.csv"

METRICS = (
    "delta_ce_loss",
    "delta_negative_log_odds",
    "delta_negative_margin",
    "delta_probability_drop",
)
METRIC_LABELS = {
    "delta_ce_loss": "CE loss change",
    "delta_negative_log_odds": "Negative log-odds change",
    "delta_negative_margin": "Negative margin change",
    "delta_probability_drop": "Probability drop",
}


def spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    result = stats.spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def pearson(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    result = stats.pearsonr(x, y)
    return float(result.statistic), float(result.pvalue)


def read_block(block_dir: Path, block_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_path = block_dir / "baseline_repeated_losses.csv"
    lds_path = block_dir / "lds_repeated_losses.csv"
    missing = [str(path) for path in (baseline_path, lds_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Run per-block analyze first for {block_dir}. Missing:\n"
            + "\n".join(missing)
        )
    baseline = pd.read_csv(baseline_path)
    lds = pd.read_csv(lds_path)
    baseline.insert(0, "block", block_name)
    lds.insert(0, "block", block_name)
    return baseline, lds


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAK_EFFECTS_PATH.exists():
        raise FileNotFoundError(TRAK_EFFECTS_PATH)

    baseline_frames = []
    lds_frames = []
    for block_dir in BLOCK_DIRS:
        baseline, lds = read_block(block_dir, block_dir.name)
        baseline_frames.append(baseline)
        lds_frames.append(lds)
    baseline = pd.concat(baseline_frames, ignore_index=True)
    lds = pd.concat(lds_frames, ignore_index=True)
    baseline.to_csv(OUT_DIR / "baseline_repeated_losses.csv", index=False)
    lds.to_csv(OUT_DIR / "lds_repeated_losses.csv", index=False)

    baseline_seeds = sorted(baseline["seed"].astype(int).unique())
    lds_seeds = sorted(lds["seed"].astype(int).unique())
    if baseline_seeds != list(range(30)) or lds_seeds != list(range(30)):
        raise RuntimeError(
            f"Expected seeds 0..29. baseline={baseline_seeds}, lds={lds_seeds}"
        )
    subset_counts = lds.groupby("subset_id")["seed"].nunique()
    if int(subset_counts.min()) != 30 or int(subset_counts.max()) != 30:
        raise RuntimeError("Every subset must have exactly 30 LDS seeds")

    baseline_agg = (
        baseline.groupby("seed", as_index=False)
        .agg({
            "ce_loss": "mean",
            "negative_log_odds": "mean",
            "margin": "mean",
            "true_probability": "mean",
        })
        .rename(columns={
            "ce_loss": "baseline_ce_loss",
            "negative_log_odds": "baseline_negative_log_odds",
            "margin": "baseline_margin",
            "true_probability": "baseline_true_probability",
        })
    )
    lds_agg = (
        lds.groupby(["subset_id", "seed"], as_index=False)
        .agg({
            "ce_loss": "mean",
            "negative_log_odds": "mean",
            "margin": "mean",
            "true_probability": "mean",
        })
        .rename(columns={
            "ce_loss": "lds_ce_loss",
            "negative_log_odds": "lds_negative_log_odds",
            "margin": "lds_margin",
            "true_probability": "lds_true_probability",
        })
    )
    paired = lds_agg.merge(baseline_agg, on="seed", how="inner", validate="many_to_one")
    paired["delta_ce_loss"] = paired["lds_ce_loss"] - paired["baseline_ce_loss"]
    paired["delta_negative_log_odds"] = (
        paired["lds_negative_log_odds"] - paired["baseline_negative_log_odds"]
    )
    paired["delta_negative_margin"] = paired["baseline_margin"] - paired["lds_margin"]
    paired["delta_probability_drop"] = (
        paired["baseline_true_probability"] - paired["lds_true_probability"]
    )
    paired.to_csv(OUT_DIR / "paired_delta_by_subset_seed.csv", index=False)

    trak_effects = pd.read_csv(TRAK_EFFECTS_PATH)
    trak = (
        trak_effects.groupby("subset_id", as_index=False)
        .agg(trak_predicted_score=("targetwise_predicted_score", "mean"))
    )

    per_subset_frames = []
    summary_rows = []
    corr_rows = []
    for metric in METRICS:
        grouped = (
            paired.groupby("subset_id", as_index=False)
            .agg(
                mean_effect=(metric, "mean"),
                std_effect=(metric, "std"),
                sem_effect=(metric, "sem"),
                n_repeats=("seed", "nunique"),
            )
        )
        grouped["metric"] = metric
        grouped = grouped.merge(trak, on="subset_id", how="inner", validate="one_to_one")
        per_subset_frames.append(grouped)

        observed_std = float(grouped["mean_effect"].std(ddof=1))
        mean_sem = float(grouped["sem_effect"].mean())
        median_sem = float(grouped["sem_effect"].median())
        rms_sem = float(np.sqrt(np.mean(np.square(grouped["sem_effect"]))))
        corrected_var = max(observed_std ** 2 - rms_sem ** 2, 0.0)
        corrected_std = float(np.sqrt(corrected_var))
        reliability = corrected_var / observed_std ** 2 if observed_std > 0 else np.nan
        observed_snr = observed_std / rms_sem if rms_sem > 0 else np.nan
        corrected_snr = corrected_std / rms_sem if rms_sem > 0 else np.nan
        rho, rho_p = spearman(grouped["trak_predicted_score"], grouped["mean_effect"])
        r, r_p = pearson(grouped["trak_predicted_score"], grouped["mean_effect"])

        for score, sign in (("TRAK", 1.0), ("-TRAK", -1.0)):
            corr_rows.append({
                "metric": metric,
                "score": score,
                "spearman": sign * rho,
                "spearman_p_value": rho_p,
                "pearson": sign * r,
                "pearson_p_value": r_p,
                "source": "paired_delta_seed0_29_mean",
            })
        summary_rows.append({
            "metric": metric,
            "n_subsets": int(grouped["subset_id"].nunique()),
            "n_repeats": int(grouped["n_repeats"].max()),
            "observed_across_subset_std": observed_std,
            "mean_sem": mean_sem,
            "median_sem": median_sem,
            "rms_sem": rms_sem,
            "mean_sem_over_observed_std": mean_sem / observed_std if observed_std > 0 else np.nan,
            "rms_sem_over_observed_std": rms_sem / observed_std if observed_std > 0 else np.nan,
            "noise_corrected_signal_std": corrected_std,
            "observed_snr_over_rms_sem": observed_snr,
            "noise_corrected_snr_over_rms_sem": corrected_snr,
            "reliability_fraction": reliability,
            "spearman_trak": rho,
            "pearson_trak": r,
        })

    per_subset = pd.concat(per_subset_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    correlations = pd.DataFrame(corr_rows)
    per_subset.to_csv(OUT_DIR / "paired_delta_per_subset_standard_error.csv", index=False)
    summary.to_csv(OUT_DIR / "noise_corrected_snr_summary.csv", index=False)
    correlations.to_csv(OUT_DIR / "paired_delta_correlation_summary.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    for ax, metric in zip(axes.ravel(), METRICS):
        group = per_subset[per_subset["metric"] == metric]
        row = correlations[
            (correlations["metric"] == metric) & (correlations["score"] == "TRAK")
        ].iloc[0]
        ax.errorbar(
            group["trak_predicted_score"],
            group["mean_effect"],
            yerr=group["sem_effect"],
            fmt="o",
            markersize=4.5,
            elinewidth=0.8,
            capsize=2,
            alpha=0.78,
        )
        ax.set_title(
            f"{METRIC_LABELS[metric]}\n"
            f"rho={row['spearman']:.3f}; r={row['pearson']:.3f}"
        )
        ax.set_xlabel("Mean 32-target TRAK subset score")
        ax.set_ylabel("30-seed paired-delta mean +/- SE")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "paired_delta_seed0_29_scatter_with_standard_error.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, metric in zip(axes.ravel(), METRICS):
        group = per_subset[per_subset["metric"] == metric]
        ax.hist(group["sem_effect"], bins=18, color="#4C78A8", alpha=0.85)
        ax.axvline(group["sem_effect"].mean(), color="#E45756", linewidth=1.6, label="mean SE")
        ax.axvline(group["mean_effect"].std(ddof=1), color="#111111", linewidth=1.4, label="Y std")
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("Per-subset standard error")
        ax.set_ylabel("Subset count")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "paired_delta_seed0_29_standard_error_histograms.png", dpi=220)
    plt.close(fig)

    with open(OUT_DIR / "noise_diagnostics_summary.txt", "w", encoding="utf-8") as handle:
        handle.write("Paired-repeat block-combined diagnostics, seeds 0..29\n")
        handle.write("Delta is computed per seed as LDS(subset, seed) - baseline(seed).\n")
        handle.write(
            "Noise-corrected signal std = sqrt(max(observed_std^2 - rms_sem^2, 0)).\n\n"
        )
        handle.write("Noise-corrected SNR summary\n")
        handle.write(summary.to_string(index=False))
        handle.write("\n\nPaired-delta correlations\n")
        handle.write(correlations.to_string(index=False))
        handle.write("\n")

    print(f"saved: {OUT_DIR}")


if __name__ == "__main__":
    main()
