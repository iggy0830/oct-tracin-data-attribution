#!/usr/bin/env python3
"""Randomly sample 32 targets from the complete test set with seed 42.

This follow-up reuses the existing sub50 baseline, LDS checkpoints, subsets,
and TRAK configuration. Target sampling is uniform without replacement over
all test examples; it is not class-balanced and applies no performance filter.
"""

import random
from pathlib import Path

import analyze_random32_targets_sub50 as experiment


ROOT = Path(__file__).resolve().parent
OUT_DIR = (
    ROOT / "results" / "trak_lds_1000_subset50"
    / "random32_fulltest_seed42"
)
TARGET_SEED = 42
NUM_TARGETS = 32


def select_fulltest_random32(module):
    rng = random.Random(TARGET_SEED)
    chosen = sorted(rng.sample(range(len(module.test_data)), NUM_TARGETS))
    targets = []
    for idx in chosen:
        path = module.test_data.img_paths[idx]
        class_name = Path(path).parent.name
        class_id = module.test_data.label_map[class_name]
        targets.append({
            "idx": int(idx),
            "path": path,
            "class": class_name,
            "y_true": int(class_id),
            "target_rank_source": "full_test_uniform_random_seed42",
            "is_original_target": False,
        })

    if len(targets) != NUM_TARGETS or len({t["idx"] for t in targets}) != NUM_TARGETS:
        raise RuntimeError("Full-test sampling did not produce 32 distinct targets")
    return targets


def main():
    experiment.OUT_DIR = OUT_DIR
    experiment.SELECTION_SEED = TARGET_SEED
    experiment.OLD_TARGETWISE_PATH = OUT_DIR / "no_prior_targetwise_scores.csv"
    experiment.ANALYSIS_TITLE = (
        "Uniform full-test random-32 target TRAK/LDS analysis (seed 42)"
    )
    experiment.SELECTION_DESCRIPTION = (
        "32 targets sampled uniformly without replacement from the complete "
        "test set with seed 42; no class balancing or performance filtering."
    )
    experiment.PRIMARY_METRIC_DESCRIPTION = (
        "Observed metrics: negative log-odds change, negative margin change, "
        "true-class probability drop, and cross-entropy loss change. "
        "Both Spearman and Pearson correlations are reported with p-values."
    )
    experiment.TARGET_AXIS_DESCRIPTION = "Full-test random target position"
    experiment.select_nested_random32 = select_fulltest_random32
    experiment.main()


if __name__ == "__main__":
    main()
