#!/usr/bin/env python3
"""Controlled paired-seed LDS retraining-noise diagnostic.

This variant is intended to isolate the effect of repeated retraining from the
subset-dependent seed policy used by run_lds_noise_diagnostic_seed42.py.

Differences from run_lds_noise_diagnostic_seed42.py:
- Outputs go to random32_fulltest_seed42_noise_analysis_paired_repeats.
- Baseline seeds default to 0..9 instead of 1000..1009.
- LDS seed depends only on repeat_id, not subset_id:
      seed = LDS_SEED_BASE + repeat_id
  Therefore repeat_id=0 uses the same seed for every subset, matching the
  original sub50 protocol more closely than subset-dependent seeds.
- Train loaders intentionally rely on the global RNG after set_all_seeds(),
  matching trak-lds-1000-sub50.py more closely than the original noise script's
  explicit per-loader generator.
"""

import json
import os

import pandas as pd

import run_lds_noise_diagnostic_seed42 as base


OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "paired_repeats")
base.OUT_DIR = base.SOURCE_EXP_DIR / f"random32_fulltest_seed42_noise_analysis_{OUT_SUFFIX}"
base.BASELINE_REPEAT_DIR = base.OUT_DIR / "baseline_repeats"
base.LDS_REPEAT_DIR = base.OUT_DIR / "lds_repeats"

base.BASELINE_SEED_BASE = int(os.environ.get("BASELINE_SEED_BASE", 0))
base.LDS_SEED_BASE = int(os.environ.get("LDS_SEED_BASE", 0))


def make_original_style_loader(dataset, batch_size: int, shuffle: bool):
    return base.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=base.NUM_WORKERS,
        pin_memory=base.PIN_MEMORY,
    )


def write_config() -> None:
    base.OUT_DIR.mkdir(parents=True, exist_ok=True)
    config_path = base.OUT_DIR / "config.json"
    config = {
        "source_random32_dir": str(base.SOURCE_RANDOM32_DIR),
        "output_dir": str(base.OUT_DIR),
        "train_dataset": str(base.TRAIN_PATH),
        "target_info_path": str(base.TARGET_INFO_PATH),
        "targetwise_trak_path": str(base.TARGETWISE_TRAK_PATH),
        "subsets_path": str(base.SUBSETS_PATH),
        "selected_subsets": base.SELECTED_SUBSETS,
        "subset_size": 50,
        "baseline_repeats": base.BASELINE_REPEATS,
        "lds_repeats": base.LDS_REPEATS,
        "baseline_seed_base": base.BASELINE_SEED_BASE,
        "lds_seed_base": base.LDS_SEED_BASE,
        "baseline_epochs": base.BASELINE_EPOCHS,
        "lds_epochs": base.LDS_EPOCHS,
        "batch_size": base.BATCH_SIZE,
        "test_batch_size": base.TEST_BATCH_SIZE,
        "lr": base.LR,
        "device": str(base.DEVICE),
        "note": "TRAK scores and target selection are reused; only LDS/baseline retraining repeats are new.",
        "experiment_variant": "paired_repeat_seed_control",
        "out_suffix": OUT_SUFFIX,
        "seed_policy": (
            "baseline seed = BASELINE_SEED_BASE + repeat_id; "
            "LDS seed = LDS_SEED_BASE + repeat_id for every subset"
        ),
        "loader_policy": (
            "DataLoader uses the global RNG after set_all_seeds, matching "
            "trak-lds-1000-sub50.py more closely."
        ),
    }
    temporary = config_path.with_suffix(config_path.suffix + f".{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    os.replace(temporary, config_path)


def train_one_baseline(repeat_id: int) -> None:
    targets = base.load_targets()
    seed = base.BASELINE_SEED_BASE + int(repeat_id)
    output_path = base.BASELINE_REPEAT_DIR / f"baseline_repeat_{repeat_id:02d}_targets.csv"
    history_path = base.BASELINE_REPEAT_DIR / f"baseline_repeat_{repeat_id:02d}_history.csv"
    if output_path.exists():
        print(f"reuse existing baseline repeat: {output_path}", flush=True)
        return
    print(f"baseline repeat={repeat_id} seed={seed}", flush=True)
    base.set_all_seeds(seed)
    model = base.make_fresh_model()
    train_loader = make_original_style_loader(
        base.train_data,
        base.BATCH_SIZE,
        shuffle=True,
    )
    history = base.train_model(model, train_loader, base.BASELINE_EPOCHS, base.LR)
    base.save_csv_atomic(pd.DataFrame(history), history_path)
    target_df = base.evaluate_targets(model, targets)
    target_df.insert(0, "seed", seed)
    target_df.insert(0, "repeat_id", int(repeat_id))
    base.save_csv_atomic(target_df, output_path)


def train_one_lds(subset_id: int, repeat_id: int) -> None:
    targets = base.load_targets()
    subsets = base.load_subsets()
    removed_indices = subsets[int(subset_id)]
    seed = base.LDS_SEED_BASE + int(repeat_id)
    output_path = (
        base.LDS_REPEAT_DIR
        / f"subset_{subset_id:03d}_repeat_{repeat_id:02d}_targets.csv"
    )
    history_path = (
        base.LDS_REPEAT_DIR
        / f"subset_{subset_id:03d}_repeat_{repeat_id:02d}_history.csv"
    )
    if output_path.exists():
        print(f"reuse existing LDS repeat: {output_path}", flush=True)
        return
    print(
        f"lds subset={subset_id} repeat={repeat_id} seed={seed} "
        f"removed={len(removed_indices)}",
        flush=True,
    )
    base.set_all_seeds(seed)
    model = base.make_fresh_model()
    subset_dataset = base.LeaveSubsetOutDataset(base.train_data, removed_indices)
    train_loader = make_original_style_loader(
        subset_dataset,
        base.BATCH_SIZE,
        shuffle=True,
    )
    history = base.train_model(model, train_loader, base.LDS_EPOCHS, base.LR)
    base.save_csv_atomic(pd.DataFrame(history), history_path)
    target_df = base.evaluate_targets(model, targets)
    target_df.insert(0, "removed_train_indices", ";".join(str(i) for i in removed_indices))
    target_df.insert(0, "seed", seed)
    target_df.insert(0, "repeat_id", int(repeat_id))
    target_df.insert(0, "subset_id", int(subset_id))
    base.save_csv_atomic(target_df, output_path)


base.write_config = write_config
base.train_one_baseline = train_one_baseline
base.train_one_lds = train_one_lds


if __name__ == "__main__":
    base.main()
