#!/usr/bin/env python3
"""LDS retraining-noise diagnostic for random32_fulltest_seed42.

This script does not recompute TRAK scores and does not change target
selection. It reuses:
- results/trak_lds_1000_subset50/random32_fulltest_seed42/target_info.json
- results/trak_lds_1000_subset50/random32_fulltest_seed42/targetwise_trak_scores.csv
- results/trak_lds_1000_subset50/subsets/lds_subsets.json

Modes:
  RUN_MODE=baseline  Train repeated no-removal baselines.
  RUN_MODE=lds       Train repeated fixed-mask LDS models.
  RUN_MODE=analyze   Merge repeated losses and compute SNR/correlation.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from scipy import stats
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.io import read_image


ROOT = Path("/projects/bgjy/zyu24/Resnet18")
SOURCE_EXP_DIR = ROOT / "results" / "trak_lds_1000_subset50"
SOURCE_RANDOM32_DIR = SOURCE_EXP_DIR / "random32_fulltest_seed42"
OUT_DIR = SOURCE_EXP_DIR / "random32_fulltest_seed42_noise_analysis_100subsets"

TRAIN_PATH = ROOT / "OCT2017_subset1000" / "train"
VAL_PATH = ROOT / "OCT2017" / "val"
TEST_PATH = ROOT / "OCT2017" / "test"

TARGET_INFO_PATH = SOURCE_RANDOM32_DIR / "target_info.json"
TARGETWISE_TRAK_PATH = SOURCE_RANDOM32_DIR / "targetwise_trak_scores.csv"
SUBSETS_PATH = SOURCE_EXP_DIR / "subsets" / "lds_subsets.json"
ORIGINAL_EFFECTS_PATH = SOURCE_RANDOM32_DIR / "subset_targetwise_predictions_and_effects.csv"

BASELINE_REPEAT_DIR = OUT_DIR / "baseline_repeats"
LDS_REPEAT_DIR = OUT_DIR / "lds_repeats"

RUN_MODE = os.environ.get("RUN_MODE", "analyze").lower()
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
TEST_BATCH_SIZE = int(os.environ.get("TEST_BATCH_SIZE", 64))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 2))
LR = float(os.environ.get("LR", 0.001))
BASELINE_EPOCHS = int(os.environ.get("BASELINE_EPOCHS", 10))
LDS_EPOCHS = int(os.environ.get("LDS_EPOCHS", 10))
BASELINE_REPEATS = int(os.environ.get("BASELINE_REPEATS", 10))
LDS_REPEATS = int(os.environ.get("LDS_REPEATS", 10))
BASELINE_SEED_BASE = int(os.environ.get("BASELINE_SEED_BASE", 1000))
LDS_SEED_BASE = int(os.environ.get("LDS_SEED_BASE", 2000))

SELECTED_SUBSETS_ENV = os.environ.get("SELECTED_SUBSETS")
if SELECTED_SUBSETS_ENV:
    SELECTED_SUBSETS = [
        int(piece.strip())
        for piece in SELECTED_SUBSETS_ENV.split(",")
        if piece.strip()
    ]
else:
    SELECTED_SUBSETS = list(range(100))

BASELINE_REPEAT_ID_ENV = os.environ.get("BASELINE_REPEAT_ID")
SUBSET_ID_ENV = os.environ.get("SUBSET_ID")
LDS_REPEAT_ID_ENV = os.environ.get("LDS_REPEAT_ID")
TASK_ID_ENV = os.environ.get("TASK_ID", os.environ.get("SLURM_ARRAY_TASK_ID"))

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = torch.cuda.is_available()
NUM_CLASSES = 4
METRICS = (
    "delta_ce_loss",
    "delta_negative_log_odds",
    "delta_negative_margin",
    "delta_probability_drop",
)
SCORE_VARIANTS = (
    ("TRAK", 1.0),
    ("-TRAK", -1.0),
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CustomImageDataset(Dataset):
    def __init__(self, ds_path: Path):
        self.ds_path = Path(ds_path)
        self.label_map = {
            "CNV": 0,
            "DME": 1,
            "DRUSEN": 2,
            "NORMAL": 3,
        }
        self.img_paths: List[str] = []
        if not self.ds_path.is_dir():
            raise FileNotFoundError(f"Dataset directory missing: {self.ds_path}")
        for label_name in sorted(os.listdir(self.ds_path)):
            cls_dir = self.ds_path / label_name
            if not cls_dir.is_dir() or label_name not in self.label_map:
                continue
            for filename in sorted(os.listdir(cls_dir)):
                if filename.lower().endswith((".jpeg", ".jpg", ".png")):
                    self.img_paths.append(str(cls_dir / filename))

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        image = read_image(img_path)
        label_name = Path(img_path).parent.name
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        elif image.shape[0] > 3:
            image = image[:3]
        image = image.float() / 255.0
        image = T.Resize((224, 224))(image)
        return image, self.label_map[label_name]


class LeaveSubsetOutDataset(Dataset):
    def __init__(self, base_dataset: CustomImageDataset, exclude_indices: Sequence[int]):
        self.base = base_dataset
        exclude = {int(index) for index in exclude_indices}
        invalid = [index for index in exclude if index < 0 or index >= len(base_dataset)]
        if invalid:
            raise IndexError(f"Invalid excluded training indices: {invalid[:10]}")
        self.indices = [index for index in range(len(base_dataset)) if index not in exclude]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base[self.indices[idx]]


train_data = CustomImageDataset(TRAIN_PATH)
val_data = CustomImageDataset(VAL_PATH)
test_data = CustomImageDataset(TEST_PATH)
criterion = nn.CrossEntropyLoss()


def make_fresh_model():
    try:
        model = models.resnet18(weights="DEFAULT")
    except Exception:
        model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )


def evaluate_set_loss_acc(model, loader: DataLoader, total_len: int):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
    denom = max(total_len, 1)
    return total_loss / denom, total_correct / denom


def train_model(model, train_loader: DataLoader, epochs: int, lr: float):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    val_loader = make_loader(val_data, BATCH_SIZE, shuffle=False, seed=0)
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * images.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(images.size(0))
        val_loss, val_acc = evaluate_set_loss_acc(model, val_loader, len(val_data))
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total, 1),
            "train_acc": total_correct / max(total, 1),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.6f} "
            f"train_acc={row['train_acc']:.6f} val_loss={val_loss:.6f} "
            f"val_acc={val_acc:.6f}",
            flush=True,
        )
    print(f"training_minutes={(time.time() - started) / 60.0:.3f}", flush=True)
    return history


@torch.inference_mode()
def evaluate_targets(model, targets: Sequence[Dict]) -> pd.DataFrame:
    model.eval()
    examples = [test_data[int(target["idx"])] for target in targets]
    images = torch.stack([image for image, _label in examples]).to(DEVICE)
    labels = torch.tensor([int(label) for _image, label in examples], device=DEVICE)
    logits = model(images)
    row = torch.arange(labels.numel(), device=DEVICE)
    true_logits = logits[row, labels]
    masked = logits.clone()
    masked[row, labels] = -torch.inf
    best_other = masked.max(dim=1).values
    negative_log_odds = torch.logsumexp(masked, dim=1) - true_logits
    margin = true_logits - best_other
    probability = torch.softmax(logits, dim=1)[row, labels]
    ce_loss = -torch.log_softmax(logits, dim=1)[row, labels]
    predictions = logits.argmax(dim=1)

    rows = []
    for position, target in enumerate(targets, start=1):
        index = position - 1
        rows.append({
            "target_position": position,
            "test_idx": int(target["idx"]),
            "class": target["class"],
            "y_true": int(target["y_true"]),
            "prediction": int(predictions[index].detach().cpu().item()),
            "correct": bool(predictions[index].detach().cpu().item() == int(target["y_true"])),
            "ce_loss": float(ce_loss[index].detach().cpu().item()),
            "negative_log_odds": float(negative_log_odds[index].detach().cpu().item()),
            "margin": float(margin[index].detach().cpu().item()),
            "true_probability": float(probability[index].detach().cpu().item()),
        })
    return pd.DataFrame(rows)


def load_targets() -> List[Dict]:
    with open(TARGET_INFO_PATH, "r", encoding="utf-8") as handle:
        targets = json.load(handle)
    if len(targets) != 32:
        raise ValueError(f"Expected 32 targets, found {len(targets)}")
    return targets


def load_subsets() -> Dict[int, List[int]]:
    with open(SUBSETS_PATH, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    subsets = {int(record["subset_id"]): [int(i) for i in record["indices"]] for record in records}
    missing = [subset_id for subset_id in SELECTED_SUBSETS if subset_id not in subsets]
    if missing:
        raise KeyError(f"Selected subset ids not found: {missing}")
    return subsets


def write_config() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "source_random32_dir": str(SOURCE_RANDOM32_DIR),
        "output_dir": str(OUT_DIR),
        "train_dataset": str(TRAIN_PATH),
        "target_info_path": str(TARGET_INFO_PATH),
        "targetwise_trak_path": str(TARGETWISE_TRAK_PATH),
        "subsets_path": str(SUBSETS_PATH),
        "selected_subsets": SELECTED_SUBSETS,
        "subset_size": 50,
        "baseline_repeats": BASELINE_REPEATS,
        "lds_repeats": LDS_REPEATS,
        "baseline_seed_base": BASELINE_SEED_BASE,
        "lds_seed_base": LDS_SEED_BASE,
        "baseline_epochs": BASELINE_EPOCHS,
        "lds_epochs": LDS_EPOCHS,
        "batch_size": BATCH_SIZE,
        "test_batch_size": TEST_BATCH_SIZE,
        "lr": LR,
        "device": str(DEVICE),
        "note": "TRAK scores and target selection are reused; only LDS/baseline retraining repeats are new.",
    }
    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def save_csv_atomic(dataframe: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    dataframe.to_csv(temporary, index=False)
    os.replace(temporary, path)
    print(f"saved: {path}", flush=True)


def train_one_baseline(repeat_id: int) -> None:
    targets = load_targets()
    seed = BASELINE_SEED_BASE + repeat_id
    output_path = BASELINE_REPEAT_DIR / f"baseline_repeat_{repeat_id:02d}_targets.csv"
    history_path = BASELINE_REPEAT_DIR / f"baseline_repeat_{repeat_id:02d}_history.csv"
    if output_path.exists():
        print(f"reuse existing baseline repeat: {output_path}", flush=True)
        return
    print(f"baseline repeat={repeat_id} seed={seed}", flush=True)
    set_all_seeds(seed)
    model = make_fresh_model()
    train_loader = make_loader(train_data, BATCH_SIZE, shuffle=True, seed=seed)
    history = train_model(model, train_loader, BASELINE_EPOCHS, LR)
    save_csv_atomic(pd.DataFrame(history), history_path)
    target_df = evaluate_targets(model, targets)
    target_df.insert(0, "seed", seed)
    target_df.insert(0, "repeat_id", repeat_id)
    save_csv_atomic(target_df, output_path)


def train_one_lds(subset_id: int, repeat_id: int) -> None:
    targets = load_targets()
    subsets = load_subsets()
    removed_indices = subsets[int(subset_id)]
    seed = LDS_SEED_BASE + int(subset_id) * 100 + int(repeat_id)
    output_path = LDS_REPEAT_DIR / f"subset_{subset_id:03d}_repeat_{repeat_id:02d}_targets.csv"
    history_path = LDS_REPEAT_DIR / f"subset_{subset_id:03d}_repeat_{repeat_id:02d}_history.csv"
    if output_path.exists():
        print(f"reuse existing LDS repeat: {output_path}", flush=True)
        return
    print(
        f"lds subset={subset_id} repeat={repeat_id} seed={seed} "
        f"removed={len(removed_indices)}",
        flush=True,
    )
    set_all_seeds(seed)
    model = make_fresh_model()
    subset_dataset = LeaveSubsetOutDataset(train_data, removed_indices)
    train_loader = make_loader(subset_dataset, BATCH_SIZE, shuffle=True, seed=seed)
    history = train_model(model, train_loader, LDS_EPOCHS, LR)
    save_csv_atomic(pd.DataFrame(history), history_path)
    target_df = evaluate_targets(model, targets)
    target_df.insert(0, "removed_train_indices", ";".join(str(i) for i in removed_indices))
    target_df.insert(0, "seed", seed)
    target_df.insert(0, "repeat_id", int(repeat_id))
    target_df.insert(0, "subset_id", int(subset_id))
    save_csv_atomic(target_df, output_path)


def concat_existing(paths: Sequence[Path], label: str) -> pd.DataFrame:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {label} outputs. First missing files:\n" + "\n".join(missing[:20])
        )
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def compute_baseline_noise(baseline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_columns = ("ce_loss", "negative_log_odds", "margin", "true_probability")
    for metric in metric_columns:
        for (position, test_idx, class_name), group in baseline.groupby(
            ["target_position", "test_idx", "class"], sort=True
        ):
            rows.append({
                "scope": "per_target",
                "metric": metric,
                "target_position": int(position),
                "test_idx": int(test_idx),
                "class": class_name,
                "n_repeats": int(group["repeat_id"].nunique()),
                "mean": float(group[metric].mean()),
                "std": float(group[metric].std(ddof=1)),
            })
        aggregate = (
            baseline.groupby("repeat_id", as_index=False)[metric]
            .mean()
            .rename(columns={metric: "aggregate_mean"})
        )
        rows.append({
            "scope": "aggregate_32_targets",
            "metric": metric,
            "target_position": "all",
            "test_idx": "all",
            "class": "all",
            "n_repeats": int(aggregate["repeat_id"].nunique()),
            "mean": float(aggregate["aggregate_mean"].mean()),
            "std": float(aggregate["aggregate_mean"].std(ddof=1)),
        })
    return pd.DataFrame(rows)


def add_effect_columns(lds: pd.DataFrame, baseline_means: pd.DataFrame) -> pd.DataFrame:
    merged = lds.merge(
        baseline_means,
        on=["target_position", "test_idx", "class"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_baseline_mean"),
    )
    required = [
        "ce_loss_baseline_mean",
        "negative_log_odds_baseline_mean",
        "margin_baseline_mean",
        "true_probability_baseline_mean",
    ]
    if merged[required].isna().any().any():
        raise RuntimeError("Missing baseline means for at least one LDS target row")
    merged["delta_ce_loss"] = merged["ce_loss"] - merged["ce_loss_baseline_mean"]
    merged["delta_negative_log_odds"] = (
        merged["negative_log_odds"] - merged["negative_log_odds_baseline_mean"]
    )
    merged["delta_negative_margin"] = merged["margin_baseline_mean"] - merged["margin"]
    merged["delta_probability_drop"] = (
        merged["true_probability_baseline_mean"] - merged["true_probability"]
    )
    return merged


def load_trak_subset_predictions(selected_subset_ids: Sequence[int]) -> pd.DataFrame:
    scores = pd.read_csv(TARGETWISE_TRAK_PATH).sort_values("train_idx")
    with open(SUBSETS_PATH, "r", encoding="utf-8") as handle:
        subsets = {int(record["subset_id"]): record["indices"] for record in json.load(handle)}
    target_score_columns = [f"target_{position}_score" for position in range(1, 33)]
    missing_columns = [column for column in target_score_columns if column not in scores.columns]
    if missing_columns:
        raise KeyError(f"Missing TRAK score columns: {missing_columns[:5]}")
    rows = []
    score_matrix = scores[target_score_columns].to_numpy()
    for subset_id in selected_subset_ids:
        removed = np.asarray(subsets[int(subset_id)], dtype=int)
        summed = score_matrix[removed].sum(axis=0)
        rows.append({
            "subset_id": int(subset_id),
            "trak_predicted_score": float(np.mean(summed)),
        })
    return pd.DataFrame(rows)


def correlation_row(metric: str, observed: pd.DataFrame, score_name: str, score_sign: float) -> Dict:
    if len(observed) < 3:
        return {
            "score": score_name,
            "metric": metric,
            "n_subsets": len(observed),
            "spearman": np.nan,
            "spearman_p_value": np.nan,
            "pearson": np.nan,
            "pearson_p_value": np.nan,
        }
    predicted = score_sign * observed["trak_predicted_score"]
    spearman = stats.spearmanr(predicted, observed[metric])
    pearson = stats.pearsonr(predicted, observed[metric])
    return {
        "score": score_name,
        "metric": metric,
        "n_subsets": int(len(observed)),
        "spearman": float(spearman.statistic),
        "spearman_p_value": float(spearman.pvalue),
        "pearson": float(pearson.statistic),
        "pearson_p_value": float(pearson.pvalue),
    }


def analyze() -> None:
    write_config()
    baseline_paths = [
        BASELINE_REPEAT_DIR / f"baseline_repeat_{repeat_id:02d}_targets.csv"
        for repeat_id in range(BASELINE_REPEATS)
    ]
    lds_paths = [
        LDS_REPEAT_DIR / f"subset_{subset_id:03d}_repeat_{repeat_id:02d}_targets.csv"
        for subset_id in SELECTED_SUBSETS
        for repeat_id in range(LDS_REPEATS)
    ]
    baseline = concat_existing(baseline_paths, "baseline repeat")
    lds = concat_existing(lds_paths, "LDS repeat")
    baseline_all_path = OUT_DIR / "baseline_repeated_losses.csv"
    lds_all_path = OUT_DIR / "lds_repeated_losses.csv"
    save_csv_atomic(baseline, baseline_all_path)
    save_csv_atomic(lds, lds_all_path)

    baseline_noise = compute_baseline_noise(baseline)
    save_csv_atomic(baseline_noise, OUT_DIR / "baseline_noise.csv")

    baseline_means = (
        baseline
        .groupby(["target_position", "test_idx", "class"], as_index=False)
        .agg({
            "ce_loss": "mean",
            "negative_log_odds": "mean",
            "margin": "mean",
            "true_probability": "mean",
        })
        .rename(columns={
            "ce_loss": "ce_loss_baseline_mean",
            "negative_log_odds": "negative_log_odds_baseline_mean",
            "margin": "margin_baseline_mean",
            "true_probability": "true_probability_baseline_mean",
        })
    )
    effects = add_effect_columns(lds, baseline_means)
    save_csv_atomic(effects, OUT_DIR / "lds_repeated_effects.csv")

    aggregate_repeats = (
        effects
        .groupby(["subset_id", "repeat_id"], as_index=False)
        .agg({
            "delta_ce_loss": "mean",
            "delta_negative_log_odds": "mean",
            "delta_negative_margin": "mean",
            "delta_probability_drop": "mean",
            "ce_loss": "mean",
            "negative_log_odds": "mean",
            "margin": "mean",
            "true_probability": "mean",
        })
    )
    aggregate_means = (
        aggregate_repeats
        .groupby("subset_id", as_index=False)
        .agg({
            "delta_ce_loss": "mean",
            "delta_negative_log_odds": "mean",
            "delta_negative_margin": "mean",
            "delta_probability_drop": "mean",
        })
    )
    trak_predictions = load_trak_subset_predictions(SELECTED_SUBSETS)
    averaged = aggregate_means.merge(
        trak_predictions,
        on="subset_id",
        how="inner",
        validate="one_to_one",
    )
    if len(averaged) != len(SELECTED_SUBSETS):
        raise RuntimeError("Averaged LDS effects do not match selected subsets")

    correlation_rows = []
    for metric in METRICS:
        for score_name, score_sign in SCORE_VARIANTS:
            correlation_rows.append(correlation_row(metric, averaged, score_name, score_sign))

    if ORIGINAL_EFFECTS_PATH.exists():
        original = pd.read_csv(ORIGINAL_EFFECTS_PATH)
        original_aggregate = (
            original[original["subset_id"].isin(SELECTED_SUBSETS)]
            .groupby("subset_id", as_index=False)
            .agg({
                "targetwise_predicted_score": "mean",
                "delta_ce_loss": "mean",
                "delta_negative_log_odds": "mean",
                "delta_negative_margin": "mean",
                "delta_probability_drop": "mean",
            })
            .rename(columns={"targetwise_predicted_score": "trak_predicted_score"})
        )
        for metric in METRICS:
            for score_name, score_sign in SCORE_VARIANTS:
                row = correlation_row(metric, original_aggregate, score_name, score_sign)
                row["source"] = "original_single_training_same_selected_subsets"
                correlation_rows.append(row)
    for row in correlation_rows:
        row.setdefault("source", "repeated_training_average")
    correlation_df = pd.DataFrame(correlation_rows)
    save_csv_atomic(correlation_df, OUT_DIR / "correlation_after_averaging.csv")

    snr_rows = []
    baseline_aggregate_noise = baseline_noise[
        baseline_noise["scope"] == "aggregate_32_targets"
    ].set_index("metric")
    metric_to_loss = {
        "delta_ce_loss": "ce_loss",
        "delta_negative_log_odds": "negative_log_odds",
        "delta_negative_margin": "margin",
        "delta_probability_drop": "true_probability",
    }
    for metric in METRICS:
        per_subset_std = aggregate_repeats.groupby("subset_id")[metric].std(ddof=1)
        lds_noise = float(per_subset_std.mean())
        signal = float(aggregate_means[metric].std(ddof=1))
        baseline_metric = metric_to_loss[metric]
        baseline_noise_std = float(baseline_aggregate_noise.loc[baseline_metric, "std"])
        averaged_lds_noise = float(lds_noise / np.sqrt(LDS_REPEATS))
        averaged_baseline_noise = float(baseline_noise_std / np.sqrt(BASELINE_REPEATS))
        combined_single_noise = float(np.sqrt(lds_noise ** 2 + baseline_noise_std ** 2))
        combined_averaged_noise = float(
            np.sqrt(averaged_lds_noise ** 2 + averaged_baseline_noise ** 2)
        )
        snr_rows.append({
            "metric": metric,
            "n_subsets": len(SELECTED_SUBSETS),
            "baseline_repeats": BASELINE_REPEATS,
            "lds_repeats": LDS_REPEATS,
            "signal_std_across_subset_expected_effects": signal,
            "baseline_noise_std_single_aggregate_32": baseline_noise_std,
            "lds_within_mask_noise_std_single_mean": lds_noise,
            "combined_single_effect_noise_std": combined_single_noise,
            "averaged_baseline_noise_std_aggregate_32": averaged_baseline_noise,
            "averaged_lds_within_mask_noise_std_mean": averaged_lds_noise,
            "combined_averaged_effect_noise_std": combined_averaged_noise,
            "snr_signal_over_single_lds_noise": signal / lds_noise if lds_noise > 0 else np.nan,
            "snr_signal_over_single_combined_noise": (
                signal / combined_single_noise if combined_single_noise > 0 else np.nan
            ),
            "snr_signal_over_averaged_lds_noise": (
                signal / averaged_lds_noise if averaged_lds_noise > 0 else np.nan
            ),
            "snr_signal_over_averaged_combined_noise": (
                signal / combined_averaged_noise if combined_averaged_noise > 0 else np.nan
            ),
        })
    snr_df = pd.DataFrame(snr_rows)
    save_csv_atomic(snr_df, OUT_DIR / "snr_summary.csv")

    with open(OUT_DIR / "snr_summary.txt", "w", encoding="utf-8") as handle:
        handle.write("100-subset LDS noise diagnostic for random32_fulltest_seed42\n")
        handle.write("No TRAK recomputation; target selection and original results unchanged.\n\n")
        handle.write(f"selected_subsets: {','.join(str(i) for i in SELECTED_SUBSETS)}\n")
        handle.write(f"baseline_repeats: {BASELINE_REPEATS}\n")
        handle.write(f"lds_repeats_per_subset: {LDS_REPEATS}\n\n")
        handle.write("Score sign policy: report both raw TRAK and -TRAK explicitly; no hidden sign flip.\n\n")
        handle.write("SNR definitions\n")
        handle.write("signal = sample std across selected subset expected effects\n")
        handle.write("single LDS noise = mean within-mask sample std across repeated LDS trainings\n")
        handle.write("averaged LDS noise = single LDS noise / sqrt(lds_repeats)\n")
        handle.write("averaged baseline noise = baseline aggregate noise / sqrt(baseline_repeats)\n")
        handle.write("combined averaged noise = sqrt(averaged_lds_noise^2 + averaged_baseline_noise^2)\n")
        handle.write("Averaged-noise SNR matches repeated_training_average correlation.\n\n")
        handle.write("SNR summary\n")
        handle.write(snr_df.to_string(index=False))
        handle.write("\n\nCorrelation after averaging repeated LDS effects\n")
        handle.write(correlation_df.to_string(index=False))
        handle.write("\n")
    print(f"saved: {OUT_DIR / 'snr_summary.txt'}", flush=True)


def run_baseline_mode() -> None:
    write_config()
    BASELINE_REPEAT_DIR.mkdir(parents=True, exist_ok=True)
    if BASELINE_REPEAT_ID_ENV is not None:
        repeat_ids = [int(BASELINE_REPEAT_ID_ENV)]
    elif TASK_ID_ENV is not None:
        repeat_ids = [int(TASK_ID_ENV)]
    else:
        repeat_ids = list(range(BASELINE_REPEATS))
    for repeat_id in repeat_ids:
        if repeat_id < 0 or repeat_id >= BASELINE_REPEATS:
            raise ValueError(f"Baseline repeat id out of range: {repeat_id}")
        train_one_baseline(repeat_id)


def run_lds_mode() -> None:
    write_config()
    LDS_REPEAT_DIR.mkdir(parents=True, exist_ok=True)
    if SUBSET_ID_ENV is not None and LDS_REPEAT_ID_ENV is not None:
        tasks = [(int(SUBSET_ID_ENV), int(LDS_REPEAT_ID_ENV))]
    elif TASK_ID_ENV is not None:
        task_id = int(TASK_ID_ENV)
        subset_position = task_id // LDS_REPEATS
        repeat_id = task_id % LDS_REPEATS
        if subset_position >= len(SELECTED_SUBSETS):
            raise ValueError(f"LDS task id out of range: {task_id}")
        tasks = [(int(SELECTED_SUBSETS[subset_position]), int(repeat_id))]
    else:
        tasks = [
            (int(subset_id), int(repeat_id))
            for subset_id in SELECTED_SUBSETS
            for repeat_id in range(LDS_REPEATS)
        ]
    for subset_id, repeat_id in tasks:
        if repeat_id < 0 or repeat_id >= LDS_REPEATS:
            raise ValueError(f"LDS repeat id out of range: {repeat_id}")
        train_one_lds(subset_id, repeat_id)


def main() -> None:
    print(f"RUN_MODE={RUN_MODE}", flush=True)
    print(f"DEVICE={DEVICE}", flush=True)
    print(f"OUT_DIR={OUT_DIR}", flush=True)
    print(f"train/val/test sizes: {len(train_data)}/{len(val_data)}/{len(test_data)}", flush=True)
    if RUN_MODE == "baseline":
        run_baseline_mode()
    elif RUN_MODE == "lds":
        run_lds_mode()
    elif RUN_MODE == "analyze":
        analyze()
    elif RUN_MODE == "all":
        run_baseline_mode()
        run_lds_mode()
        analyze()
    else:
        raise ValueError(f"Unknown RUN_MODE={RUN_MODE}")


if __name__ == "__main__":
    main()
