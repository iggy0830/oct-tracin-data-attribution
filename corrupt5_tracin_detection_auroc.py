# -*- coding: utf-8 -*-
"""
corrupt5_tracin_detection.py

5% label corruption detection experiment.

Setup:
- Use clean OCT2017 train/val/test folders.
- Artificially corrupt 5% of TRAIN labels only.
- Keep validation and test labels clean.
- Train ResNet18 on the corrupted training set.
- Select multiple clean test targets, ideally one high-loss / misclassified target per class.
- Compute TracIn scores for sampled training samples.
- Check whether low-TracIn / high-TracIn ranked samples contain artificially corrupted labels.

Outputs:
    /u/zyu24/Resnet18/results/exp-corrupt5-tracin-auroc
"""

import os
import json
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torchvision import models
from torchvision.io import read_image
from torch.utils.data import Dataset, DataLoader


# =========================================================
# Config
# =========================================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("device:", device)
print("cwd:", os.getcwd())

NUM_CLASSES = 4

EPOCHS = 10
BATCH_SIZE = 64
LR = 0.001

CORRUPT_FRAC = 0.05
NUM_REPEAT_RUNS = 5

SAVE_CKPT_EVERY = 2
TRACIN_LAST_N = 5

# For speed, start with a sampled subset.
# If you want full train set scoring, set TRACIN_K = None.
TRACIN_K = 5000
TRACIN_SEED = 0

# Use per-run TracIn sampled subsets so stale/corrupted old index files do not bias a run.
# For a 5% corruption setup, the corrupted rate inside the scored subset should be close to 5%.
USE_PER_RUN_TRACIN_INDICES = True
EXPECTED_CORRUPTED_RATE = CORRUPT_FRAC
SANITY_RATE_MIN = 0.02
SANITY_RATE_MAX = 0.08

NUM_TARGETS_PER_CLASS = 1
SAVE_EVERY_N_SCORES = 500

TRAIN_LAST_LAYER_ONLY = False

ROOT_DIR = "/u/zyu24/Resnet18"
TRAIN_PATH = "/u/zyu24/Resnet18/OCT2017 /train"
VAL_PATH = "/u/zyu24/Resnet18/OCT2017 /val"
TEST_PATH = "/u/zyu24/Resnet18/OCT2017 /test"

EXP_DIR = "/u/zyu24/Resnet18/results/exp-corrupt5-tracin-auroc"
CKPT_DIR = os.path.join(EXP_DIR, "ckpts")
CURVE_DIR = os.path.join(EXP_DIR, "curves")
TRACIN_DIR = os.path.join(EXP_DIR, "tracin")
PLOT_DIR = os.path.join(EXP_DIR, "plots")

for d in [EXP_DIR, CKPT_DIR, CURVE_DIR, TRACIN_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

CONFIG_PATH = os.path.join(EXP_DIR, "config.json")

TRAIN_INDICES_PATH = os.path.join(TRACIN_DIR, "tracin_train_indices.csv")
COMBINED_RESULTS_PATH = os.path.join(EXP_DIR, "corrupt5_detection_results.csv")
SUMMARY_CSV_PATH = os.path.join(EXP_DIR, "corrupt5_detection_summary.csv")
SUMMARY_TXT_PATH = os.path.join(EXP_DIR, "corrupt5_detection_summary.txt")

AUC_METRICS_PATH = os.path.join(EXP_DIR, "corrupt5_auc_metrics.csv")
AUC_SUMMARY_CSV_PATH = os.path.join(EXP_DIR, "corrupt5_auc_summary.csv")
AUC_SUMMARY_TXT_PATH = os.path.join(EXP_DIR, "corrupt5_auc_summary.txt")
SCORING_SANITY_PATH = os.path.join(EXP_DIR, "corrupt5_scored_subset_sanity.csv")


# =========================================================
# Reproducibility
# =========================================================
def set_all_seeds(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# Dataset
# =========================================================
class CustomImageDataset(Dataset):
    def __init__(self, ds_path, transforms=None, target_transform=None):
        self.ds_path = ds_path
        self.transforms = transforms
        self.target_transform = target_transform

        self.label_map = {
            "CNV": 0,
            "DME": 1,
            "DRUSEN": 2,
            "NORMAL": 3,
        }

        self.idx_to_label_name = {
            0: "CNV",
            1: "DME",
            2: "DRUSEN",
            3: "NORMAL",
        }

        self.img_paths = []

        for label_name in sorted(os.listdir(ds_path)):
            cls_dir = os.path.join(ds_path, label_name)

            if not os.path.isdir(cls_dir):
                continue

            if label_name not in self.label_map:
                continue

            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    self.img_paths.append(os.path.join(cls_dir, fname))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]

        image = read_image(img_path)
        label_name = img_path.split("/")[-2]

        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        elif image.shape[0] > 3:
            image = image[:3]

        image = image.float() / 255.0

        if self.transforms:
            image = self.transforms(image)

        image = T.Resize((224, 224))(image)

        label = self.label_map[label_name]

        if self.target_transform:
            label = self.target_transform(label)

        return image, label


class CorruptedLabelDataset(Dataset):
    """
    Wrap a clean training dataset and corrupt only the labels.

    The images stay unchanged.
    Only a randomly selected 5% subset of labels is replaced by an incorrect class.
    """
    def __init__(self, base_dataset, corrupt_frac=0.05, num_classes=4, seed=0):
        self.base = base_dataset
        self.num_classes = num_classes
        self.img_paths = base_dataset.img_paths

        rng = np.random.default_rng(seed)

        n = len(base_dataset)
        m = int(n * corrupt_frac)

        corrupt_indices = rng.choice(n, size=m, replace=False)
        self.corrupt_indices = set(map(int, corrupt_indices))

        self.clean_labels = []
        self.new_labels = []

        for i in range(n):
            _, y = base_dataset[i]
            clean_y = int(y)

            if i in self.corrupt_indices:
                other_labels = [
                    c for c in range(num_classes)
                    if c != clean_y
                ]
                new_y = int(rng.choice(other_labels))
            else:
                new_y = clean_y

            self.clean_labels.append(clean_y)
            self.new_labels.append(new_y)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, _ = self.base[idx]
        y = self.new_labels[idx]
        return x, y

    def corruption_table(self):
        rows = []

        for idx in sorted(list(self.corrupt_indices)):
            rows.append(
                {
                    "train_idx": int(idx),
                    "path": self.img_paths[int(idx)],
                    "clean_label": int(self.clean_labels[int(idx)]),
                    "corrupted_label": int(self.new_labels[int(idx)]),
                }
            )

        return pd.DataFrame(rows)


train_data = CustomImageDataset(TRAIN_PATH)
val_data = CustomImageDataset(VAL_PATH)
test_data = CustomImageDataset(TEST_PATH)

train_len = len(train_data)
val_len = len(val_data)
test_len = len(test_data)

print("train size:", train_len)
print("val size:", val_len)
print("test size:", test_len)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# =========================================================
# Model helpers
# =========================================================
criterion = nn.CrossEntropyLoss()


def make_fresh_model(
    num_classes=NUM_CLASSES,
    train_last_layer_only=TRAIN_LAST_LAYER_ONLY,
):
    model = models.resnet18(pretrained=True)

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    if train_last_layer_only:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    return model.to(device)


def evaluate_loader(model, loader, total_len):
    model.eval()

    running_loss = 0.0
    running_correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            _, preds = torch.max(logits, 1)
            loss = criterion(logits, y)

            running_loss += loss.item() * x.size(0)
            running_correct += torch.sum(preds == y.data).item()

    avg_loss = running_loss / total_len
    avg_acc = running_correct / total_len

    return float(avg_loss), float(avg_acc)


def single_test_loss_and_pred(model, test_idx):
    model.eval()

    x, y = test_data[test_idx]
    x = x.unsqueeze(0).to(device)
    y_tensor = torch.tensor([int(y)], device=device)

    with torch.no_grad():
        logits = model(x)
        loss = criterion(logits, y_tensor).item()
        pred = logits.argmax(dim=1).item()

    return float(loss), int(pred)


def load_final_model(model_path):
    model = make_fresh_model()

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)

    model.to(device)
    model.eval()

    return model


def load_ckpt_into_model(path, model_obj):
    obj = torch.load(path, map_location=device)

    model_obj.load_state_dict(obj["model_state"])
    model_obj.to(device)
    model_obj.eval()

    return obj.get("epoch", None)


# =========================================================
# Plot helpers
# =========================================================
def plot_loss_curve(history, title, save_path):
    plt.figure(figsize=(7, 5))

    plt.plot(history["train_loss"], label="train loss")
    plt.plot(history["val_loss"], label="val loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close()

    print("saved:", save_path)


def plot_detection_bars(summary_df, save_path):
    plt.figure(figsize=(8, 5))

    labels = summary_df["rank_group"].tolist()
    values = summary_df["corrupted_fraction_mean"].tolist()
    stds = summary_df["corrupted_fraction_std"].tolist()

    plt.bar(labels, values, yerr=stds, capsize=5)

    plt.axhline(
        y=CORRUPT_FRAC,
        linestyle="--",
        linewidth=1,
        label=f"random baseline = {CORRUPT_FRAC}",
    )

    plt.ylabel("Corrupted fraction")
    plt.title("Corrupted label fraction in ranked TracIn groups")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close()

    print("saved:", save_path)


def safe_roc_auc(y_true, y_score):
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return float("nan")


def safe_average_precision(y_true, y_score):
    try:
        return float(average_precision_score(y_true, y_score))
    except ValueError:
        return float("nan")


def plot_auc_summary(auc_summary_df, save_path):
    metric_cols = [
        "auroc_bottom_mean",
        "auroc_top_mean",
        "auroc_abs_mean",
        "auprc_bottom_mean",
        "auprc_top_mean",
        "auprc_abs_mean",
    ]

    existing_cols = [c for c in metric_cols if c in auc_summary_df.columns]

    if len(existing_cols) == 0:
        return

    labels = existing_cols
    values = [float(auc_summary_df.loc[0, c]) for c in existing_cols]

    plt.figure(figsize=(9, 5))
    plt.bar(labels, values)
    plt.axhline(y=0.5, linestyle="--", linewidth=1, label="AUROC random baseline = 0.5")
    plt.ylabel("Mean metric value")
    plt.title("Corruption detection AUC metrics across runs")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    print("saved:", save_path)


def plot_run_roc_pr_curves(df_scores, run_idx):
    y_true = df_scores["is_corrupted"].astype(int).to_numpy()
    raw_scores = df_scores["tracin_score"].astype(float).to_numpy()

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        print(f"Skipping ROC/PR plots for run {run_idx}: only one class in y_true.")
        return

    score_variants = {
        "bottom_score = -TracIn": -raw_scores,
        "top_score = TracIn": raw_scores,
        "abs_score = |TracIn|": np.abs(raw_scores),
    }

    plt.figure(figsize=(6, 5))

    for label, scores in score_variants.items():
        try:
            fpr, tpr, _ = roc_curve(y_true, scores)
            auc_val = roc_auc_score(y_true, scores)
            plt.plot(fpr, tpr, label=f"{label}, AUROC={auc_val:.3f}")
        except ValueError:
            continue

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC curves for corrupted-label detection, run {run_idx}")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    roc_path = os.path.join(PLOT_DIR, f"run{run_idx}_corrupt_detection_roc.png")
    plt.savefig(roc_path, dpi=200)
    plt.close()
    print("saved:", roc_path)

    plt.figure(figsize=(6, 5))

    base_rate = float(y_true.mean())

    for label, scores in score_variants.items():
        try:
            precision, recall, _ = precision_recall_curve(y_true, scores)
            ap_val = average_precision_score(y_true, scores)
            plt.plot(recall, precision, label=f"{label}, AUPRC={ap_val:.3f}")
        except ValueError:
            continue

    plt.axhline(y=base_rate, linestyle="--", linewidth=1, label=f"random baseline={base_rate:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall curves for corrupted-label detection, run {run_idx}")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()

    pr_path = os.path.join(PLOT_DIR, f"run{run_idx}_corrupt_detection_pr.png")
    plt.savefig(pr_path, dpi=200)
    plt.close()
    print("saved:", pr_path)


def plot_score_distribution_by_corruption(df_scores, run_idx):
    clean_scores = df_scores[df_scores["is_corrupted"] == False]["tracin_score"].astype(float)
    corrupted_scores = df_scores[df_scores["is_corrupted"] == True]["tracin_score"].astype(float)

    if len(clean_scores) == 0 or len(corrupted_scores) == 0:
        print(f"Skipping score distribution plot for run {run_idx}: missing one class.")
        return

    plt.figure(figsize=(7, 5))
    plt.hist(clean_scores, bins=60, alpha=0.6, density=True, label="clean")
    plt.hist(corrupted_scores, bins=60, alpha=0.6, density=True, label="corrupted")
    plt.xlabel("TracIn score")
    plt.ylabel("Density")
    plt.title(f"TracIn score distribution by corruption status, run {run_idx}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(PLOT_DIR, f"run{run_idx}_score_distribution_by_corruption.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("saved:", out_path)



# =========================================================
# Training
# =========================================================
def train_corrupted_model(
    run_idx,
    corrupted_train_data,
    epochs=EPOCHS,
    lr=LR,
):
    final_model_path = os.path.join(
        CKPT_DIR,
        f"corrupt5_run{run_idx}_final.pth",
    )

    curve_csv_path = os.path.join(
        CURVE_DIR,
        f"corrupt5_run{run_idx}_curve.csv",
    )

    curve_png_path = os.path.join(
        CURVE_DIR,
        f"corrupt5_run{run_idx}_loss_curve.png",
    )

    ckpt_paths = [
        os.path.join(
            CKPT_DIR,
            f"corrupt5_run{run_idx}_ref_epoch{ep:02d}.pth",
        )
        for ep in range(SAVE_CKPT_EVERY, epochs + 1, SAVE_CKPT_EVERY)
    ]

    can_reuse = (
        os.path.exists(final_model_path)
        and os.path.exists(curve_csv_path)
        and all(os.path.exists(p) for p in ckpt_paths[-TRACIN_LAST_N:])
    )

    if can_reuse:
        print(f"Reusing finished corrupted run {run_idx}")

        model = load_final_model(final_model_path)
        hist_df = pd.read_csv(curve_csv_path)

        return model, hist_df, ckpt_paths[-TRACIN_LAST_N:]

    set_all_seeds(run_idx)

    train_loader = DataLoader(
        corrupted_train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = make_fresh_model()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    start = time.time()

    for ep in range(1, epochs + 1):
        print(f"Epoch {ep}/{epochs}")
        print("-" * 10)

        model.train()

        running_loss = 0.0
        running_correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)
            _, preds = torch.max(logits, 1)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            running_correct += torch.sum(preds == y.data).item()
            total += x.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))

        print("train loss: {:4f} acc: {:4f}".format(train_loss, train_acc))

        val_loss, val_acc = evaluate_loader(model, val_loader, val_len)

        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))

        print("val loss: {:4f} acc: {:4f}".format(val_loss, val_acc))

        if ep % SAVE_CKPT_EVERY == 0:
            ckpt_path = os.path.join(
                CKPT_DIR,
                f"corrupt5_run{run_idx}_ref_epoch{ep:02d}.pth",
            )

            torch.save(
                {
                    "epoch": ep,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                },
                ckpt_path,
            )

            print("saved:", ckpt_path)

    elapsed_min = (time.time() - start) / 60.0

    hist_df = pd.DataFrame(
        [
            {
                "epoch": i + 1,
                "train_loss": history["train_loss"][i],
                "val_loss": history["val_loss"][i],
                "train_acc": history["train_acc"][i],
                "val_acc": history["val_acc"][i],
            }
            for i in range(len(history["train_loss"]))
        ]
    )

    hist_df.to_csv(curve_csv_path, index=False)

    print("saved:", curve_csv_path)

    plot_loss_curve(
        history,
        title=f"5% corrupted-label training run {run_idx}",
        save_path=curve_png_path,
    )

    torch.save(model.state_dict(), final_model_path)

    print("saved:", final_model_path)
    print(f"corrupt5 run {run_idx} finished in {elapsed_min:.1f} min")

    return model, hist_df, ckpt_paths[-TRACIN_LAST_N:]


# =========================================================
# Target selection
# =========================================================
def get_all_test_losses_and_preds(model):
    model.eval()

    rows = []

    with torch.no_grad():
        for i in range(len(test_data)):
            x, y = test_data[i]
            x = x.unsqueeze(0).to(device)
            y_tensor = torch.tensor([int(y)], device=device)

            logits = model(x)
            loss = criterion(logits, y_tensor).item()
            pred = logits.argmax(dim=1).item()

            rows.append(
                {
                    "idx": int(i),
                    "path": test_data.img_paths[i],
                    "y_true": int(y),
                    "y_pred": int(pred),
                    "loss": float(loss),
                    "is_misclassified": bool(pred != int(y)),
                }
            )

    return pd.DataFrame(rows)


def choose_target_indices(model, run_idx, num_per_class=1):
    df_all = get_all_test_losses_and_preds(model)

    all_test_path = os.path.join(
        EXP_DIR,
        f"run{run_idx}_all_test_losses.csv",
    )

    df_all.to_csv(all_test_path, index=False)

    selected_rows = []
    selected_indices = set()

    for cls in range(NUM_CLASSES):
        df_cls = df_all[df_all["y_true"] == cls].copy()

        if len(df_cls) == 0:
            continue

        df_wrong_cls = df_cls[df_cls["is_misclassified"] == True].copy()

        if len(df_wrong_cls) > 0:
            candidates = df_wrong_cls.sort_values("loss", ascending=False)
            reason = "misclassified_high_loss"
        else:
            candidates = df_cls.sort_values("loss", ascending=False)
            reason = "highest_loss_in_class"

        count = 0

        for _, row in candidates.iterrows():
            idx = int(row["idx"])

            if idx in selected_indices:
                continue

            selected_indices.add(idx)

            selected_rows.append(
                {
                    "run_idx": run_idx,
                    "target_rank": len(selected_rows),
                    "target_test_idx": idx,
                    "target_path": row["path"],
                    "target_y_true": int(row["y_true"]),
                    "ref_y_pred": int(row["y_pred"]),
                    "ref_loss": float(row["loss"]),
                    "selection_reason": reason,
                }
            )

            count += 1

            if count >= num_per_class:
                break

    df_selected = pd.DataFrame(selected_rows)

    target_path = os.path.join(
        EXP_DIR,
        f"run{run_idx}_target_selection.csv",
    )

    df_selected.to_csv(target_path, index=False)

    print("saved:", target_path)
    print("Selected target samples:")
    print(df_selected.to_string(index=False))

    return df_selected["target_test_idx"].astype(int).tolist()


# =========================================================
# TracIn helpers
# =========================================================
def make_tracin_model():
    return make_fresh_model()


def grad_fc_vec(model_obj, x, y):
    model_obj.zero_grad(set_to_none=True)

    logits = model_obj(x)
    loss = criterion(logits, y)

    grads = torch.autograd.grad(
        loss,
        model_obj.fc.parameters(),
        retain_graph=False,
        create_graph=False,
    )

    return torch.cat(
        [g.reshape(-1) for g in grads]
    )


def tracin_indices_path_for_run(run_idx):
    if USE_PER_RUN_TRACIN_INDICES:
        return os.path.join(TRACIN_DIR, f"run{run_idx}_tracin_train_indices.csv")
    return TRAIN_INDICES_PATH


def corruption_rate_for_indices(train_indices, corrupted_train_data):
    corrupt_set = set(int(x) for x in corrupted_train_data.corrupt_indices)
    if len(train_indices) == 0:
        return 0, float("nan")
    num_corrupted = sum(int(i) in corrupt_set for i in train_indices)
    return int(num_corrupted), float(num_corrupted / len(train_indices))


def sample_train_indices_for_tracin(run_idx):
    if TRACIN_K is None or TRACIN_K >= len(train_data):
        return np.arange(len(train_data), dtype=int)

    rng = np.random.default_rng(TRACIN_SEED + int(run_idx))
    return rng.choice(
        len(train_data),
        size=TRACIN_K,
        replace=False,
    ).astype(int)


def choose_or_load_train_indices_for_tracin(run_idx, corrupted_train_data):
    """
    Load or sample training indices used for TracIn scoring.

    Important fix:
    The old code reused one global index file. If that file was accidentally generated
    from corrupted indices or from a biased subset, one run could have a corrupted rate
    far away from the expected 5%. We now use per-run index files and add a sanity check.
    """
    path = tracin_indices_path_for_run(run_idx)

    arr = None

    if os.path.exists(path):
        df = pd.read_csv(path)

        if "train_idx" in df.columns and len(df) > 0:
            arr = df["train_idx"].astype(int).to_numpy()
            print("Reusing TracIn train indices:", path)

    if arr is None:
        arr = sample_train_indices_for_tracin(run_idx)
        pd.DataFrame({"train_idx": arr}).to_csv(path, index=False)
        print("saved:", path)

    num_corrupted, corrupted_rate = corruption_rate_for_indices(
        arr,
        corrupted_train_data,
    )

    sanity_row = {
        "run_idx": int(run_idx),
        "indices_path": path,
        "num_tracin_indices": int(len(arr)),
        "num_corrupted_in_scored": int(num_corrupted),
        "corrupted_rate_in_scored": float(corrupted_rate),
        "expected_corrupted_rate": float(EXPECTED_CORRUPTED_RATE),
        "sanity_rate_min": float(SANITY_RATE_MIN),
        "sanity_rate_max": float(SANITY_RATE_MAX),
        "passed_sanity_check": bool(SANITY_RATE_MIN <= corrupted_rate <= SANITY_RATE_MAX),
    }

    sanity_path = os.path.join(
        TRACIN_DIR,
        f"run{run_idx}_scored_subset_sanity.csv",
    )

    pd.DataFrame([sanity_row]).to_csv(sanity_path, index=False)

    print("Num TracIn train indices:", len(arr))
    print("Corrupted in scored subset:", num_corrupted)
    print("Corrupted rate in scored subset:", corrupted_rate)
    print("saved:", sanity_path)

    # If an old stale index file is clearly biased, resample once and overwrite it.
    if not sanity_row["passed_sanity_check"]:
        print(
            "WARNING: scored subset corrupted rate is outside sanity range. "
            "Resampling TracIn indices once to avoid stale/biased index files."
        )

        arr = sample_train_indices_for_tracin(run_idx + 10000)

        pd.DataFrame({"train_idx": arr}).to_csv(path, index=False)

        num_corrupted, corrupted_rate = corruption_rate_for_indices(
            arr,
            corrupted_train_data,
        )

        sanity_row.update(
            {
                "num_tracin_indices": int(len(arr)),
                "num_corrupted_in_scored": int(num_corrupted),
                "corrupted_rate_in_scored": float(corrupted_rate),
                "passed_sanity_check": bool(SANITY_RATE_MIN <= corrupted_rate <= SANITY_RATE_MAX),
                "resampled_due_to_failed_sanity_check": True,
            }
        )

        pd.DataFrame([sanity_row]).to_csv(sanity_path, index=False)

        print("After resampling:")
        print("Num TracIn train indices:", len(arr))
        print("Corrupted in scored subset:", num_corrupted)
        print("Corrupted rate in scored subset:", corrupted_rate)
        print("saved:", sanity_path)

    return arr



def score_one_checkpoint_for_targets(
    ckpt_path,
    train_indices,
    target_indices,
    corrupted_train_data,
    run_idx,
):
    epoch_name = os.path.basename(ckpt_path).replace(".pth", "")

    out_csv = os.path.join(
        TRACIN_DIR,
        f"run{run_idx}_{epoch_name}_multi_target_scores.csv",
    )

    if os.path.exists(out_csv):
        existing = pd.read_csv(out_csv)

        if "train_idx" in existing.columns and "score" in existing.columns:
            print("Reusing checkpoint TracIn scores:", out_csv)
            return existing

    tracin_model = make_tracin_model()

    ep = load_ckpt_into_model(ckpt_path, tracin_model)

    print("Loaded ckpt epoch:", ep)
    print("Scoring checkpoint:", ckpt_path)
    print("Num train samples to score:", len(train_indices))
    print("Num target samples:", len(target_indices))

    # Average gradients across selected target test samples.
    target_grad_list = []

    for target_idx in target_indices:
        x_test, y_test = test_data[int(target_idx)]
        x_test = x_test.unsqueeze(0).to(device)
        y_test = torch.tensor([int(y_test)], device=device)

        g_test = grad_fc_vec(
            tracin_model,
            x_test,
            y_test,
        ).detach()

        target_grad_list.append(g_test)

    g_test_mean = torch.stack(target_grad_list, dim=0).mean(dim=0)

    rows = []

    for count, train_idx in enumerate(train_indices, 1):
        train_idx = int(train_idx)

        x_tr, y_tr = corrupted_train_data[train_idx]
        x_tr = x_tr.unsqueeze(0).to(device)
        y_tr = torch.tensor([int(y_tr)], device=device)

        g_tr = grad_fc_vec(
            tracin_model,
            x_tr,
            y_tr,
        ).detach()

        score = torch.dot(g_test_mean, g_tr).item()

        rows.append(
            {
                "train_idx": train_idx,
                "score": float(score),
            }
        )

        if count % SAVE_EVERY_N_SCORES == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"saved partial {out_csv}: {count}/{len(train_indices)}")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("saved:", out_csv)

    return df


def compute_tracin_scores_for_run(
    run_idx,
    ckpt_paths,
    target_indices,
    corrupted_train_data,
):
    out_csv = os.path.join(
        TRACIN_DIR,
        f"run{run_idx}_final_tracin_scores.csv",
    )

    required_cols = [
        "train_idx",
        "tracin_score",
        "is_corrupted",
        "clean_label",
        "used_label",
        "path",
    ]

    if os.path.exists(out_csv):
        df = pd.read_csv(out_csv)

        if all(c in df.columns for c in required_cols):
            print("Reusing final TracIn scores:", out_csv)
            return df

    train_indices = choose_or_load_train_indices_for_tracin(run_idx, corrupted_train_data)

    selected_ckpts = ckpt_paths[-TRACIN_LAST_N:]

    score_frames = []
    score_col_names = []

    for ckpt_path in selected_ckpts:
        df_ckpt = score_one_checkpoint_for_targets(
            ckpt_path=ckpt_path,
            train_indices=train_indices,
            target_indices=target_indices,
            corrupted_train_data=corrupted_train_data,
            run_idx=run_idx,
        )

        score_col = os.path.basename(ckpt_path).replace(".pth", "")

        df_ckpt = df_ckpt.rename(columns={"score": score_col})
        score_frames.append(df_ckpt[["train_idx", score_col]])
        score_col_names.append(score_col)

    merged = score_frames[0]

    for df in score_frames[1:]:
        merged = merged.merge(
            df,
            on="train_idx",
            how="inner",
        )

    merged["tracin_score"] = merged[score_col_names].mean(axis=1)

    corrupt_set = corrupted_train_data.corrupt_indices

    merged["is_corrupted"] = merged["train_idx"].apply(
        lambda i: bool(int(i) in corrupt_set)
    )

    merged["clean_label"] = merged["train_idx"].apply(
        lambda i: int(corrupted_train_data.clean_labels[int(i)])
    )

    merged["used_label"] = merged["train_idx"].apply(
        lambda i: int(corrupted_train_data.new_labels[int(i)])
    )

    merged["path"] = merged["train_idx"].apply(
        lambda i: train_data.img_paths[int(i)]
    )

    merged = merged.sort_values("tracin_score", ascending=True)
    merged.to_csv(out_csv, index=False)

    print("saved:", out_csv)

    return merged



# =========================================================
# AUC / ranking metrics
# =========================================================
def compute_auc_metrics_from_scores(df_scores, run_idx):
    """
    Standard mislabeled/corrupted-label detection metrics.

    y_true:
        1 = corrupted label
        0 = clean label

    Scores:
        -tracin_score: bottom TracIn side is suspicious
         tracin_score: top TracIn side is suspicious
        |tracin_score|: both extremes are suspicious
    """
    y_true = df_scores["is_corrupted"].astype(int).to_numpy()
    scores = df_scores["tracin_score"].astype(float).to_numpy()

    num_scored = int(len(df_scores))
    num_corrupted = int(y_true.sum())
    corrupted_rate = float(y_true.mean()) if num_scored > 0 else float("nan")

    bottom_scores = -scores
    top_scores = scores
    abs_scores = np.abs(scores)

    row = {
        "run_idx": int(run_idx),
        "num_scored": num_scored,
        "num_corrupted_in_scored": num_corrupted,
        "num_clean_in_scored": int(num_scored - num_corrupted),
        "corrupted_rate_in_scored": corrupted_rate,
        "random_auroc_baseline": 0.5,
        "random_auprc_baseline": corrupted_rate,

        "auroc_bottom": safe_roc_auc(y_true, bottom_scores),
        "auroc_top": safe_roc_auc(y_true, top_scores),
        "auroc_abs": safe_roc_auc(y_true, abs_scores),

        "auprc_bottom": safe_average_precision(y_true, bottom_scores),
        "auprc_top": safe_average_precision(y_true, top_scores),
        "auprc_abs": safe_average_precision(y_true, abs_scores),
    }

    # Which direction works best for this run?
    auroc_candidates = {
        "bottom": row["auroc_bottom"],
        "top": row["auroc_top"],
        "abs": row["auroc_abs"],
    }

    valid_candidates = {
        k: v for k, v in auroc_candidates.items()
        if not pd.isna(v)
    }

    if len(valid_candidates) > 0:
        best_name = max(valid_candidates, key=valid_candidates.get)
        row["best_auroc_direction"] = best_name
        row["best_auroc"] = float(valid_candidates[best_name])
    else:
        row["best_auroc_direction"] = "nan"
        row["best_auroc"] = float("nan")

    out_path = os.path.join(EXP_DIR, f"run{run_idx}_auc_metrics.csv")
    pd.DataFrame([row]).to_csv(out_path, index=False)

    print("saved:", out_path)
    print("AUC metrics:")
    print(pd.DataFrame([row]).to_string(index=False))

    plot_run_roc_pr_curves(df_scores, run_idx)
    plot_score_distribution_by_corruption(df_scores, run_idx)

    return row


def summarize_auc_metrics(auc_df):
    metric_cols = [
        "auroc_bottom",
        "auroc_top",
        "auroc_abs",
        "auprc_bottom",
        "auprc_top",
        "auprc_abs",
        "best_auroc",
    ]

    summary = {}

    for col in metric_cols:
        summary[f"{col}_mean"] = float(auc_df[col].mean())
        summary[f"{col}_std"] = float(auc_df[col].std())
        summary[f"{col}_min"] = float(auc_df[col].min())
        summary[f"{col}_max"] = float(auc_df[col].max())

    summary["num_runs"] = int(auc_df["run_idx"].nunique())
    summary["mean_corrupted_rate_in_scored"] = float(auc_df["corrupted_rate_in_scored"].mean())
    summary["random_auroc_baseline"] = 0.5
    summary["random_auprc_baseline_mean"] = float(auc_df["random_auprc_baseline"].mean())

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(AUC_SUMMARY_CSV_PATH, index=False)

    with open(AUC_SUMMARY_TXT_PATH, "w") as f:
        f.write("Experiment: 5% label corruption detection with AUROC/AUPRC\n")
        f.write(f"EXP_DIR: {EXP_DIR}\n")
        f.write(f"num_repeat_runs: {NUM_REPEAT_RUNS}\n")
        f.write(f"corrupt_frac: {CORRUPT_FRAC}\n")
        f.write(f"tracin_k: {TRACIN_K}\n")
        f.write("\nInterpretation:\n")
        f.write("AUROC = 0.5 means random ranking.\n")
        f.write("AUPRC random baseline is the corrupted rate in the scored subset.\n")
        f.write("auroc_bottom uses -TracIn score, so bottom-ranked samples are treated as suspicious.\n")
        f.write("auroc_top uses TracIn score, so top-ranked samples are treated as suspicious.\n")
        f.write("auroc_abs uses |TracIn score|, so both extremes are treated as suspicious.\n")
        f.write("\nSummary:\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\nRaw AUC metrics:\n")
        f.write(auc_df.to_string(index=False))
        f.write("\n")

    print("saved:", AUC_SUMMARY_CSV_PATH)
    print("saved:", AUC_SUMMARY_TXT_PATH)
    print("AUC summary:")
    print(summary_df.to_string(index=False))

    plot_auc_summary(
        summary_df,
        os.path.join(PLOT_DIR, "auc_summary_bar.png"),
    )

    return summary_df


# =========================================================
# Detection evaluation
# =========================================================
def evaluate_detection_from_scores(df_scores, run_idx):
    rows = []

    n = len(df_scores)

    rank_settings = [
        ("bottom_1pct", "bottom", max(1, int(0.01 * n))),
        ("bottom_5pct", "bottom", max(1, int(0.05 * n))),
        ("bottom_10pct", "bottom", max(1, int(0.10 * n))),
        ("top_1pct", "top", max(1, int(0.01 * n))),
        ("top_5pct", "top", max(1, int(0.05 * n))),
        ("top_10pct", "top", max(1, int(0.10 * n))),
    ]

    total_corrupted_in_scored = int(df_scores["is_corrupted"].sum())
    corrupted_rate_in_scored = float(df_scores["is_corrupted"].mean())

    for rank_group, direction, k in rank_settings:
        if direction == "bottom":
            sub = df_scores.sort_values(
                "tracin_score",
                ascending=True,
            ).head(k)
        else:
            sub = df_scores.sort_values(
                "tracin_score",
                ascending=False,
            ).head(k)

        num_corrupted = int(sub["is_corrupted"].sum())
        corrupted_fraction = float(sub["is_corrupted"].mean())

        if total_corrupted_in_scored > 0:
            recall = num_corrupted / total_corrupted_in_scored
        else:
            recall = np.nan

        if corrupted_rate_in_scored > 0:
            enrichment = corrupted_fraction / corrupted_rate_in_scored
        else:
            enrichment = np.nan

        rows.append(
            {
                "run_idx": run_idx,
                "rank_group": rank_group,
                "direction": direction,
                "k": k,
                "num_scored": n,
                "total_corrupted_in_scored": total_corrupted_in_scored,
                "corrupted_rate_in_scored": corrupted_rate_in_scored,
                "num_corrupted_in_group": num_corrupted,
                "corrupted_fraction": corrupted_fraction,
                "recall_among_scored_corrupted": recall,
                "enrichment_over_random": enrichment,
            }
        )

    result_df = pd.DataFrame(rows)

    out_path = os.path.join(
        EXP_DIR,
        f"run{run_idx}_detection_summary.csv",
    )

    result_df.to_csv(out_path, index=False)

    print("saved:", out_path)
    print(result_df.to_string(index=False))

    return result_df


def summarize_all_runs(all_detection_df):
    summary = (
        all_detection_df
        .groupby("rank_group")
        .agg(
            corrupted_fraction_mean=("corrupted_fraction", "mean"),
            corrupted_fraction_std=("corrupted_fraction", "std"),
            recall_mean=("recall_among_scored_corrupted", "mean"),
            recall_std=("recall_among_scored_corrupted", "std"),
            enrichment_mean=("enrichment_over_random", "mean"),
            enrichment_std=("enrichment_over_random", "std"),
            num_runs=("run_idx", "nunique"),
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_CSV_PATH, index=False)

    print("saved:", SUMMARY_CSV_PATH)

    with open(SUMMARY_TXT_PATH, "w") as f:
        f.write("Experiment: 5% label corruption TracIn detection\n")
        f.write(f"EXP_DIR: {EXP_DIR}\n")
        f.write(f"num_repeat_runs: {NUM_REPEAT_RUNS}\n")
        f.write(f"corrupt_frac: {CORRUPT_FRAC}\n")
        f.write(f"epochs: {EPOCHS}\n")
        f.write(f"tracin_last_n: {TRACIN_LAST_N}\n")
        f.write(f"tracin_k: {TRACIN_K}\n")
        f.write(f"num_targets_per_class: {NUM_TARGETS_PER_CLASS}\n")
        f.write("\nSummary across runs:\n")
        f.write(summary.to_string(index=False))
        f.write("\n\nRaw detection results:\n")
        f.write(all_detection_df.to_string(index=False))
        f.write("\n")

    print("saved:", SUMMARY_TXT_PATH)

    plot_detection_bars(
        summary,
        os.path.join(PLOT_DIR, "corrupted_fraction_by_rank_group.png"),
    )

    return summary


# =========================================================
# Main
# =========================================================
def main():
    config = {
        "experiment": "5 percent label corruption TracIn detection",
        "exp_dir": EXP_DIR,
        "train_path": TRAIN_PATH,
        "val_path": VAL_PATH,
        "test_path": TEST_PATH,
        "num_classes": NUM_CLASSES,
        "corrupt_frac": CORRUPT_FRAC,
        "num_repeat_runs": NUM_REPEAT_RUNS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "save_ckpt_every": SAVE_CKPT_EVERY,
        "tracin_last_n": TRACIN_LAST_N,
        "tracin_k": TRACIN_K,
        "tracin_seed": TRACIN_SEED,
        "use_per_run_tracin_indices": USE_PER_RUN_TRACIN_INDICES,
        "sanity_rate_min": SANITY_RATE_MIN,
        "sanity_rate_max": SANITY_RATE_MAX,
        "num_targets_per_class": NUM_TARGETS_PER_CLASS,
        "train_size": train_len,
        "val_size": val_len,
        "test_size": test_len,
        "note": (
            "Only train labels are corrupted. Validation and test labels remain clean. "
            "Detection is evaluated by top/bottom corrupted fractions and by AUROC/AUPRC with score, -score, and abs(score)."
        ),
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    print("saved:", CONFIG_PATH)

    all_run_metric_rows = []
    all_detection_rows = []
    all_auc_rows = []

    for run_idx in range(NUM_REPEAT_RUNS):
        print("=" * 80)
        print(f"5% corruption detection run {run_idx + 1}/{NUM_REPEAT_RUNS}")
        print("=" * 80)

        set_all_seeds(run_idx)

        corrupted_train_data = CorruptedLabelDataset(
            train_data,
            corrupt_frac=CORRUPT_FRAC,
            num_classes=NUM_CLASSES,
            seed=run_idx,
        )

        corrupt_df = corrupted_train_data.corruption_table()

        corrupt_path = os.path.join(
            EXP_DIR,
            f"run{run_idx}_corrupted_indices.csv",
        )

        corrupt_df.to_csv(corrupt_path, index=False)

        print("num corrupted samples:", len(corrupt_df))
        print("saved:", corrupt_path)

        model, hist_df, ckpt_paths = train_corrupted_model(
            run_idx=run_idx,
            corrupted_train_data=corrupted_train_data,
            epochs=EPOCHS,
            lr=LR,
        )

        val_loss, val_acc = evaluate_loader(
            model,
            val_loader,
            val_len,
        )

        test_loss, test_acc = evaluate_loader(
            model,
            test_loader,
            test_len,
        )

        target_indices = choose_target_indices(
            model,
            run_idx=run_idx,
            num_per_class=NUM_TARGETS_PER_CLASS,
        )

        all_run_metric_rows.append(
            {
                "run_idx": run_idx,
                "seed": run_idx,
                "num_corrupted": len(corrupt_df),
                "corrupt_frac": CORRUPT_FRAC,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "num_targets": len(target_indices),
            }
        )

        run_metrics_path = os.path.join(
            EXP_DIR,
            "corrupt5_run_metrics.csv",
        )

        pd.DataFrame(all_run_metric_rows).to_csv(
            run_metrics_path,
            index=False,
        )

        print("saved:", run_metrics_path)

        df_scores = compute_tracin_scores_for_run(
            run_idx=run_idx,
            ckpt_paths=ckpt_paths,
            target_indices=target_indices,
            corrupted_train_data=corrupted_train_data,
        )

        auc_row = compute_auc_metrics_from_scores(
            df_scores=df_scores,
            run_idx=run_idx,
        )

        all_auc_rows.append(auc_row)

        auc_df_running = pd.DataFrame(all_auc_rows)
        auc_df_running.to_csv(AUC_METRICS_PATH, index=False)
        print("saved:", AUC_METRICS_PATH)

        detection_df = evaluate_detection_from_scores(
            df_scores=df_scores,
            run_idx=run_idx,
        )

        all_detection_rows.append(detection_df)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_detection_df = pd.concat(
        all_detection_rows,
        ignore_index=True,
    )

    all_detection_df.to_csv(COMBINED_RESULTS_PATH, index=False)

    print("saved:", COMBINED_RESULTS_PATH)

    if len(all_auc_rows) > 0:
        auc_df = pd.DataFrame(all_auc_rows)
        auc_df.to_csv(AUC_METRICS_PATH, index=False)
        print("saved:", AUC_METRICS_PATH)
        summarize_auc_metrics(auc_df)

    sanity_frames = []
    for run_idx in range(NUM_REPEAT_RUNS):
        sanity_path = os.path.join(
            TRACIN_DIR,
            f"run{run_idx}_scored_subset_sanity.csv",
        )
        if os.path.exists(sanity_path):
            sanity_frames.append(pd.read_csv(sanity_path))

    if len(sanity_frames) > 0:
        sanity_df = pd.concat(sanity_frames, ignore_index=True)
        sanity_df.to_csv(SCORING_SANITY_PATH, index=False)
        print("saved:", SCORING_SANITY_PATH)

    summarize_all_runs(all_detection_df)

    print("All done.")


if __name__ == "__main__":
    main()