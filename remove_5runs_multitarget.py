# -*- coding: utf-8 -*-
"""
remove_5runs_multitarget.py

Group leave-out validation experiment:
- Train baseline 5 times.
- Each baseline run trains 10 epochs and saves checkpoints every 2 epochs.
- Compute TracIn scores from all 5 baseline runs.
- For each baseline run, TracIn uses the last 5 saved checkpoints.
- Average the 5 run-level TracIn scores into one final tracin_score.
- Remove bottom 5% training samples ranked by averaged TracIn score.
- Retrain 5 times after removing bottom 5%.
- Select multiple target test samples, ideally one high-loss / misclassified sample per class.
- Save results to:
    /u/zyu24/Resnet18/results/exp-rem-bot-5runs
"""

import os
import json
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

BASELINE_EPOCHS = 10
REMOVED_EPOCHS = 10

NUM_REPEAT_RUNS = 5
BATCH_SIZE = 64
LR = 0.001

TRAIN_LAST_LAYER_ONLY = False

TRACIN_LAST_N = 5
TRACIN_SCORE_COL = "tracin_score"

# None means score all training samples.
# If it is too slow, change this to 10000 first.
TRACIN_K = None
TRACIN_SEED = 0

REMOVE_PERCENT = 0.05
SAVE_EVERY_N_SCORES = 500

ROOT_DIR = "/u/zyu24/Resnet18"
TRAIN_PATH = "/u/zyu24/Resnet18/OCT2017 /train"
VAL_PATH = "/u/zyu24/Resnet18/OCT2017 /val"
TEST_PATH = "/u/zyu24/Resnet18/OCT2017 /test"

EXP_DIR = "/u/zyu24/Resnet18/results/exp-rem-bot-5runs"
CKPT_DIR = os.path.join(EXP_DIR, "ckpts")
CURVE_DIR = os.path.join(EXP_DIR, "curves")
TRACIN_DIR = os.path.join(EXP_DIR, "tracin")
PLOT_DIR = os.path.join(EXP_DIR, "plots")

for d in [EXP_DIR, CKPT_DIR, CURVE_DIR, TRACIN_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

CONFIG_PATH = os.path.join(EXP_DIR, "config.json")

MISCLF_PATH = os.path.join(EXP_DIR, "misclassified_test.csv")
TARGET_SELECTION_PATH = os.path.join(EXP_DIR, "target_selection.csv")
TARGET_RESULTS_PATH = os.path.join(EXP_DIR, "target_sample_results.csv")

BASELINE_RUNS_PATH = os.path.join(EXP_DIR, "baseline_runs.csv")
REMOVED_RUNS_PATH = os.path.join(EXP_DIR, "removed_bottom5_runs.csv")

TRACIN_INDICES_PATH = os.path.join(TRACIN_DIR, "tracin_train_indices.csv")
TRACIN_SCORES_PATH = os.path.join(EXP_DIR, "tracin_scores.csv")
BOTTOM5_PATH = os.path.join(EXP_DIR, "bottom5_removed_indices.csv")

COMBINED_RESULTS_PATH = os.path.join(EXP_DIR, "group_leaveout_results.csv")
SUMMARY_CSV_PATH = os.path.join(EXP_DIR, "summary_metrics.csv")
SUMMARY_TXT_PATH = os.path.join(EXP_DIR, "summary_metrics.txt")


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


class LeaveGroupOutDataset(Dataset):
    def __init__(self, base_dataset, exclude_indices):
        self.base = base_dataset
        self.exclude_indices = set(map(int, exclude_indices))

        self.indices = [
            i for i in range(len(base_dataset))
            if i not in self.exclude_indices
        ]

        self.img_paths = [
            base_dataset.img_paths[i]
            for i in self.indices
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return self.base[real_idx]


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


def get_misclassified_samples(model):
    model.eval()

    wrong = []

    with torch.no_grad():
        for i in range(len(test_data)):
            x, y = test_data[i]
            x = x.unsqueeze(0).to(device)

            logits = model(x)
            pred = logits.argmax(dim=1).item()

            if pred != int(y):
                wrong.append(
                    {
                        "idx": i,
                        "path": test_data.img_paths[i],
                        "y_true": int(y),
                        "y_pred": int(pred),
                    }
                )

    return pd.DataFrame(wrong)


def choose_analysis_test_idx(model, df_wrong):
    if len(df_wrong) > 0:
        row = df_wrong.iloc[0]

        test_idx = int(row["idx"])

        print("Chosen misclassified test idx:", test_idx)
        print("Test path:", row["path"])
        print("y_true:", row["y_true"])
        print("y_pred:", row["y_pred"])

        return test_idx

    print("No misclassified test samples found.")
    print("Falling back to highest-loss test sample.")

    best_idx = None
    best_loss = -1.0
    best_pred = None
    best_true = None

    model.eval()

    with torch.no_grad():
        for i in range(len(test_data)):
            x, y = test_data[i]
            x = x.unsqueeze(0).to(device)
            y_tensor = torch.tensor([int(y)], device=device)

            logits = model(x)
            loss = criterion(logits, y_tensor).item()
            pred = logits.argmax(dim=1).item()

            if loss > best_loss:
                best_loss = loss
                best_idx = i
                best_pred = pred
                best_true = int(y)

    print("Chosen fallback test idx:", best_idx)
    print("Fallback target loss:", best_loss)
    print("y_true:", best_true)
    print("y_pred:", best_pred)
    print("Test path:", test_data.img_paths[best_idx])

    return int(best_idx)


# =========================================================
# Multi-target analysis helpers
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


def choose_multi_analysis_test_indices(model, num_per_class=1):
    """
    Select multiple target test samples.

    Current design:
    - Try to select one target sample per class.
    - Prefer misclassified samples within that class.
    - If no misclassified sample exists for a class, choose the highest-loss sample in that class.
    - The first selected target is used as the primary target for TracIn removal.
    - All selected targets are used for multi-target evaluation.
    """
    df_all = get_all_test_losses_and_preds(model)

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
                    "target_rank": len(selected_rows),
                    "idx": idx,
                    "path": row["path"],
                    "y_true": int(row["y_true"]),
                    "ref_y_pred": int(row["y_pred"]),
                    "ref_loss": float(row["loss"]),
                    "selection_reason": reason,
                }
            )

            count += 1

            if count >= num_per_class:
                break

    df_selected = pd.DataFrame(selected_rows)
    df_selected.to_csv(TARGET_SELECTION_PATH, index=False)

    print("saved:", TARGET_SELECTION_PATH)
    print("Selected target samples:")
    print(df_selected.to_string(index=False))

    target_indices = df_selected["idx"].astype(int).tolist()

    if len(target_indices) == 0:
        raise RuntimeError("No target samples selected.")

    print("Primary target for TracIn:", target_indices[0])

    return target_indices


def evaluate_target_samples(model, target_indices, condition, run_idx, seed):
    rows = []

    for target_idx in target_indices:
        target_loss, target_pred = single_test_loss_and_pred(
            model,
            int(target_idx),
        )

        y_true = int(test_data[int(target_idx)][1])

        rows.append(
            {
                "condition": condition,
                "run_idx": int(run_idx),
                "seed": int(seed),
                "target_test_idx": int(target_idx),
                "target_path": test_data.img_paths[int(target_idx)],
                "target_y_true": y_true,
                "target_y_pred": int(target_pred),
                "target_correct": bool(int(target_pred) == y_true),
                "target_loss": float(target_loss),
            }
        )

    return rows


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


def plot_aggregate_curves(curve_csv_paths, save_path, title):
    plt.figure(figsize=(9, 6))

    plotted = False

    for path in curve_csv_paths:
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)
        name = os.path.basename(path).replace("_curve.csv", "")

        plt.plot(
            df["epoch"],
            df["train_loss"],
            alpha=0.75,
            label=f"{name} train",
        )

        plt.plot(
            df["epoch"],
            df["val_loss"],
            alpha=0.75,
            linestyle="--",
            label=f"{name} val",
        )

        plotted = True

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True)

    if plotted:
        plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    print("saved:", save_path)


def plot_metric_bars(combined_df, metric, save_path, ylabel):
    groups = ["baseline", "remove_bottom5"]

    means = []
    stds = []

    for group_name in groups:
        vals = (
            combined_df
            .loc[combined_df["condition"] == group_name, metric]
            .dropna()
            .astype(float)
        )

        means.append(vals.mean())
        stds.append(vals.std(ddof=0))

    plt.figure(figsize=(6, 5))

    plt.bar(groups, means, yerr=stds, capsize=5)

    plt.ylabel(ylabel)
    plt.title(f"Baseline vs Remove Bottom 5%: {metric}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close()

    print("saved:", save_path)


# =========================================================
# Training helpers
# =========================================================
def train_model_simple(
    model,
    train_loader,
    val_loader,
    epochs,
    lr,
    save_ckpt_prefix=None,
    save_every=2,
):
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

        if save_ckpt_prefix is not None and ep % save_every == 0:
            ckpt_path = os.path.join(
                CKPT_DIR,
                f"{save_ckpt_prefix}_epoch{ep:02d}.pth",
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

    return model, history


def history_to_df(history):
    rows = []

    for i in range(len(history["train_loss"])):
        rows.append(
            {
                "epoch": i + 1,
                "train_loss": history["train_loss"][i],
                "val_loss": history["val_loss"][i],
                "train_acc": history["train_acc"][i],
                "val_acc": history["val_acc"][i],
            }
        )

    return pd.DataFrame(rows)


def save_or_update_run_result(path, row):
    if os.path.exists(path):
        df = pd.read_csv(path)

        if "run_idx" in df.columns:
            df = df[df["run_idx"] != row["run_idx"]]

        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    else:
        df = pd.DataFrame([row])

    df = df.sort_values("run_idx")
    df.to_csv(path, index=False)

    print("saved:", path)


def baseline_ref_ckpt_paths(run_idx):
    paths = [
        os.path.join(CKPT_DIR, f"baseline_run{run_idx}_ref_epoch{ep:02d}.pth")
        for ep in range(2, BASELINE_EPOCHS + 1, 2)
    ]

    existing_paths = [
        p for p in paths
        if os.path.exists(p)
    ]

    return existing_paths


def load_final_model(model_path):
    model = make_fresh_model()

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)

    model.to(device)
    model.eval()

    return model


def run_training_condition(
    condition,
    run_idx,
    train_dataset,
    epochs,
    save_ref_ckpts=False,
):
    final_model_path = os.path.join(
        CKPT_DIR,
        f"{condition}_run{run_idx}_final.pth",
    )

    curve_csv_path = os.path.join(
        CURVE_DIR,
        f"{condition}_run{run_idx}_curve.csv",
    )

    curve_png_path = os.path.join(
        CURVE_DIR,
        f"{condition}_run{run_idx}_loss_curve.png",
    )

    can_reuse = (
        os.path.exists(final_model_path)
        and os.path.exists(curve_csv_path)
    )

    if save_ref_ckpts and len(baseline_ref_ckpt_paths(run_idx)) < TRACIN_LAST_N:
        can_reuse = False

    if can_reuse:
        print(f"Reusing finished {condition} run {run_idx}")

        model = load_final_model(final_model_path)
        hist_df = pd.read_csv(curve_csv_path)

        return model, hist_df

    set_all_seeds(run_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = make_fresh_model()

    ckpt_prefix = f"baseline_run{run_idx}_ref" if save_ref_ckpts else None

    start = time.time()

    model, history = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=LR,
        save_ckpt_prefix=ckpt_prefix,
        save_every=2,
    )

    elapsed_min = (time.time() - start) / 60.0

    hist_df = history_to_df(history)
    hist_df.to_csv(curve_csv_path, index=False)

    print("saved:", curve_csv_path)

    plot_loss_curve(
        history,
        title=f"{condition} run {run_idx} loss",
        save_path=curve_png_path,
    )

    torch.save(model.state_dict(), final_model_path)

    print("saved:", final_model_path)
    print(f"{condition} run {run_idx} finished in {elapsed_min:.1f} min")

    return model, hist_df


# =========================================================
# TracIn helpers
# =========================================================
def make_tracin_model():
    return make_fresh_model()


def load_ckpt_into_model(path, model_obj):
    obj = torch.load(path, map_location=device)

    model_obj.load_state_dict(obj["model_state"])
    model_obj.to(device)
    model_obj.eval()

    return obj.get("epoch", None)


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


def choose_or_load_train_indices_for_tracin():
    if os.path.exists(TRACIN_INDICES_PATH):
        df = pd.read_csv(TRACIN_INDICES_PATH)

        if "train_idx" in df.columns and len(df) > 0:
            arr = df["train_idx"].astype(int).to_numpy()

            print("Reusing TracIn train indices:", TRACIN_INDICES_PATH)
            print("Num TracIn train indices:", len(arr))

            return arr

    if TRACIN_K is None or TRACIN_K >= len(train_data):
        arr = np.arange(len(train_data), dtype=int)

    else:
        rng = np.random.default_rng(TRACIN_SEED)
        arr = rng.choice(
            len(train_data),
            size=TRACIN_K,
            replace=False,
        ).astype(int)

    pd.DataFrame({"train_idx": arr}).to_csv(
        TRACIN_INDICES_PATH,
        index=False,
    )

    print("saved:", TRACIN_INDICES_PATH)
    print("Num TracIn train indices:", len(arr))

    return arr


def score_one_checkpoint(ckpt_path, train_indices, test_idx):
    epoch_name = os.path.basename(ckpt_path).replace(".pth", "")
    out_csv = os.path.join(TRACIN_DIR, f"{epoch_name}_scores.csv")

    if os.path.exists(out_csv):
        existing = pd.read_csv(out_csv)

        if "train_idx" not in existing.columns or "score" not in existing.columns:
            existing = pd.DataFrame(columns=["train_idx", "score"])

    else:
        existing = pd.DataFrame(columns=["train_idx", "score"])

    done = (
        set(existing["train_idx"].astype(int).tolist())
        if len(existing) > 0
        else set()
    )

    pending = [
        int(i) for i in train_indices
        if int(i) not in done
    ]

    if len(pending) == 0:
        print("Reusing complete checkpoint scores:", out_csv)
        return existing

    tracin_model = make_tracin_model()

    ep = load_ckpt_into_model(ckpt_path, tracin_model)

    print("Loaded ckpt epoch:", ep)
    print("Scoring checkpoint:", ckpt_path)
    print("Already done:", len(done))
    print("Pending:", len(pending))

    x_test, y_test = test_data[test_idx]
    x_test = x_test.unsqueeze(0).to(device)
    y_test = torch.tensor([int(y_test)], device=device)

    g_test = grad_fc_vec(
        tracin_model,
        x_test,
        y_test,
    ).detach()

    new_rows = []

    for count, train_idx in enumerate(pending, 1):
        x_tr, y_tr = train_data[train_idx]
        x_tr = x_tr.unsqueeze(0).to(device)
        y_tr = torch.tensor([int(y_tr)], device=device)

        g_tr = grad_fc_vec(
            tracin_model,
            x_tr,
            y_tr,
        ).detach()

        score = torch.dot(g_test, g_tr).item()

        new_rows.append(
            {
                "train_idx": int(train_idx),
                "score": float(score),
            }
        )

        if count % SAVE_EVERY_N_SCORES == 0:
            existing = pd.concat(
                [existing, pd.DataFrame(new_rows)],
                ignore_index=True,
            )

            existing = existing.drop_duplicates(
                subset=["train_idx"],
                keep="last",
            )

            existing = existing.sort_values("train_idx")
            existing.to_csv(out_csv, index=False)

            print(
                f"saved partial {epoch_name}: "
                f"{len(existing)}/{len(train_indices)}"
            )

            new_rows = []

    if new_rows:
        existing = pd.concat(
            [existing, pd.DataFrame(new_rows)],
            ignore_index=True,
        )

        existing = existing.drop_duplicates(
            subset=["train_idx"],
            keep="last",
        )

        existing = existing.sort_values("train_idx")
        existing.to_csv(out_csv, index=False)

        print(
            f"saved complete {epoch_name}: "
            f"{len(existing)}/{len(train_indices)}"
        )

    return existing


def compute_tracin_scores_for_baseline_run(test_idx, run_idx):
    run_score_path = os.path.join(
        TRACIN_DIR,
        f"baseline_run{run_idx}_tracin_scores.csv",
    )

    run_score_col = f"tracin_run{run_idx}_score"

    if os.path.exists(run_score_path):
        df = pd.read_csv(run_score_path)

        if "train_idx" in df.columns and run_score_col in df.columns:
            print(f"Reusing baseline run {run_idx} TracIn scores:", run_score_path)
            return df

    all_ckpts = baseline_ref_ckpt_paths(run_idx)

    if len(all_ckpts) == 0:
        raise RuntimeError(
            f"No baseline_run{run_idx}_ref checkpoints found. "
            f"Baseline run {run_idx} must save checkpoints first."
        )

    if len(all_ckpts) < TRACIN_LAST_N:
        print(
            f"Warning: baseline run {run_idx} only has {len(all_ckpts)} checkpoints, "
            f"but TRACIN_LAST_N={TRACIN_LAST_N}. "
            f"Using all available checkpoints."
        )

        selected_ckpts = all_ckpts

    else:
        selected_ckpts = all_ckpts[-TRACIN_LAST_N:]

    print(f"Selected last {len(selected_ckpts)} checkpoints for baseline run {run_idx} TracIn:")

    for p in selected_ckpts:
        print("  ", p)

    train_indices = choose_or_load_train_indices_for_tracin()

    print("Num train samples to score:", len(train_indices))

    score_frames = []
    ckpt_score_col_names = []

    for ckpt_path in selected_ckpts:
        df_ckpt = score_one_checkpoint(
            ckpt_path=ckpt_path,
            train_indices=train_indices,
            test_idx=test_idx,
        )

        score_col = os.path.basename(ckpt_path).replace(".pth", "")

        df_ckpt = df_ckpt.rename(
            columns={"score": score_col}
        )

        score_frames.append(
            df_ckpt[["train_idx", score_col]]
        )

        ckpt_score_col_names.append(score_col)

    merged = score_frames[0]

    for df in score_frames[1:]:
        merged = merged.merge(
            df,
            on="train_idx",
            how="inner",
        )

    merged[run_score_col] = merged[
        ckpt_score_col_names
    ].mean(axis=1)

    merged["path"] = merged["train_idx"].apply(
        lambda i: train_data.img_paths[int(i)]
    )

    merged["label"] = merged["train_idx"].apply(
        lambda i: int(train_data[int(i)][1])
    )

    merged = merged.sort_values(
        run_score_col,
        ascending=True,
    )

    merged.to_csv(run_score_path, index=False)

    print("saved:", run_score_path)

    return merged


def compute_or_load_tracin_scores(test_idx):
    required_run_cols = [
        f"tracin_run{i}_score"
        for i in range(NUM_REPEAT_RUNS)
    ]

    required_cols = ["train_idx", TRACIN_SCORE_COL] + required_run_cols

    if os.path.exists(TRACIN_SCORES_PATH):
        df = pd.read_csv(TRACIN_SCORES_PATH)

        if all(c in df.columns for c in required_cols):
            print("Reusing final averaged TracIn scores:", TRACIN_SCORES_PATH)
            return df

        print("Existing tracin_scores.csv does not match current averaged-TracIn design. Recomputing.")

    score_frames = []

    for run_idx in range(NUM_REPEAT_RUNS):
        df_run = compute_tracin_scores_for_baseline_run(
            test_idx=test_idx,
            run_idx=run_idx,
        )

        run_score_col = f"tracin_run{run_idx}_score"

        score_frames.append(
            df_run[["train_idx", run_score_col]]
        )

    merged = score_frames[0]

    for df in score_frames[1:]:
        merged = merged.merge(
            df,
            on="train_idx",
            how="inner",
        )

    merged[TRACIN_SCORE_COL] = merged[
        required_run_cols
    ].mean(axis=1)

    merged["path"] = merged["train_idx"].apply(
        lambda i: train_data.img_paths[int(i)]
    )

    merged["label"] = merged["train_idx"].apply(
        lambda i: int(train_data[int(i)][1])
    )

    merged = merged.sort_values(
        TRACIN_SCORE_COL,
        ascending=True,
    )

    merged.to_csv(TRACIN_SCORES_PATH, index=False)

    print("saved final averaged TracIn scores:", TRACIN_SCORES_PATH)

    return merged


# =========================================================
# Main experiment
# =========================================================
def main():
    config = {
        "experiment": "remove bottom 5 percent group leave-out validation, 5 runs, multi-target evaluation",
        "exp_dir": EXP_DIR,
        "baseline_epochs": BASELINE_EPOCHS,
        "removed_epochs": REMOVED_EPOCHS,
        "num_repeat_runs": NUM_REPEAT_RUNS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "tracin_last_n_per_baseline_run": TRACIN_LAST_N,
        "tracin_score_col": TRACIN_SCORE_COL,
        "tracin_design": (
            f"compute TracIn score for each of {NUM_REPEAT_RUNS} baseline runs using last "
            f"{TRACIN_LAST_N} checkpoints, then average run-level TracIn scores and remove bottom 5 percent"
        ),
        "tracin_k": TRACIN_K,
        "remove_percent": REMOVE_PERCENT,
        "train_last_layer_only": TRAIN_LAST_LAYER_ONLY,
        "train_size": train_len,
        "val_size": val_len,
        "test_size": test_len,
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

    print("saved:", CONFIG_PATH)

    for run_idx in range(NUM_REPEAT_RUNS):
        print("=" * 80)
        print(f"Baseline run {run_idx + 1}/{NUM_REPEAT_RUNS}")

        model, _ = run_training_condition(
            condition="baseline",
            run_idx=run_idx,
            train_dataset=train_data,
            epochs=BASELINE_EPOCHS,
            save_ref_ckpts=True,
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

        row = {
            "condition": "baseline",
            "run_idx": run_idx,
            "seed": run_idx,
            "epochs": BASELINE_EPOCHS,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        }

        save_or_update_run_result(
            BASELINE_RUNS_PATH,
            row,
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ref_model_path = os.path.join(
        CKPT_DIR,
        "baseline_run0_final.pth",
    )

    ref_model = load_final_model(ref_model_path)

    df_wrong = get_misclassified_samples(ref_model)
    df_wrong.to_csv(MISCLF_PATH, index=False)

    print("Number of misclassified test samples:", len(df_wrong))
    print("saved:", MISCLF_PATH)

    target_indices = choose_multi_analysis_test_indices(
        ref_model,
        num_per_class=1,
    )

    # Primary target is used for TracIn scoring and removal.
    # All selected target_indices are used for multi-target evaluation.
    test_idx = int(target_indices[0])
    y_true = int(test_data[test_idx][1])

    target_result_rows = []

    baseline_df = pd.read_csv(BASELINE_RUNS_PATH)

    for run_idx in range(NUM_REPEAT_RUNS):
        model_path = os.path.join(
            CKPT_DIR,
            f"baseline_run{run_idx}_final.pth",
        )

        model = load_final_model(model_path)

        # Keep the original single-target columns for compatibility.
        # These columns refer to the primary target used for TracIn removal.
        target_loss, target_pred = single_test_loss_and_pred(
            model,
            test_idx,
        )

        baseline_df.loc[
            baseline_df["run_idx"] == run_idx,
            "target_test_idx",
        ] = test_idx

        baseline_df.loc[
            baseline_df["run_idx"] == run_idx,
            "target_y_true",
        ] = y_true

        baseline_df.loc[
            baseline_df["run_idx"] == run_idx,
            "target_y_pred",
        ] = target_pred

        baseline_df.loc[
            baseline_df["run_idx"] == run_idx,
            "target_loss",
        ] = target_loss

        # New multi-target evaluation.
        target_result_rows.extend(
            evaluate_target_samples(
                model=model,
                target_indices=target_indices,
                condition="baseline",
                run_idx=run_idx,
                seed=run_idx,
            )
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    baseline_df.to_csv(BASELINE_RUNS_PATH, index=False)

    print("updated:", BASELINE_RUNS_PATH)

    df_scores = compute_or_load_tracin_scores(test_idx=test_idx)

    if TRACIN_SCORE_COL not in df_scores.columns:
        raise RuntimeError(
            f"Missing {TRACIN_SCORE_COL} in TracIn score file."
        )

    n_remove = max(
        1,
        int(len(df_scores) * REMOVE_PERCENT),
    )

    df_bottom = (
        df_scores
        .sort_values(TRACIN_SCORE_COL, ascending=True)
        .head(n_remove)
        .copy()
    )

    df_bottom.to_csv(BOTTOM5_PATH, index=False)

    print("Official removal column:", TRACIN_SCORE_COL)
    print(f"TracIn design: average scores from all {NUM_REPEAT_RUNS} baseline runs")
    print("Num scored for TracIn:", len(df_scores))
    print("Num removed bottom samples:", len(df_bottom))
    print("saved:", BOTTOM5_PATH)

    remove_indices = (
        df_bottom["train_idx"]
        .astype(int)
        .tolist()
    )

    removed_train_data = LeaveGroupOutDataset(
        train_data,
        exclude_indices=remove_indices,
    )

    print("original train size:", len(train_data))
    print("removed train size:", len(removed_train_data))

    for run_idx in range(NUM_REPEAT_RUNS):
        print("=" * 80)
        print(f"Remove-bottom5 run {run_idx + 1}/{NUM_REPEAT_RUNS}")

        model, _ = run_training_condition(
            condition="remove_bottom5",
            run_idx=run_idx,
            train_dataset=removed_train_data,
            epochs=REMOVED_EPOCHS,
            save_ref_ckpts=False,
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

        target_loss, target_pred = single_test_loss_and_pred(
            model,
            test_idx,
        )

        # New multi-target evaluation.
        target_result_rows.extend(
            evaluate_target_samples(
                model=model,
                target_indices=target_indices,
                condition="remove_bottom5",
                run_idx=run_idx,
                seed=run_idx,
            )
        )

        row = {
            "condition": "remove_bottom5",
            "run_idx": run_idx,
            "seed": run_idx,
            "epochs": REMOVED_EPOCHS,
            "num_removed": len(remove_indices),
            "remove_percent": REMOVE_PERCENT,
            "tracin_score_col": TRACIN_SCORE_COL,
            "tracin_design": f"averaged across {NUM_REPEAT_RUNS} baseline runs",
            "val_loss": val_loss,
            "val_acc": val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "target_test_idx": test_idx,
            "target_y_true": y_true,
            "target_y_pred": target_pred,
            "target_loss": target_loss,
        }

        save_or_update_run_result(
            REMOVED_RUNS_PATH,
            row,
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    target_results_df = pd.DataFrame(target_result_rows)
    target_results_df.to_csv(TARGET_RESULTS_PATH, index=False)

    print("saved:", TARGET_RESULTS_PATH)

    baseline_df = pd.read_csv(BASELINE_RUNS_PATH)
    removed_df = pd.read_csv(REMOVED_RUNS_PATH)

    combined_df = pd.concat(
        [baseline_df, removed_df],
        ignore_index=True,
    )

    combined_df.to_csv(COMBINED_RESULTS_PATH, index=False)

    print("saved:", COMBINED_RESULTS_PATH)

    baseline_curve_paths = [
        os.path.join(CURVE_DIR, f"baseline_run{i}_curve.csv")
        for i in range(NUM_REPEAT_RUNS)
    ]

    removed_curve_paths = [
        os.path.join(CURVE_DIR, f"remove_bottom5_run{i}_curve.csv")
        for i in range(NUM_REPEAT_RUNS)
    ]

    plot_aggregate_curves(
        baseline_curve_paths,
        os.path.join(CURVE_DIR, "baseline_loss_curves_all_runs.png"),
        "Baseline Training / Validation Loss Curves",
    )

    plot_aggregate_curves(
        removed_curve_paths,
        os.path.join(CURVE_DIR, "remove_bottom5_loss_curves_all_runs.png"),
        "Remove Bottom 5% Training / Validation Loss Curves",
    )

    plot_metric_bars(
        combined_df,
        "target_loss",
        os.path.join(PLOT_DIR, "bar_primary_target_loss.png"),
        "Primary target test loss",
    )

    plot_metric_bars(
        combined_df,
        "val_loss",
        os.path.join(PLOT_DIR, "bar_val_loss.png"),
        "Validation loss",
    )

    plot_metric_bars(
        combined_df,
        "test_loss",
        os.path.join(PLOT_DIR, "bar_test_loss.png"),
        "Test loss",
    )

    plot_metric_bars(
        combined_df,
        "test_acc",
        os.path.join(PLOT_DIR, "bar_test_acc.png"),
        "Test accuracy",
    )

    summary_rows = []

    for condition in ["baseline", "remove_bottom5"]:
        sub = combined_df[
            combined_df["condition"] == condition
        ]

        summary_rows.append(
            {
                "condition": condition,
                "num_runs": len(sub),
                "primary_target_loss_mean": sub["target_loss"].mean(),
                "primary_target_loss_std": sub["target_loss"].std(ddof=0),
                "val_loss_mean": sub["val_loss"].mean(),
                "val_loss_std": sub["val_loss"].std(ddof=0),
                "test_loss_mean": sub["test_loss"].mean(),
                "test_loss_std": sub["test_loss"].std(ddof=0),
                "test_acc_mean": sub["test_acc"].mean(),
                "test_acc_std": sub["test_acc"].std(ddof=0),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    if os.path.exists(TARGET_RESULTS_PATH):
        target_results_df = pd.read_csv(TARGET_RESULTS_PATH)

        target_summary_rows = []

        for condition in ["baseline", "remove_bottom5"]:
            sub_t = target_results_df[
                target_results_df["condition"] == condition
            ].copy()

            target_summary_rows.append(
                {
                    "condition": condition,
                    "target_loss_mean_all_targets": sub_t["target_loss"].mean(),
                    "target_loss_std_all_targets": sub_t["target_loss"].std(ddof=0),
                    "target_acc_on_targets": sub_t["target_correct"].mean(),
                    "num_target_evals": len(sub_t),
                    "num_unique_targets": sub_t["target_test_idx"].nunique(),
                }
            )

        target_summary_df = pd.DataFrame(target_summary_rows)

        summary_df = summary_df.merge(
            target_summary_df,
            on="condition",
            how="left",
        )

    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)

    print("saved:", SUMMARY_CSV_PATH)

    with open(SUMMARY_TXT_PATH, "w") as f:
        f.write("Experiment: remove bottom 5% group leave-out validation, 5 runs, multi-target evaluation\n")
        f.write(f"EXP_DIR: {EXP_DIR}\n")
        f.write(f"baseline_epochs: {BASELINE_EPOCHS}\n")
        f.write(f"removed_epochs: {REMOVED_EPOCHS}\n")
        f.write(f"num_repeat_runs: {NUM_REPEAT_RUNS}\n")
        f.write(f"tracin_last_n_per_baseline_run: {TRACIN_LAST_N}\n")
        f.write(f"tracin_design: compute TracIn scores from all {NUM_REPEAT_RUNS} baseline runs, then average\n")
        f.write(f"tracin_score_col: {TRACIN_SCORE_COL}\n")
        f.write(f"tracin_k: {TRACIN_K}\n")
        f.write(f"remove_percent: {REMOVE_PERCENT}\n")
        f.write(f"num_scored_for_tracin: {len(df_scores)}\n")
        f.write(f"num_removed: {len(remove_indices)}\n")
        f.write(f"primary_target_test_idx_for_tracin: {test_idx}\n")
        f.write(f"primary_target_y_true: {y_true}\n")
        f.write(f"num_target_samples: {len(target_indices)}\n")
        f.write(f"target_selection_path: {TARGET_SELECTION_PATH}\n")
        f.write(f"target_results_path: {TARGET_RESULTS_PATH}\n")
        f.write("\nSummary by condition:\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\nRaw results:\n")
        f.write(combined_df.to_string(index=False))
        f.write("\n")

        if os.path.exists(TARGET_SELECTION_PATH):
            f.write("\n\nSelected target samples:\n")
            f.write(pd.read_csv(TARGET_SELECTION_PATH).to_string(index=False))
            f.write("\n")

        if os.path.exists(TARGET_RESULTS_PATH):
            f.write("\n\nMulti-target raw results:\n")
            f.write(pd.read_csv(TARGET_RESULTS_PATH).to_string(index=False))
            f.write("\n")

    print("saved:", SUMMARY_TXT_PATH)
    print("All done.")


if __name__ == "__main__":
    main()