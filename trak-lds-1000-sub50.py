# -*- coding: utf-8 -*-
"""
TRAK + LDS 8-target subset leave-out validation on OCT2017.

This script is adapted from adam_loo_r20_fulltest and keeps the existing:
- OCT2017 dataset pipeline
- ResNet18 model
- Adam optimizer
- target sample selection
- training/evaluation helpers
- projected last-layer TRAK attribution

Experiment:
    New 8-target TRAK + LDS subset leave-out validation.

    Generate:
    - 100 random subsets
    - each subset contains 50 training samples
    - retrain LDS models with fixed seed 0

Prediction:
    predicted_score(S) =
        sum_{i in S} mean_target_attribution_score_i

Observed effect:
    observed_effect(S) =
        mean_j[target_loss_j(remove S) - target_loss_j(baseline)]

Recommended Delta workflow:
    # 1. Select 8 targets and compute their averaged TRAK attribution.
    RUN_MODE=prepare python trak-lds-1000-sub50.py

    # 2. Retrain the 100 LDS subset leave-out models.
    RUN_MODE=lds python trak-lds-1000-sub50.py

    # 3. Merge the new LDS outputs and compute correlation.
    RUN_MODE=merge python trak-lds-1000-sub50.py

Projected last-layer TRAK score at each checkpoint:
    score_i = z_target^T (Z^T Z + ridge I)^(-1) z_i

The final score is averaged across epochs 6, 8, and 10.
"""

import os
import json
import time
import random
import shutil
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torchvision import models
from torchvision.io import read_image
from torch.utils.data import Dataset, DataLoader
from torch.func import functional_call, grad, vmap

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except Exception:
    stats = None
    SCIPY_AVAILABLE = False


# =========================================================
# Config
# =========================================================

ROOT_DIR = "/projects/bgjy/zyu24/Resnet18"

# Important: no space before /train, /val, or /test.
TRAIN_PATH = os.path.join(
    ROOT_DIR,
    "OCT2017_subset1000",
    "train"
)
VAL_PATH = os.path.join(
    ROOT_DIR,
    "OCT2017",
    "val"
)
TEST_PATH = os.path.join(
    ROOT_DIR,
    "OCT2017",
    "test"
)

SOURCE_EXP_DIR = os.path.join(
    ROOT_DIR,
    "results",
    "baseline_subset1000"
)
EXP_DIR = os.path.join(
    ROOT_DIR,
    "results",
    "trak_lds_1000_subset50",
)

CHECKPOINT_DIR = os.path.join(EXP_DIR, "checkpoints")
BASELINE_CKPT_DIR = os.path.join(CHECKPOINT_DIR, "baseline")
LDS_CKPT_DIR = os.path.join(
    EXP_DIR, "checkpoints", "lds"
)

ATTRIBUTION_DIR = os.path.join(EXP_DIR, "attribution")
TEMP_TRAK_CKPT_DIR = os.path.join(
    EXP_DIR,
    "reference_checkpoints",
)
SOURCE_TEMP_TRAK_CKPT_DIR = os.path.join(
    SOURCE_EXP_DIR,
    "attribution",
    "_temporary_reference_ckpts",
)

SUBSET_DIR = os.path.join(EXP_DIR, "subsets")
BASELINE_DIR = os.path.join(
    ROOT_DIR,
    "results",
    "baseline_subset1000"
)
PARTIAL_DIR = os.path.join(EXP_DIR, "partials")
LDS_PARTIAL_DIR = os.path.join(PARTIAL_DIR, "lds")
RESULT_DIR = os.path.join(EXP_DIR, "results")
SUMMARY_DIR = os.path.join(EXP_DIR, "summary")
PLOT_DIR = os.path.join(EXP_DIR, "plots")

for directory in [
    EXP_DIR,
    CHECKPOINT_DIR,
    BASELINE_CKPT_DIR,
    LDS_CKPT_DIR,
    ATTRIBUTION_DIR,
    TEMP_TRAK_CKPT_DIR,
    SUBSET_DIR,
    LDS_PARTIAL_DIR,
    RESULT_DIR,
    SUMMARY_DIR,
    PLOT_DIR,
]:
    os.makedirs(directory, exist_ok=True)

NUM_CLASSES = 4
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
TEST_BATCH_SIZE = int(os.environ.get("TEST_BATCH_SIZE", 64))
LR = float(os.environ.get("LR", 0.001))

NUM_SUBSETS = int(os.environ.get("NUM_SUBSETS", 100))
SUBSET_SIZE = int(os.environ.get("SUBSET_SIZE", 50))
SUBSET_SEED = int(os.environ.get("SUBSET_SEED", 0))

BASELINE_REPEAT_RUNS = 1
LDS_REPEAT_RUNS = 1
BASELINE_EPOCHS = int(os.environ.get("BASELINE_EPOCHS", 10))
LDS_EPOCHS = int(os.environ.get("LDS_EPOCHS", 10))

TRAIN_LAST_LAYER_ONLY = os.environ.get("TRAIN_LAST_LAYER_ONLY", "0") == "1"
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 2))
PIN_MEMORY = torch.cuda.is_available()

# TRAK configuration. The full training set is always scored because LDS may
# sample any training example. FC gradients have 4 * 512 + 4 = 2052 entries.
PROJECTION_DIM = int(os.environ.get("PROJECTION_DIM", 1024))
PROJECTION_SEED = int(os.environ.get("PROJECTION_SEED", 42))
TRAK_RIDGE = float(os.environ.get("TRAK_RIDGE", 1e-6))
TRAK_GRAD_BATCH_SIZE = int(
    os.environ.get("TRAK_GRAD_BATCH_SIZE", 256)
)
TRAK_CHECKPOINT_EPOCHS = [6, 8, 10]
KEEP_TRAK_CHECKPOINTS = (
    os.environ.get("KEEP_TRAK_CHECKPOINTS", "0") == "1"
)

RUN_MODE = os.environ.get("RUN_MODE", "all").lower()
SUBSET_START = int(os.environ.get("SUBSET_START", 0))
SUBSET_END_ENV = os.environ.get("SUBSET_END")
SUBSET_END = (
    NUM_SUBSETS if SUBSET_END_ENV is None else int(SUBSET_END_ENV)
)

BASELINE_SEED = int(os.environ.get("BASELINE_SEED", 0))
LDS_SEED = int(os.environ.get("LDS_SEED", 0))

# Artifacts.
CONFIG_PATH = os.path.join(EXP_DIR, "config.json")
BASELINE_MODEL_PATH = os.path.join(
    ROOT_DIR,
    "results",
    "baseline_subset1000",
    "baseline_final.pt"
)
BASELINE_PER_TEST_PATH = os.path.join(
    BASELINE_DIR, "test_loss.csv"
)
BASELINE_HISTORY_PATH = os.path.join(
    BASELINE_DIR, "baseline_training_history.csv"
)

TARGET_INFO_PATH = os.path.join(ATTRIBUTION_DIR, "target_info.json")
CORRECT_CANDIDATES_PATH = os.path.join(
    ATTRIBUTION_DIR, "correct_test_candidates.csv"
)
TRAK_SCORES_PATH = os.path.join(
    ATTRIBUTION_DIR, "trak_scores.csv"
)

LDS_SUBSETS_JSON_PATH = os.path.join(
    SUBSET_DIR, "lds_subsets.json"
)
LDS_SUBSETS_CSV_PATH = os.path.join(
    SUBSET_DIR, "lds_subsets.csv"
)

LDS_EFFECTS_PATH = os.path.join(
    RESULT_DIR, "lds_effects.csv"
)
SUMMARY_PATH = os.path.join(
    SUMMARY_DIR, "summary_metrics.txt"
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("RUN_MODE:", RUN_MODE)
print("device:", device)
print("EXP_DIR:", EXP_DIR)
print("SUBSET_START/SUBSET_END:", SUBSET_START, SUBSET_END)


# =========================================================
# Reproducibility and dataset
# =========================================================

def set_all_seeds(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CustomImageDataset(Dataset):
    def __init__(
        self,
        ds_path: str,
        transforms=None,
        target_transform=None,
    ):
        self.ds_path = ds_path
        self.transforms = transforms
        self.target_transform = target_transform

        self.label_map = {
            "CNV": 0,
            "DME": 1,
            "DRUSEN": 2,
            "NORMAL": 3,
        }
        self.inv_label_map = {
            value: key for key, value in self.label_map.items()
        }

        self.img_paths: List[str] = []

        if not os.path.isdir(ds_path):
            raise FileNotFoundError(
                f"Dataset directory does not exist: {ds_path}"
            )

        for label_name in sorted(os.listdir(ds_path)):
            cls_dir = os.path.join(ds_path, label_name)

            if (
                not os.path.isdir(cls_dir)
                or label_name not in self.label_map
            ):
                continue

            for filename in sorted(os.listdir(cls_dir)):
                if filename.lower().endswith((".jpeg", ".jpg", ".png")):
                    self.img_paths.append(
                        os.path.join(cls_dir, filename)
                    )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        image = read_image(img_path)
        label_name = os.path.basename(os.path.dirname(img_path))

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


def select_random_targets(
    test_dataset,
    num_per_class=2,
    seed=42
):
    random.seed(seed)

    class_to_indices = {
        0: [],
        1: [],
        2: [],
        3: []
    }

    for idx, path in enumerate(test_dataset.img_paths):

        cls = os.path.basename(
            os.path.dirname(path)
        )

        label = test_dataset.label_map[cls]

        class_to_indices[label].append(idx)

    selected = []

    for cls in sorted(class_to_indices.keys()):

        chosen = random.sample(
            class_to_indices[cls],
            num_per_class
        )

        selected.extend(chosen)

    return sorted(selected)


class LeaveSubsetOutDataset(Dataset):
    """
    Dataset view containing every training sample except exclude_indices.
    """

    def __init__(
        self,
        base_dataset: CustomImageDataset,
        exclude_indices: Sequence[int],
    ):
        self.base = base_dataset

        exclude_set = {int(i) for i in exclude_indices}

        invalid = [
            i
            for i in exclude_set
            if i < 0 or i >= len(base_dataset)
        ]
        if invalid:
            raise IndexError(
                f"Invalid excluded training indices: {invalid[:10]}"
            )

        self.exclude_indices = sorted(exclude_set)
        self.indices = [
            i
            for i in range(len(base_dataset))
            if i not in exclude_set
        ]
        self.img_paths = [
            base_dataset.img_paths[i] for i in self.indices
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base[self.indices[idx]]


train_data = CustomImageDataset(TRAIN_PATH)
val_data = CustomImageDataset(VAL_PATH)
test_data = CustomImageDataset(TEST_PATH)

train_len = len(train_data)
val_len = len(val_data)
test_len = len(test_data)

print("train/val/test sizes:", train_len, val_len, test_len)

if SUBSET_SIZE > train_len:
    raise ValueError(
        f"SUBSET_SIZE={SUBSET_SIZE} exceeds train size={train_len}."
    )

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
)

test_loader = DataLoader(
    test_data,
    batch_size=TEST_BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
)

criterion = nn.CrossEntropyLoss(reduction="mean")
criterion_none = nn.CrossEntropyLoss(reduction="none")


# =========================================================
# Model and training helpers
# =========================================================

def make_fresh_model(
    num_classes: int = NUM_CLASSES,
    train_last_layer_only: bool = TRAIN_LAST_LAYER_ONLY,
):
    # weights="DEFAULT" is the modern equivalent of pretrained=True.
    try:
        model = models.resnet18(weights="DEFAULT")
    except Exception:
        model = models.resnet18(pretrained=True)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    if train_last_layer_only:
        for name, parameter in model.named_parameters():
            if not name.startswith("fc."):
                parameter.requires_grad = False

    return model.to(device)


def evaluate_set_loss_acc(
    model,
    loader,
    total_len: int,
) -> Tuple[float, float]:
    model.eval()

    running_loss = 0.0
    running_correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y)
            predictions = logits.argmax(dim=1)

            running_loss += loss.item() * x.size(0)
            running_correct += (predictions == y).sum().item()

    denominator = max(total_len, 1)

    return (
        float(running_loss / denominator),
        float(running_correct / denominator),
    )


def evaluate_per_test_loss(model) -> pd.DataFrame:
    model.eval()

    rows = []
    offset = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            losses = criterion_none(logits, y).detach().cpu().numpy()
            predictions = logits.argmax(dim=1).detach().cpu().numpy()
            labels = y.detach().cpu().numpy()

            for batch_position in range(x.size(0)):
                test_idx = offset + batch_position

                rows.append({
                    "test_idx": int(test_idx),
                    "test_path": test_data.img_paths[test_idx],
                    "y_true": int(labels[batch_position]),
                    "y_pred": int(predictions[batch_position]),
                    "correct": bool(
                        predictions[batch_position]
                        == labels[batch_position]
                    ),
                    "loss": float(losses[batch_position]),
                })

            offset += x.size(0)

    return pd.DataFrame(rows)


def train_model_simple(
    model,
    train_loader,
    epochs: int,
    lr: float,
    temporary_ckpt_prefix: str = None,
    checkpoint_epochs: Sequence[int] = (),
):
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")

        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            predictions = logits.argmax(dim=1)

            running_loss += loss.item() * x.size(0)
            running_correct += (predictions == y).sum().item()
            total += x.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = running_correct / max(total, 1)

        val_loss, val_acc = evaluate_set_loss_acc(
            model,
            val_loader,
            val_len,
        )

        history["epoch"].append(int(epoch))
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))

        print(
            f"train loss: {train_loss:.6f} "
            f"acc: {train_acc:.6f} | "
            f"val loss: {val_loss:.6f} "
            f"acc: {val_acc:.6f}"
        )

        if (
            temporary_ckpt_prefix is not None
            and epoch in checkpoint_epochs
        ):
            checkpoint_path = os.path.join(
                TEMP_TRAK_CKPT_DIR,
                f"{temporary_ckpt_prefix}_epoch{epoch:02d}.pt",
            )

            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
            }, checkpoint_path)

            print("saved temporary TRAK checkpoint:", checkpoint_path)

    print(
        "training time min:",
        (time.time() - start_time) / 60.0,
    )

    return model, history


def save_dataframe_atomic(
    dataframe: pd.DataFrame,
    output_path: str,
) -> None:
    temporary_path = output_path + ".tmp"
    dataframe.to_csv(temporary_path, index=False)
    os.replace(temporary_path, output_path)
    print("saved:", output_path)


# =========================================================
# Baseline and target selection
# =========================================================

def temporary_reference_ckpt_paths() -> List[str]:
    paths = []

    for epoch in TRAK_CHECKPOINT_EPOCHS:
        filename = f"reference_baseline_epoch{epoch:02d}.pt"
        source_path = os.path.join(
            SOURCE_TEMP_TRAK_CKPT_DIR,
            filename,
        )
        new_path = os.path.join(TEMP_TRAK_CKPT_DIR, filename)

        if os.path.exists(source_path):
            paths.append(source_path)
        elif os.path.exists(new_path):
            paths.append(new_path)

    return paths


def ensure_source_artifacts_exist() -> None:
    """Verify that the reused baseline artifacts exist."""
    required_paths = [
        BASELINE_MODEL_PATH,
        BASELINE_PER_TEST_PATH,
    ]

    missing_paths = [
        path for path in required_paths
        if not os.path.exists(path)
    ]

    if missing_paths:
        raise FileNotFoundError(
            "\n".join(missing_paths)
        )


def ensure_reference_checkpoints() -> None:
    """
    Reuse source epoch 6/8/10 checkpoints when available.

    If an earlier prepare run deleted them, regenerate one deterministic
    baseline trajectory. LDS subset retraining remains a separate run mode.
    """
    if (
        len(temporary_reference_ckpt_paths())
        == len(TRAK_CHECKPOINT_EPOCHS)
    ):
        print("Reusing TRAK reference checkpoints.")
        return

    print(
        "TRAK epoch 6/8/10 checkpoints are missing. "
        "Regenerating one baseline trajectory only."
    )
    set_all_seeds(BASELINE_SEED)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    model = make_fresh_model()
    train_model_simple(
        model=model,
        train_loader=train_loader,
        epochs=BASELINE_EPOCHS,
        lr=LR,
        temporary_ckpt_prefix="reference_baseline",
        checkpoint_epochs=TRAK_CHECKPOINT_EPOCHS,
    )
    del model

    if (
        len(temporary_reference_ckpt_paths())
        != len(TRAK_CHECKPOINT_EPOCHS)
    ):
        raise RuntimeError(
            "Failed to regenerate all TRAK reference checkpoints."
        )


def load_baseline_model():
    if not os.path.exists(BASELINE_MODEL_PATH):
        raise FileNotFoundError(
            "Missing baseline_final.pt. Run RUN_MODE=prepare first."
        )

    model = make_fresh_model()
    state = torch.load(BASELINE_MODEL_PATH, map_location=device)

    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)

    model.to(device)
    model.eval()

    return model


def train_single_baseline_if_needed():
    """
    Train exactly one baseline.

    This same baseline is used for:
    - analysis target selection
    - TRAK reference checkpoints
    - baseline full-test loss
    - all LDS effect calculations
    """
    final_exists = os.path.exists(BASELINE_MODEL_PATH)
    per_test_exists = os.path.exists(BASELINE_PER_TEST_PATH)
    temporary_ckpts_exist = (
        len(temporary_reference_ckpt_paths())
        == len(TRAK_CHECKPOINT_EPOCHS)
    )
    attribution_exists = os.path.exists(TRAK_SCORES_PATH)

    # If attribution already exists, temporary checkpoints are no longer needed.
    can_reuse = (
        final_exists
        and per_test_exists
        and (temporary_ckpts_exist or attribution_exists)
    )

    if can_reuse:
        print("Reusing the existing single baseline run.")
        return load_baseline_model()

    print("Training the single shared baseline run.")
    set_all_seeds(BASELINE_SEED)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    model = make_fresh_model()

    model, history = train_model_simple(
        model=model,
        train_loader=train_loader,
        epochs=BASELINE_EPOCHS,
        lr=LR,
        temporary_ckpt_prefix="reference_baseline",
        checkpoint_epochs=TRAK_CHECKPOINT_EPOCHS,
    )

    torch.save({
        "seed": BASELINE_SEED,
        "epoch": BASELINE_EPOCHS,
        "model_state": model.state_dict(),
    }, BASELINE_MODEL_PATH)

    print("saved:", BASELINE_MODEL_PATH)

    history_df = pd.DataFrame(history)
    save_dataframe_atomic(history_df, BASELINE_HISTORY_PATH)

    baseline_per_test = evaluate_per_test_loss(model)
    baseline_per_test.insert(0, "seed", BASELINE_SEED)
    baseline_per_test["set_loss"] = baseline_per_test["loss"].mean()
    baseline_per_test["set_acc"] = baseline_per_test["correct"].mean()

    save_dataframe_atomic(
        baseline_per_test,
        BASELINE_PER_TEST_PATH,
    )

    return model


def ensure_baseline_outputs():
    """
    Baseline mode does not create an additional run.

    If prepare already produced baseline_final.pt and the baseline loss file,
    this function only verifies and reports them.
    """
    model = train_single_baseline_if_needed()

    if not os.path.exists(BASELINE_PER_TEST_PATH):
        baseline_per_test = evaluate_per_test_loss(model)
        baseline_per_test.insert(0, "seed", BASELINE_SEED)
        baseline_per_test["set_loss"] = baseline_per_test["loss"].mean()
        baseline_per_test["set_acc"] = baseline_per_test["correct"].mean()

        save_dataframe_atomic(
            baseline_per_test,
            BASELINE_PER_TEST_PATH,
        )

    baseline_df = pd.read_csv(BASELINE_PER_TEST_PATH)

    print(
        "single baseline full-test loss:",
        float(baseline_df["loss"].mean()),
    )
    print(
        "single baseline full-test accuracy:",
        float(baseline_df["correct"].mean()),
    )


def choose_analysis_targets(model) -> List[Dict]:
    """Choose fixed random targets: two samples per OCT class."""
    selected_indices = select_random_targets(
        test_data,
        num_per_class=2,
        seed=42
    )

    selected_targets = []

    for idx in selected_indices:
        path = test_data.img_paths[idx]
        cls = os.path.basename(os.path.dirname(path))
        label = test_data.label_map[cls]

        selected_targets.append({
            "idx": int(idx),
            "path": path,
            "class": cls,
            "y_true": int(label),
            "target_rank_source": "random_class_balanced_seed42"
        })

    with open(TARGET_INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(selected_targets, file, indent=2, ensure_ascii=False)

    print("selected targets:", len(selected_targets))
    for target in selected_targets:
        print(target)

    return selected_targets


# =========================================================
# TRAK attribution
# =========================================================

def load_ckpt_into_model(checkpoint_path: str, model_obj):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model_obj.load_state_dict(checkpoint["model_state"])
    model_obj.to(device)
    model_obj.eval()

    return int(checkpoint.get("epoch", -1))


def log_odds_loss(logits, labels):
    """Negative target-class log odds used for TRAK gradients."""
    probs = torch.softmax(logits, dim=1)
    idx = torch.arange(labels.shape[0], device=labels.device)
    target_prob = probs[idx, labels]
    eps = 1e-8
    return -torch.log(
        target_prob / (1.0 - target_prob + eps) + eps
    ).mean()


def extract_fc_inputs(model_obj, images: torch.Tensor) -> torch.Tensor:
    """Run the ResNet trunk once and capture the batch entering model.fc."""
    captured = {}

    def capture_hook(_module, inputs):
        captured["features"] = inputs[0].detach()

    handle = model_obj.fc.register_forward_pre_hook(capture_hook)
    try:
        with torch.no_grad():
            model_obj(images)
    finally:
        handle.remove()

    return captured["features"]


def projected_per_sample_fc_gradients(
    model_obj,
    fc_inputs: torch.Tensor,
    labels: torch.Tensor,
    projection: torch.Tensor,
) -> torch.Tensor:
    """Use torch.func to compute and project one FC gradient per sample."""
    parameters = dict(model_obj.fc.named_parameters())
    buffers = dict(model_obj.fc.named_buffers())

    def single_sample_loss(params, layer_buffers, features, label):
        logits = functional_call(
            model_obj.fc,
            (params, layer_buffers),
            (features.unsqueeze(0),),
        )
        return log_odds_loss(logits, label.unsqueeze(0))

    per_sample_grad_fn = vmap(
        grad(single_sample_loss),
        in_dims=(None, None, 0, 0),
    )
    gradient_dict = per_sample_grad_fn(
        parameters,
        buffers,
        fc_inputs,
        labels,
    )

    batch_size = labels.shape[0]
    gradient_matrix = torch.cat([
        gradient_dict[name].reshape(batch_size, -1)
        for name, _parameter in model_obj.fc.named_parameters()
    ], dim=1)

    return gradient_matrix @ projection.T


def make_projection(input_dim: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(PROJECTION_SEED)
    projection = torch.randn(
        PROJECTION_DIM,
        input_dim,
        generator=generator,
        dtype=torch.float32,
    )
    projection /= np.sqrt(PROJECTION_DIM)
    return projection.to(device)


def score_checkpoint_with_trak(
    model_obj,
    target_indices: Sequence[int],
    projection: torch.Tensor,
) -> np.ndarray:
    """Compute mean 8-target TRAK scores for one checkpoint."""
    num_train = len(train_data)
    projected_train = torch.empty(
        (num_train, PROJECTION_DIM),
        dtype=torch.float32,
        device="cpu",
    )
    attribution_loader = DataLoader(
        train_data,
        batch_size=TRAK_GRAD_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    offset = 0

    for batch_idx, (images, labels) in enumerate(attribution_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        fc_inputs = extract_fc_inputs(model_obj, images)
        projected_batch = projected_per_sample_fc_gradients(
            model_obj,
            fc_inputs,
            labels,
            projection,
        ).detach().float().cpu()

        next_offset = offset + images.shape[0]
        projected_train[offset:next_offset] = projected_batch
        offset = next_offset

        if (batch_idx + 1) % 10 == 0 or offset == num_train:
            print(f"TRAK gradients: {offset}/{num_train}")

    target_examples = [
        test_data[int(test_idx)]
        for test_idx in target_indices
    ]
    target_images = torch.stack([
        example[0] for example in target_examples
    ]).to(device)
    target_labels = torch.tensor(
        [int(example[1]) for example in target_examples],
        device=device,
    )
    target_fc_inputs = extract_fc_inputs(model_obj, target_images)
    target_z = projected_per_sample_fc_gradients(
        model_obj,
        target_fc_inputs,
        target_labels,
        projection,
    ).detach().double().cpu()

    # BLAS matrix multiplication is far faster than accumulating 83k outer
    # products in Python. Convert the small 1024 x 1024 kernel for the solve.
    kernel = (projected_train.T @ projected_train).double()
    kernel.diagonal().add_(TRAK_RIDGE)
    # Each column is K^(-1) z_target. This computes all 8 targets
    # together while reusing the same projected training matrix and kernel.
    corrected_targets = torch.linalg.solve(
        kernel,
        target_z.T,
    ).float()
    scores_by_target = projected_train @ corrected_targets
    mean_scores = scores_by_target.mean(dim=1)
    return mean_scores.numpy()


def compute_or_load_scores_for_targets(
    targets: Sequence[Dict],
) -> pd.DataFrame:
    if os.path.exists(TRAK_SCORES_PATH):
        print("Reusing:", TRAK_SCORES_PATH)
        return pd.read_csv(TRAK_SCORES_PATH)

    all_checkpoints = temporary_reference_ckpt_paths()

    if len(all_checkpoints) != len(TRAK_CHECKPOINT_EPOCHS):
        missing_epochs = [
            epoch
            for epoch in TRAK_CHECKPOINT_EPOCHS
            if not os.path.exists(os.path.join(
                TEMP_TRAK_CKPT_DIR,
                f"reference_baseline_epoch{epoch:02d}.pt",
            ))
        ]
        raise RuntimeError(
            "The required TRAK checkpoints are incomplete. "
            f"Missing epochs: {missing_epochs}. Delete incomplete "
            "baseline artifacts and rerun prepare."
        )

    print("Scoring full training set:", len(train_data))
    target_indices = [int(target["idx"]) for target in targets]

    if len(target_indices) != 8 or len(set(target_indices)) != 8:
        raise ValueError(
            "TRAK attribution requires exactly 8 distinct targets."
        )

    trak_model = make_fresh_model()
    fc_input_dim = sum(p.numel() for p in trak_model.fc.parameters())
    projection = make_projection(fc_input_dim)
    checkpoint_scores = []

    for checkpoint_path in all_checkpoints:
        epoch = load_ckpt_into_model(checkpoint_path, trak_model)
        print("Loaded TRAK checkpoint epoch:", epoch)
        scores = score_checkpoint_with_trak(
            trak_model,
            target_indices,
            projection,
        )
        checkpoint_scores.append(scores)

    final_scores = np.mean(np.stack(checkpoint_scores, axis=0), axis=0)
    score_df = pd.DataFrame({
        "train_idx": np.arange(len(train_data), dtype=int),
        "score": final_scores,
    })

    score_df["label"] = score_df["train_idx"].apply(
        lambda idx: int(train_data[int(idx)][1])
    )

    score_df["path"] = score_df["train_idx"].apply(
        lambda idx: train_data.img_paths[int(idx)]
    )

    score_df = (
        score_df
        .sort_values("train_idx")
        .reset_index(drop=True)
    )

    save_dataframe_atomic(
        score_df[["train_idx", "score", "label", "path"]],
        TRAK_SCORES_PATH,
    )

    return score_df[["train_idx", "score", "label", "path"]]


def cleanup_temporary_trak_checkpoints() -> None:
    if KEEP_TRAK_CHECKPOINTS:
        print(
            "Keeping temporary TRAK checkpoints:",
            TEMP_TRAK_CKPT_DIR,
        )
        return

    if os.path.isdir(TEMP_TRAK_CKPT_DIR):
        shutil.rmtree(TEMP_TRAK_CKPT_DIR)
        os.makedirs(TEMP_TRAK_CKPT_DIR, exist_ok=True)

        print("deleted temporary TRAK checkpoints")


# =========================================================
# LDS subset generation
# =========================================================

def generate_or_load_lds_subsets(
    scored_train_indices: Sequence[int],
) -> List[Dict]:
    if (
        os.path.exists(LDS_SUBSETS_JSON_PATH)
        and os.path.exists(LDS_SUBSETS_CSV_PATH)
    ):
        print("Reusing:", LDS_SUBSETS_JSON_PATH)

        with open(
            LDS_SUBSETS_JSON_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            subsets = json.load(file)

        return subsets

    score_pool = np.array(
        sorted({int(i) for i in scored_train_indices}),
        dtype=int,
    )

    if SUBSET_SIZE > len(score_pool):
        raise ValueError(
            f"SUBSET_SIZE={SUBSET_SIZE} exceeds the number of "
            f"scored training samples={len(score_pool)}."
        )

    rng = np.random.default_rng(SUBSET_SEED)
    subsets = []
    csv_rows = []

    for subset_id in range(NUM_SUBSETS):
        indices = (
            rng.choice(
                score_pool,
                size=SUBSET_SIZE,
                replace=False,
            )
            .astype(int)
            .tolist()
        )

        indices = sorted(indices)

        subset_record = {
            "subset_id": int(subset_id),
            "size": int(len(indices)),
            "indices": indices,
        }

        subsets.append(subset_record)

        csv_rows.append({
            "subset_id": int(subset_id),
            "size": int(len(indices)),
            "indices": ";".join(str(i) for i in indices),
        })

    with open(
        LDS_SUBSETS_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            subsets,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("saved:", LDS_SUBSETS_JSON_PATH)

    subset_df = pd.DataFrame(csv_rows)
    save_dataframe_atomic(
        subset_df,
        LDS_SUBSETS_CSV_PATH,
    )

    return subsets


def load_lds_subsets() -> List[Dict]:
    if not os.path.exists(LDS_SUBSETS_JSON_PATH):
        raise FileNotFoundError(
            "Missing lds_subsets.json. Run RUN_MODE=prepare first."
        )

    with open(
        LDS_SUBSETS_JSON_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        subsets = json.load(file)

    return subsets


# =========================================================
# Run modes
# =========================================================

def write_config() -> None:
    config = {
        "experiment": "TRAK + LDS 8-target subset validation",
        "exp_dir": EXP_DIR,
        "source_exp_dir": SOURCE_EXP_DIR,
        "reuse_source_baseline": True,
        "reuse_source_lds_subsets": False,
        "reuse_source_lds_partials": False,
        "run_mode": RUN_MODE,
        "baseline_epochs": BASELINE_EPOCHS,
        "lds_epochs": LDS_EPOCHS,
        "baseline_repeat_runs": BASELINE_REPEAT_RUNS,
        "lds_repeat_runs": LDS_REPEAT_RUNS,
        "num_subsets": NUM_SUBSETS,
        "subset_size": SUBSET_SIZE,
        "subset_seed": SUBSET_SEED,
        "batch_size": BATCH_SIZE,
        "test_batch_size": TEST_BATCH_SIZE,
        "lr": LR,
        "baseline_seed": BASELINE_SEED,
        "lds_seed": LDS_SEED,
        "lds_seed_rule": "fixed LDS_SEED for every subset",
        "score_formula": (
            "z_target^T (Z^T Z + ridge I)^(-1) z_train; "
            "mean across checkpoints"
        ),
        "predicted_subset_score": (
            "sum of mean 8-target TRAK scores in removed subset"
        ),
        "observed_effect": (
            "mean across 8 targets of "
            "(subset target loss - baseline target loss)"
        ),
        "target_selection": (
            "random class-balanced samples, 2 from each class, seed=42"
        ),
        "num_targets": 8,
        "targets_per_class": 2,
        "projection_dim": PROJECTION_DIM,
        "projection_seed": PROJECTION_SEED,
        "trak_ridge": TRAK_RIDGE,
        "trak_grad_batch_size": TRAK_GRAD_BATCH_SIZE,
        "trak_checkpoint_epochs": TRAK_CHECKPOINT_EPOCHS,
        "train_size": train_len,
        "val_size": val_len,
        "test_size": test_len,
        "scipy_available": SCIPY_AVAILABLE,
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("saved:", CONFIG_PATH)


def run_prepare() -> None:
    write_config()
    ensure_source_artifacts_exist()
    baseline_model = load_baseline_model()

    if os.path.exists(TARGET_INFO_PATH):
        with open(
            TARGET_INFO_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            targets = json.load(file)

        if not isinstance(targets, list) or len(targets) != 8:
            raise ValueError(
                "target_info.json must contain a list of 8 targets. "
                "Delete it and rerun prepare to regenerate targets."
            )

        print("Reusing analysis targets:", targets)
    else:
        targets = choose_analysis_targets(baseline_model)

    ensure_reference_checkpoints()

    score_df = compute_or_load_scores_for_targets(
        targets
    )

    generate_or_load_lds_subsets(
        score_df["train_idx"].astype(int).tolist()
    )

    print(
        "PREPARE done. Baseline reused, targets selected, "
        "TRAK scores computed, and LDS subsets generated."
    )


def run_baseline() -> None:
    write_config()
    ensure_source_artifacts_exist()
    print(
        "BASELINE done. Reusing existing baseline outputs from:",
        SOURCE_EXP_DIR,
    )


def lds_partial_path(subset_id: int) -> str:
    return os.path.join(
        LDS_PARTIAL_DIR,
        f"subset_{subset_id:03d}_per_test_loss.csv",
    )


def lds_checkpoint_path(subset_id: int) -> str:
    return os.path.join(
        LDS_CKPT_DIR,
        f"subset_{subset_id:03d}_final.pt",
    )


def run_lds() -> None:
    write_config()
    subsets = load_lds_subsets()

    start = max(0, SUBSET_START)
    end = min(SUBSET_END, len(subsets))

    if start >= end:
        raise ValueError(
            f"Empty subset range [{start}, {end})."
        )

    print(f"LDS subset range: [{start}, {end})")

    for subset_record in subsets[start:end]:
        subset_id = int(subset_record["subset_id"])
        removed_indices = [
            int(i) for i in subset_record["indices"]
        ]

        output_path = lds_partial_path(subset_id)
        checkpoint_path = lds_checkpoint_path(subset_id)

        if (
            os.path.exists(output_path)
            and os.path.exists(checkpoint_path)
        ):
            print(
                "Skipping completed LDS subset:",
                subset_id,
            )
            continue

        print("=" * 80)
        print(
            f"LDS subset={subset_id:03d} "
            f"remove_count={len(removed_indices)}"
        )

        # One deterministic run per subset.
        lds_seed = LDS_SEED
        set_all_seeds(lds_seed)

        leave_subset_out_data = LeaveSubsetOutDataset(
            train_data,
            exclude_indices=removed_indices,
        )

        lds_train_loader = DataLoader(
            leave_subset_out_data,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

        model = make_fresh_model()

        model, _ = train_model_simple(
            model=model,
            train_loader=lds_train_loader,
            epochs=LDS_EPOCHS,
            lr=LR,
            temporary_ckpt_prefix=None,
        )

        torch.save({
            "subset_id": subset_id,
            "seed": lds_seed,
            "epoch": LDS_EPOCHS,
            "removed_train_indices": removed_indices,
            "model_state": model.state_dict(),
        }, checkpoint_path)

        print("saved:", checkpoint_path)

        per_test_df = evaluate_per_test_loss(model)

        per_test_df.insert(0, "seed", lds_seed)
        per_test_df.insert(0, "subset_size", len(removed_indices))
        per_test_df.insert(0, "subset_id", subset_id)

        per_test_df["removed_train_indices"] = ";".join(
            str(i) for i in removed_indices
        )
        per_test_df["set_loss"] = per_test_df["loss"].mean()
        per_test_df["set_acc"] = per_test_df["correct"].mean()

        save_dataframe_atomic(
            per_test_df,
            output_path,
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("LDS done.")


# =========================================================
# Merge, statistics, and plots
# =========================================================

def safe_corr(
    x,
    y,
    method: str = "pearson",
) -> Tuple[float, float]:
    x_series = pd.Series(x).astype(float)
    y_series = pd.Series(y).astype(float)

    valid = x_series.notna() & y_series.notna()
    x_series = x_series[valid]
    y_series = y_series[valid]

    if (
        len(x_series) < 2
        or x_series.nunique() <= 1
        or y_series.nunique() <= 1
    ):
        return np.nan, np.nan

    if method == "pearson":
        if SCIPY_AVAILABLE:
            correlation, p_value = stats.pearsonr(
                x_series,
                y_series,
            )
            return float(correlation), float(p_value)

        return (
            float(x_series.corr(y_series, method="pearson")),
            np.nan,
        )

    if method == "spearman":
        if SCIPY_AVAILABLE:
            correlation, p_value = stats.spearmanr(
                x_series,
                y_series,
            )
            return float(correlation), float(p_value)

        return (
            float(x_series.corr(y_series, method="spearman")),
            np.nan,
        )

    raise ValueError(f"Unknown correlation method: {method}")


def read_lds_partial(subset_id: int) -> pd.DataFrame:
    path = lds_partial_path(subset_id)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing LDS partial for subset {subset_id}: {path}"
        )

    return pd.read_csv(path)


def run_merge() -> None:
    write_config()

    required_paths = [
        BASELINE_PER_TEST_PATH,
        TRAK_SCORES_PATH,
        LDS_SUBSETS_JSON_PATH,
        TARGET_INFO_PATH,
    ]

    missing_paths = [
        path for path in required_paths if not os.path.exists(path)
    ]

    if missing_paths:
        raise FileNotFoundError(
            "Missing required artifacts:\n"
            + "\n".join(missing_paths)
        )

    baseline_df = pd.read_csv(BASELINE_PER_TEST_PATH)
    attribution_df = pd.read_csv(TRAK_SCORES_PATH)
    subsets = load_lds_subsets()

    with open(TARGET_INFO_PATH, "r", encoding="utf-8") as file:
        targets = json.load(file)

    if not isinstance(targets, list) or len(targets) != 8:
        raise ValueError(
            "target_info.json must contain exactly 8 targets."
        )

    target_indices = [int(target["idx"]) for target in targets]

    if len(set(target_indices)) != 8:
        raise ValueError("The 8 target test indices must be distinct.")

    if "score" not in attribution_df.columns:
        raise KeyError(
            "trak_scores.csv must contain a 'score' column."
        )

    required_loss_columns = {"test_idx", "loss"}
    if not required_loss_columns.issubset(baseline_df.columns):
        raise KeyError(
            "test_loss.csv must contain "
            "'test_idx' and 'loss' columns."
        )

    baseline_target_rows = baseline_df.loc[
        baseline_df["test_idx"].astype(int).isin(target_indices),
        ["test_idx", "loss"],
    ]

    if len(baseline_target_rows) != 8:
        raise ValueError(
            "Expected exactly 8 baseline target rows, "
            f"found {len(baseline_target_rows)}."
        )

    score_by_train_idx = (
        attribution_df
        .set_index("train_idx")["score"]
        .astype(float)
        .to_dict()
    )

    baseline_target_loss_by_idx = {
        int(row["test_idx"]): float(row["loss"])
        for _, row in baseline_target_rows.iterrows()
    }
    baseline_mean_target_loss = float(
        np.mean([
            baseline_target_loss_by_idx[target_idx]
            for target_idx in target_indices
        ])
    )
    baseline_full_test_loss = float(baseline_df["loss"].mean())
    baseline_acc = float(baseline_df["correct"].mean())

    result_rows = []

    for subset_record in subsets:
        subset_id = int(subset_record["subset_id"])
        removed_indices = [
            int(i) for i in subset_record["indices"]
        ]

        missing_scores = [
            train_idx
            for train_idx in removed_indices
            if train_idx not in score_by_train_idx
        ]

        if missing_scores:
            raise KeyError(
                f"Subset {subset_id} contains training indices "
                f"without attribution scores: {missing_scores[:10]}"
            )

        lds_df = read_lds_partial(subset_id)

        if not required_loss_columns.issubset(lds_df.columns):
            raise KeyError(
                f"LDS partial for subset {subset_id} must contain "
                "'test_idx' and 'loss' columns."
            )

        subset_target_rows = lds_df.loc[
            lds_df["test_idx"].astype(int).isin(target_indices),
            ["test_idx", "loss"],
        ]

        if len(subset_target_rows) != 8:
            raise ValueError(
                f"Expected 8 target rows in subset {subset_id}, "
                f"found {len(subset_target_rows)}."
            )

        subset_target_loss_by_idx = {
            int(row["test_idx"]): float(row["loss"])
            for _, row in subset_target_rows.iterrows()
        }
        per_target_loss_changes = [
            (
                subset_target_loss_by_idx[target_idx]
                - baseline_target_loss_by_idx[target_idx]
            )
            for target_idx in target_indices
        ]
        subset_mean_target_loss = float(
            np.mean([
                subset_target_loss_by_idx[target_idx]
                for target_idx in target_indices
            ])
        )
        subset_full_test_loss = float(lds_df["loss"].mean())
        subset_acc = float(lds_df["correct"].mean())

        predicted_score = float(sum(
            score_by_train_idx[train_idx]
            for train_idx in removed_indices
        ))

        observed_effect = (
            float(np.mean(per_target_loss_changes))
        )
        full_test_observed_effect = (
            subset_full_test_loss - baseline_full_test_loss
        )

        result_rows.append({
            "subset_id": subset_id,
            "subset_size": len(removed_indices),
            "removed_train_indices": ";".join(
                str(i) for i in removed_indices
            ),
            "predicted_score": predicted_score,
            "observed_effect": observed_effect,
            "target_test_indices": ";".join(
                str(target_idx) for target_idx in target_indices
            ),
            "baseline_mean_target_loss": baseline_mean_target_loss,
            "subset_mean_target_loss": subset_mean_target_loss,
            "per_target_loss_changes": json.dumps(
                per_target_loss_changes
            ),
            "baseline_full_test_loss": baseline_full_test_loss,
            "subset_full_test_loss": subset_full_test_loss,
            "full_test_observed_effect": full_test_observed_effect,
            "baseline_acc": baseline_acc,
            "subset_acc": subset_acc,
        })

    effects_df = (
        pd.DataFrame(result_rows)
        .sort_values("subset_id")
        .reset_index(drop=True)
    )

    save_dataframe_atomic(
        effects_df,
        LDS_EFFECTS_PATH,
    )

    pearson_corr, pearson_p = safe_corr(
        effects_df["predicted_score"],
        effects_df["observed_effect"],
        method="pearson",
    )

    spearman_corr, spearman_p = safe_corr(
        effects_df["predicted_score"],
        effects_df["observed_effect"],
        method="spearman",
    )

    effects = effects_df["observed_effect"].astype(float)

    mean_lds_effect = float(effects.mean())
    mean_absolute_lds_effect = float(effects.abs().mean())
    std_lds_effect = float(effects.std(ddof=1))

    if mean_absolute_lds_effect > 0:
        snr = std_lds_effect / mean_absolute_lds_effect
    else:
        snr = np.nan

    # -----------------------------------------------------
    # Plot 1: LDS predicted score vs observed effect
    # -----------------------------------------------------
    plt.figure(figsize=(7, 5))

    plt.scatter(
        effects_df["predicted_score"],
        effects_df["observed_effect"],
    )

    for _, row in effects_df.iterrows():
        plt.annotate(
            str(int(row["subset_id"])),
            (
                row["predicted_score"],
                row["observed_effect"],
            ),
            fontsize=8,
        )

    plt.xlabel("Sum of subset TRAK scores")
    plt.ylabel("Mean 8-target loss change after subset leave-out")
    plt.title(
        "TRAK LDS\n"
        f"Pearson = {pearson_corr:.4f}, "
        f"Spearman = {spearman_corr:.4f}"
    )
    plt.grid(True)
    plt.tight_layout()

    score_effect_plot_path = os.path.join(
        PLOT_DIR,
        "lds_score_vs_effect.png",
    )

    plt.savefig(
        score_effect_plot_path,
        dpi=200,
    )
    plt.close()

    print("saved:", score_effect_plot_path)

    # -----------------------------------------------------
    # Plot 2: distribution of the 100 LDS effects
    # -----------------------------------------------------
    plt.figure(figsize=(7, 5))

    bins = min(10, max(5, len(effects_df) // 2))

    plt.hist(
        effects_df["observed_effect"].dropna(),
        bins=bins,
    )

    plt.xlabel("Mean 8-target loss change after subset leave-out")
    plt.ylabel("Count")
    plt.title("LDS Effect Distribution")
    plt.tight_layout()

    distribution_plot_path = os.path.join(
        PLOT_DIR,
        "lds_effect_distribution.png",
    )

    plt.savefig(
        distribution_plot_path,
        dpi=200,
    )
    plt.close()

    print("saved:", distribution_plot_path)

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "Experiment\n"
            "TRAK + LDS 8-target subset validation\n\n"
        )

        file.write("Config\n")
        file.write(f"baseline_epochs: {BASELINE_EPOCHS}\n")
        file.write(f"lds_epochs: {LDS_EPOCHS}\n")
        file.write(
            f"baseline_repeat_runs: {BASELINE_REPEAT_RUNS}\n"
        )
        file.write(f"lds_repeat_runs: {LDS_REPEAT_RUNS}\n")
        file.write(f"num_subsets: {NUM_SUBSETS}\n")
        file.write(f"subset_size: {SUBSET_SIZE}\n")
        file.write(f"batch_size: {BATCH_SIZE}\n")
        file.write(f"learning_rate: {LR}\n")
        file.write(
            "score_formula: z_target^T "
            "(Z^T Z + ridge I)^(-1) z_train; "
            "mean across checkpoints\n"
        )
        file.write(
            "predicted_score: sum of mean 8-target attribution "
            "scores in each removed subset\n"
        )
        file.write(
            "observed_effect: mean across 8 targets of "
            "(subset_target_loss - baseline_target_loss)\n"
        )
        file.write(
            "baseline_note: one shared baseline contributes "
            "the same offset to every LDS effect and therefore "
            "does not change Pearson or Spearman correlation.\n\n"
        )

        file.write("Targets\n")
        for target_number, target in enumerate(targets, start=1):
            file.write(
                f"target_{target_number}: "
                f"idx={target.get('idx')}, "
                f"class={target.get('class')}, "
                f"y_true={target.get('y_true')}, "
                f"y_pred={target.get('y_pred')}, "
                f"loss={target.get('loss')}, "
                f"path={target.get('path')}\n"
            )

        file.write("\nBaseline statistics\n")
        file.write(
            "baseline_mean_8_target_loss: "
            f"{baseline_mean_target_loss:.12g}\n"
        )
        file.write(
            "baseline_full_test_mean_loss: "
            f"{baseline_full_test_loss:.12g}\n"
        )
        file.write(
            "baseline_std: N/A "
            "(single shared baseline run)\n"
        )
        file.write(f"baseline_accuracy: {baseline_acc:.12g}\n")

        file.write("\nLDS effect statistics\n")
        file.write(
            f"mean_lds_effect: {mean_lds_effect:.12g}\n"
        )
        file.write(
            "mean_absolute_lds_effect: "
            f"{mean_absolute_lds_effect:.12g}\n"
        )
        file.write(
            f"std_lds_effect: {std_lds_effect:.12g}\n"
        )
        file.write(
            "SNR_std_over_mean_abs_effect: "
            f"{snr:.12g}\n"
        )

        file.write("\nCorrelation\n")
        file.write(
            f"pearson_correlation: {pearson_corr:.12g}\n"
        )
        file.write(
            f"pearson_p_value: {pearson_p:.12g}\n"
        )
        file.write(
            f"spearman_correlation: {spearman_corr:.12g}\n"
        )
        file.write(
            f"spearman_p_value: {spearman_p:.12g}\n"
        )

        file.write("\nPer-subset results\n")
        file.write(effects_df.to_string(index=False))
        file.write("\n")

    print("saved:", SUMMARY_PATH)
    print("MERGE done.")


def main() -> None:
    if RUN_MODE == "prepare":
        run_prepare()

    elif RUN_MODE == "baseline":
        run_baseline()

    elif RUN_MODE == "lds":
        run_lds()

    elif RUN_MODE == "merge":
        run_merge()

    elif RUN_MODE == "all":
        run_prepare()
        run_lds()
        run_merge()

    else:
        raise ValueError(f"Unknown RUN_MODE={RUN_MODE}")


if __name__ == "__main__":
    main()