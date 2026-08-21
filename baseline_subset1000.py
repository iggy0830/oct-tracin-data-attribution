# -*- coding: utf-8 -*-

"""
Baseline training on OCT2017 subset1000.

Setup:
- Train: OCT2017_subset1000/train (random proportional subset)
- Validation/Test: original OCT2017 val/test
- Model: ResNet18 pretrained
- Optimizer: Adam
- LR: 0.001
- Epochs: 10
- Seed: 0
"""

import os
import time
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T

from torchvision import models
from torchvision.io import read_image
from torch.utils.data import Dataset, DataLoader


# ======================
# Config
# ======================

ROOT_DIR = "/projects/bgjy/zyu24/Resnet18"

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

RESULT_DIR = os.path.join(
    ROOT_DIR,
    "results",
    "baseline_subset1000"
)

os.makedirs(RESULT_DIR, exist_ok=True)


NUM_CLASSES = 4
BATCH_SIZE = 64
LR = 0.001
EPOCHS = 10
SEED = 0

NUM_WORKERS = 2

device = torch.device(
    "cuda:0" if torch.cuda.is_available()
    else "cpu"
)


# ======================
# Seed
# ======================

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True



# ======================
# Dataset
# ======================

class CustomImageDataset(Dataset):

    def __init__(self, ds_path):

        self.ds_path = ds_path

        self.label_map = {
            "CNV": 0,
            "DME": 1,
            "DRUSEN": 2,
            "NORMAL": 3,
        }

        self.inv_label_map = {
            v:k for k,v in self.label_map.items()
        }

        self.img_paths = []

        for label_name in sorted(os.listdir(ds_path)):

            cls_dir = os.path.join(
                ds_path,
                label_name
            )

            if (
                not os.path.isdir(cls_dir)
                or label_name not in self.label_map
            ):
                continue


            for filename in sorted(os.listdir(cls_dir)):

                if filename.lower().endswith(
                    (".jpeg", ".jpg", ".png")
                ):
                    self.img_paths.append(
                        os.path.join(
                            cls_dir,
                            filename
                        )
                    )


    def __len__(self):
        return len(self.img_paths)


    def __getitem__(self, idx):

        img_path = self.img_paths[idx]

        image = read_image(img_path)

        label_name = os.path.basename(
            os.path.dirname(img_path)
        )


        if image.shape[0] == 1:
            image = image.repeat(3,1,1)

        elif image.shape[0] > 3:
            image = image[:3]


        image = image.float()/255.0


        image = T.Resize(
            (224,224)
        )(image)


        label = self.label_map[label_name]


        return image, label



# ======================
# Model
# ======================

def make_model():

    try:
        model = models.resnet18(
            weights="DEFAULT"
        )

    except Exception:
        model = models.resnet18(
            pretrained=True
        )


    num_features = model.fc.in_features

    model.fc = nn.Linear(
        num_features,
        NUM_CLASSES
    )

    return model.to(device)



# ======================
# Train / Eval
# ======================

criterion = nn.CrossEntropyLoss()


def evaluate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0


    with torch.no_grad():

        for x,y in loader:

            x = x.to(device)
            y = y.to(device)


            logits = model(x)

            loss = criterion(
                logits,
                y
            )


            total_loss += (
                loss.item()*x.size(0)
            )

            pred = logits.argmax(
                dim=1
            )

            correct += (
                pred==y
            ).sum().item()

            total += x.size(0)



    return (
        total_loss/total,
        correct/total
    )



def evaluate_test_loss(model, dataset):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )


    model.eval()

    rows=[]

    offset=0


    with torch.no_grad():

        for x,y in loader:

            x=x.to(device)
            y=y.to(device)


            logits=model(x)

            losses = nn.CrossEntropyLoss(
                reduction="none"
            )(
                logits,
                y
            )


            preds = logits.argmax(
                dim=1
            )


            for i in range(len(y)):

                rows.append(
                    {
                        "test_idx": offset+i,
                        "path": dataset.img_paths[offset+i],
                        "y_true": int(y[i]),
                        "y_pred": int(preds[i]),
                        "correct": bool(
                            preds[i]==y[i]
                        ),
                        "loss": float(
                            losses[i].cpu()
                        )
                    }
                )


            offset += len(y)


    return pd.DataFrame(rows)



def train(model, train_loader, val_loader):

    optimizer = optim.Adam(
        model.parameters(),
        lr=LR
    )


    history=[]


    start=time.time()


    for epoch in range(1,EPOCHS+1):

        model.train()

        total_loss=0
        correct=0
        total=0


        for x,y in train_loader:

            x=x.to(device)
            y=y.to(device)


            optimizer.zero_grad()


            logits=model(x)


            loss=criterion(
                logits,
                y
            )


            loss.backward()

            optimizer.step()


            total_loss += (
                loss.item()*x.size(0)
            )


            pred=logits.argmax(
                dim=1
            )


            correct += (
                pred==y
            ).sum().item()


            total += x.size(0)



        train_loss=total_loss/total
        train_acc=correct/total


        val_loss,val_acc = evaluate(
            model,
            val_loader
        )


        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"train_loss={train_loss:.6f} "
            f"train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.6f} "
            f"val_acc={val_acc:.4f}"
        )


        history.append(
            {
                "epoch":epoch,
                "train_loss":train_loss,
                "train_acc":train_acc,
                "val_loss":val_loss,
                "val_acc":val_acc
            }
        )


    print(
        "training time min:",
        (time.time()-start)/60
    )


    return pd.DataFrame(history)



# ======================
# Main
# ======================

if __name__ == "__main__":


    set_seed(SEED)


    print("device:",device)

    train_data = CustomImageDataset(
        TRAIN_PATH
    )

    val_data = CustomImageDataset(
        VAL_PATH
    )

    test_data = CustomImageDataset(
        TEST_PATH
    )


    print(
        "train/val/test:",
        len(train_data),
        len(val_data),
        len(test_data)
    )


    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )


    model = make_model()


    history = train(
        model,
        train_loader,
        val_loader
    )


    history.to_csv(
        os.path.join(
            RESULT_DIR,
            "history.csv"
        ),
        index=False
    )


    torch.save(
        {
            "seed":SEED,
            "epoch":EPOCHS,
            "model_state":model.state_dict()
        },
        os.path.join(
            RESULT_DIR,
            "baseline_final.pt"
        )
    )


    test_df = evaluate_test_loss(
        model,
        test_data
    )


    test_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "test_loss.csv"
        ),
        index=False
    )


    print(
        "test accuracy:",
        test_df["correct"].mean()
    )

    print(
        "test loss:",
        test_df["loss"].mean()
    )

    print("Done.")