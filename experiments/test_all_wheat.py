import argparse
import os
import random
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

from models.backbones.rbnet import RBNet
from models.losses.focal_loss import FocalLoss

# =========================
# ARGUMENTS
# =========================
def parse_args():
    parser = argparse.ArgumentParser("Unified Crop Disease Training")

    parser.add_argument("--crop", type=str, required=True,
                        choices=["wheat", "cotton"])
    parser.add_argument("--model", type=str, required=True,
                        choices=["rbnet", "rbnet_cbam", "rbnet_hybrid", "rbnet_cbam_hybrid"])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--dataset_root", type=str, default="dataset/enhanced")

    return parser.parse_args()

# =========================
# SEED
# =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =========================
# MAIN
# =========================
def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Device: {device}")
    print(f"🌾 Crop: {args.crop}")
    print(f"🧠 Model: {args.model}")

    # =========================
    # DATA
    # =========================
    data_root = Path(args.dataset_root) / args.crop

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.2),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.RandomResizedCrop(args.img_size, scale=(0.85, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=val_tf)

    num_workers = 0 if os.name == "nt" else args.num_workers

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=num_workers)

    num_classes = len(train_ds.classes)
    print(f"📊 Classes: {train_ds.classes}")

    # =========================
    # MODEL
    # =========================
    model = RBNet(
        num_classes=num_classes,
        use_cbam=("cbam" in args.model),
        use_hybrid=("hybrid" in args.model)
    ).to(device)

    # =========================
    # LOSS & OPTIMIZER
    # =========================
    criterion = FocalLoss(gamma=2.0)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    # =========================
    # STORAGE STRUCTURES
    # =========================
    history = {
        "train_acc": [],
        "val_acc": [],
        "train_loss": [],
        "learning_rate": []
    }

    per_epoch_confusion = {}

    best_val_acc = 0.0
    best_epoch = -1
    best_confusion = None

    ckpt_dir = Path("results/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # TRAINING LOOP
    # =========================
    for epoch in range(args.epochs):
        print(f"\n🟢 Epoch [{epoch+1}/{args.epochs}]")

        # ---- TRAIN ----
        model.train()
        correct, total, loss_sum = 0, 0, 0.0

        for imgs, labels in tqdm(train_loader, desc="Training"):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        train_loss = loss_sum / len(train_loader)

        # ---- VALIDATION ----
        model.eval()
        correct, total = 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Validation"):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = outputs.argmax(1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = 100 * correct / total
        lr_now = optimizer.param_groups[0]["lr"]

        scheduler.step()

        # ---- SAVE METRICS ----
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["learning_rate"].append(lr_now)

        # ---- PER EPOCH CONFUSION ----
        per_epoch_confusion[f"epoch_{epoch+1}"] = confusion_matrix(
            all_labels, all_preds
        ).tolist()

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | LR: {lr_now:.6f}")

        # ---- BEST MODEL ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_confusion = per_epoch_confusion[f"epoch_{epoch+1}"]

            torch.save({
                "model_state": model.state_dict(),
                "best_val_acc": best_val_acc,
                "epoch": best_epoch
            }, ckpt_dir / f"{args.crop}_{args.model}.pth")

    # =========================
    # SAVE RESULTS
    # =========================
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / f"{args.crop}_{args.model}_history.json", "w") as f:
        json.dump(history, f, indent=4)

    with open(results_dir / f"{args.crop}_{args.model}_confusion.json", "w") as f:
        json.dump({
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "class_names": train_ds.classes,
            "best_confusion_matrix": best_confusion,
            "per_epoch_confusion": per_epoch_confusion
        }, f, indent=4)

    print(f"\n✅ Training Complete")
    print(f"🏆 Best Val Acc: {best_val_acc:.2f}% at Epoch {best_epoch}")

# =========================
if __name__ == "__main__":
    main()
