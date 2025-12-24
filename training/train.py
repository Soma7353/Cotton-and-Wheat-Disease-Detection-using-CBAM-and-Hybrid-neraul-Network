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

from models.backbones.rbnet import RBNet

from sklearn.metrics import confusion_matrix

# TensorBoard (optional)
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


# =========================
# ARGUMENTS
# =========================
def parse_args():
    parser = argparse.ArgumentParser("Unified Crop Disease Training")

    parser.add_argument("--crop", type=str, required=True,
                        choices=["wheat", "cotton"])

    parser.add_argument("--model", type=str, required=True,
                        choices=[
                            "rbnet",
                            "rbnet_cbam",
                            "rbnet_hybrid",
                            "rbnet_cbam_hybrid"
                        ])

    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)  # ✅ FIXED LR
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)

    parser.add_argument("--dataset_root", type=str,
                        default="dataset/enhanced")

    parser.add_argument("--log_dir", type=str,
                        default="results/logs")

    return parser.parse_args()


# =========================
# MAIN
# =========================
def main():
    args = parse_args()

    # -------------------------
    # Reproducibility
    # -------------------------
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔍 Device: {device}")

    # =========================
    # DATA
    # =========================
    data_root = Path(args.dataset_root) / args.crop

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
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

    num_workers = args.num_workers
    if os.name == "nt":
        num_workers = 0
        print("⚠️ Running on Windows: setting num_workers=0")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    num_classes = len(train_ds.classes)
    print(f"📊 Classes: {train_ds.classes}")

    # =========================
    # MODEL
    # =========================
    use_cbam = "cbam" in args.model
    use_hybrid = "hybrid" in args.model

    model = RBNet(
        num_classes=num_classes,
        use_cbam=use_cbam,
        use_hybrid=use_hybrid
    ).to(device)

    # =========================
    # LOSS (LABEL SMOOTHING)
    # =========================
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    # ✅ STABLE LR SCHEDULER
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # =========================
    # LOGGING
    # =========================
    writer = None
    if SummaryWriter is not None:
        log_dir = Path(args.log_dir) / f"{args.crop}_{args.model}_{args.seed}"
        writer = SummaryWriter(log_dir=str(log_dir))

    # =========================
    # TRAINING
    # =========================
    best_val_acc = 0.0
    best_confusion = None

    ckpt_dir = Path("results/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_acc": [],
        "val_acc": [],
        "train_loss": []
    }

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

        history["train_acc"].append(train_acc)
        history["train_loss"].append(train_loss)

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
        history["val_acc"].append(val_acc)

        scheduler.step()  # ✅ smooth learning

        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        # ---- SAVE BEST ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_confusion = confusion_matrix(all_labels, all_preds)

            torch.save(
                model.state_dict(),
                ckpt_dir / f"{args.crop}_{args.model}.pth"
            )

            with open(
                Path("results") / f"{args.crop}_{args.model}_confusion.json", "w"
            ) as f:
                json.dump({
                    "confusion_matrix": best_confusion.tolist(),
                    "class_names": train_ds.classes,
                    "best_val_acc": best_val_acc
                }, f, indent=4)

            print("💾 Best model updated")

        if writer:
            writer.add_scalar("train/acc", train_acc, epoch)
            writer.add_scalar("val/acc", val_acc, epoch)

    # =========================
    # SAVE HISTORY
    # =========================
    Path("results").mkdir(exist_ok=True)

    with open(
        Path("results") / f"{args.crop}_{args.model}_history.json", "w"
    ) as f:
        json.dump(history, f, indent=4)

    print(f"\n✅ Training complete | Best Val Acc: {best_val_acc:.2f}%")

    if writer:
        writer.close()


if __name__ == "__main__":
    main()
