import argparse
from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)
import numpy as np
import os
import json

from models.backbones.rbnet import RBNet


def parse_args():
    parser = argparse.ArgumentParser("Test & Confusion Matrix")

    parser.add_argument("--crop", type=str, required=True,
                        choices=["wheat", "cotton"])

    parser.add_argument("--model", type=str, required=True,
                        choices=[
                            "rbnet",
                            "rbnet_cbam",
                            "rbnet_hybrid",
                            "rbnet_cbam_hybrid"
                        ])

    parser.add_argument("--dataset_root", type=str,
                        default="dataset/enhanced")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Dataloader workers (0 for Windows compatibility)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional explicit checkpoint path")

    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔍 Device: {device}")

    data_root = Path(args.dataset_root) / args.crop / "test"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    test_ds = datasets.ImageFolder(data_root, transform=transform)
    num_workers = args.num_workers
    if os.name == "nt" and num_workers > 0:
        print("⚠️ Running on Windows: setting num_workers=0 for DataLoader compatibility")
        num_workers = 0

    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        num_workers=num_workers
    )

    num_classes = len(test_ds.classes)
    print(f"📊 Classes: {test_ds.classes}")

    use_cbam = "cbam" in args.model
    use_hybrid = "hybrid" in args.model

    model = RBNet(
        num_classes=num_classes,
        use_cbam=use_cbam,
        use_hybrid=use_hybrid
    ).to(device)

    # checkpoint selection: explicit path or default
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        ckpt_path = Path("results/checkpoints") / f"{args.crop}_{args.model}.pth"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    # support both raw state_dict and saved checkpoint dict
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    else:
        state = ckpt

    model.load_state_dict(state)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Test Accuracy: {acc * 100:.2f}%\n")

    print("📋 Classification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=test_ds.classes
    ))

    cm = confusion_matrix(y_true, y_pred)
    print("📊 Confusion Matrix:")
    print(cm)

    np.save(
        f"results/{args.crop}_{args.model}_confusion.npy",
        cm
    )

    # save classification report to JSON
    report = classification_report(
        y_true,
        y_pred,
        target_names=test_ds.classes,
        output_dict=True
    )
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.crop}_{args.model}_classification.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"📂 Classification report saved to {out_dir / f'{args.crop}_{args.model}_classification.json'}")


if __name__ == "__main__":
    main()
