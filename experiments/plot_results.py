import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

RESULTS_DIR = "results"

CROPS = ["wheat", "cotton"]
MODELS = [
    "rbnet",
    "rbnet_hybrid",
    "rbnet_cbam",
    "rbnet_cbam_hybrid"
]

MODEL_LABELS = {
    "rbnet": "RBNet",
    "rbnet_hybrid": "RBNet + Hybrid",
    "rbnet_cbam": "RBNet + CBAM",
    "rbnet_cbam_hybrid": "RBNet + CBAM + Hybrid",
}

# =========================
# CONFUSION MATRICES
# =========================
def plot_confusion_matrices():
    for crop in CROPS:
        fig, axes = plt.subplots(
            len(MODELS), 1,
            figsize=(6, 4 * len(MODELS))
        )
        fig.suptitle(f"Confusion Matrices – {crop.upper()}", fontsize=14)

        for i, model in enumerate(MODELS):
            path = os.path.join(
                RESULTS_DIR, f"{crop}_{model}_confusion.json"
            )

            if not os.path.exists(path):
                axes[i].axis("off")
                continue

            with open(path, "r") as f:
                data = json.load(f)

            cm = np.array(data["confusion_matrix"])
            labels = data["class_names"]

            disp = ConfusionMatrixDisplay(cm, display_labels=labels)
            disp.plot(ax=axes[i], cmap="Blues", colorbar=False)

            axes[i].set_title(MODEL_LABELS[model])

        plt.tight_layout()
        plt.show()

# =========================
# VALIDATION ACCURACY CURVES
# =========================
def plot_accuracy_curves():
    for crop in CROPS:
        plt.figure(figsize=(8, 5))

        for model in MODELS:
            path = os.path.join(
                RESULTS_DIR, f"{crop}_{model}_history.json"
            )

            if not os.path.exists(path):
                continue

            with open(path, "r") as f:
                hist = json.load(f)

            epochs = range(1, len(hist["val_acc"]) + 1)
            plt.plot(
                epochs,
                hist["val_acc"],
                marker="o",
                label=MODEL_LABELS[model]
            )

        plt.xlabel("Epochs")
        plt.ylabel("Validation Accuracy (%)")
        plt.title(f"Validation Accuracy vs Epochs – {crop.upper()}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

# =========================
# F1 SCORE COMPARISON
# =========================
def plot_f1_scores():
    for crop in CROPS:
        scores = []

        for model in MODELS:
            path = os.path.join(
                RESULTS_DIR, f"{crop}_{model}_classification.json"
            )

            if not os.path.exists(path):
                scores.append(0)
                continue

            with open(path, "r") as f:
                data = json.load(f)

            scores.append(
                data["macro avg"]["f1-score"] * 100
            )

        plt.figure(figsize=(7, 4))
        plt.bar(
            [MODEL_LABELS[m] for m in MODELS],
            scores
        )
        plt.ylabel("Macro F1-score (%)")
        plt.title(f"Macro F1-score Comparison – {crop.upper()}")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.show()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    plot_confusion_matrices()
    plot_accuracy_curves()
    plot_f1_scores()
