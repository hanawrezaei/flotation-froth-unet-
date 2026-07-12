"""
Evaluation Script
==================
Computes segmentation metrics on the test set and visualises predictions.
Metrics: Accuracy, Precision, Recall, F1-Score, IoU
"""

import torch
import matplotlib.pyplot as plt

from model import UNet
from dataset import get_dataloaders


def evaluate(model_path: str = "best_bubble_model.pth"):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, test_loader, _, test_dataset = get_dataloaders()

    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    tp = fp = fn = tn = 0

    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            preds   = (torch.sigmoid(outputs) > 0.5).float()

            pred = preds.cpu().numpy().flatten()
            true = masks.cpu().numpy().flatten()

            tp += ((pred == 1) & (true == 1)).sum()
            fp += ((pred == 1) & (true == 0)).sum()
            fn += ((pred == 0) & (true == 1)).sum()
            tn += ((pred == 0) & (true == 0)).sum()

    eps       = 1e-8
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + eps)

    print("=" * 42)
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}  ({precision*100:.2f}%)")
    print(f"  Recall    : {recall:.4f}  ({recall*100:.2f}%)")
    print(f"  F1-Score  : {f1:.4f}  ({f1*100:.2f}%)")
    print(f"  IoU       : {iou:.4f}  ({iou*100:.2f}%)")
    print("=" * 42)

    # ── Visual results ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for i in range(3):
        image, mask = test_dataset[i * 10]
        with torch.no_grad():
            output = model(image.unsqueeze(0).to(device))
            pred   = (torch.sigmoid(output) > 0.5).float()

        axes[i][0].imshow(image.permute(1, 2, 0).numpy())
        axes[i][0].set_title("Bubble Image")
        axes[i][0].axis("off")

        axes[i][1].imshow(mask.squeeze().numpy(), cmap="gray")
        axes[i][1].set_title("Ground Truth Mask")
        axes[i][1].axis("off")

        axes[i][2].imshow(pred.squeeze().cpu().numpy(), cmap="gray")
        axes[i][2].set_title("Predicted Mask")
        axes[i][2].axis("off")

    plt.suptitle("Segmentation Results: Image | Ground Truth | Prediction", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/sample_predictions.png", dpi=150)
    plt.show()

    return {"accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "iou": iou}


if __name__ == "__main__":
    evaluate()
