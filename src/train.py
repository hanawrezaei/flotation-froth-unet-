"""
Training Script for U-Net Bubble Segmentation
===============================================
Trains the U-Net model with BCE loss (weighted) and Adam optimizer.
Best model (lowest validation loss) is saved automatically.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import UNet
from dataset import get_dataloaders


def train(
    num_epochs:    int   = 30,
    learning_rate: float = 1e-4,
    batch_size:    int   = 64,
    pos_weight:    float = 3.0,
    save_path:     str   = "best_bubble_model.pth",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Data
    train_loader, test_loader, _, _ = get_dataloaders(batch_size=batch_size)

    # Model
    model     = UNet().to(device)
    loss_fn   = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss     = float("inf")
    train_losses      = []
    val_losses        = []
    train_accuracies  = []
    val_accuracies    = []

    for epoch in range(num_epochs):
        # ── Training ──────────────────────────────────────────────────────────
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = loss_fn(outputs.squeeze(), masks.squeeze())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds         = (torch.sigmoid(outputs) > 0.5).float()
            correct      += (preds == masks).sum().item()
            total        += masks.numel()

        train_losses.append(running_loss / len(train_loader))
        train_accuracies.append(correct / total)

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for images, masks in test_loader:
                images, masks = images.to(device), masks.to(device)
                outputs  = model(images)
                loss     = loss_fn(outputs.squeeze(), masks.squeeze())
                val_loss += loss.item()
                preds    = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (preds == masks).sum().item()
                val_total   += masks.numel()

        avg_val_loss = val_loss / len(test_loader)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_correct / val_total)

        print(
            f"Epoch [{epoch+1:02d}/{num_epochs}] "
            f"Train Loss: {train_losses[-1]:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Train Acc: {train_accuracies[-1]:.4f} | Val Acc: {val_accuracies[-1]:.4f}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")

    # ── Plot training curves ───────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(train_losses, label="Train Loss", color="blue")
    axes[0].plot(val_losses,   label="Val Loss",   color="orange")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training & Validation Loss")
    axes[0].legend()
    axes[1].plot(train_accuracies, label="Train Accuracy", color="blue")
    axes[1].plot(val_accuracies,   label="Val Accuracy",   color="green")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Training & Validation Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150)
    plt.show()
    print("Training complete.")


if __name__ == "__main__":
    train()
