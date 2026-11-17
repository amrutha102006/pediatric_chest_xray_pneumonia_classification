
import csv
import time
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import matthews_corrcoef
from torch.amp import autocast, GradScaler

from src.model import build_resnet50
from src.config import (
    CHECKPOINTS_DIR,
    TRAINING_LOGS_DIR,
)


def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)

            with autocast("cuda", dtype=torch.float16):
                outputs = model(images)

            preds = outputs.argmax(dim=1).cpu().tolist()
            predictions.extend(preds)
            targets.extend(labels.tolist())

    return matthews_corrcoef(targets, predictions)


def train_model(loaders, epochs=10, learning_rate=1e-4):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_LOGS_DIR.mkdir(parents=True, exist_ok=True)

    model = build_resnet50(pretrained=True).to(device)

    # Calculate class weights using training data only.
    train_labels = [
        label
        for record in loaders["train"].dataset.records
        for label in [0 if record["class"] == "NORMAL" else 1]
    ]

    counts = torch.bincount(torch.tensor(train_labels))
    weights = counts.sum() / (2.0 * counts.float())
    weights = weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    scaler = GradScaler("cuda")

    best_mcc = -1.0
    best_epoch = 0
    history = []

    checkpoint_path = CHECKPOINTS_DIR / "best_resnet50.pth"

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0
        start = time.time()

        for images, labels in loaders["train"]:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(loaders["train"].dataset)

        val_mcc = evaluate(model, loaders["val"], device)

        epoch_time = time.time() - start

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_mcc": val_mcc,
            "epoch_seconds": epoch_time,
        })

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val MCC: {val_mcc:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_epoch = epoch + 1

            torch.save({
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mcc": best_mcc,
                "class_weights": weights.cpu(),
            }, checkpoint_path)

            print("  Best checkpoint saved.")

        # Save progress after every epoch.
        log_path = TRAINING_LOGS_DIR / "training_history.csv"

        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=history[0].keys()
            )
            writer.writeheader()
            writer.writerows(history)

    print("\nTRAINING COMPLETE")
    print("Best epoch:", best_epoch)
    print("Best validation MCC:", round(best_mcc, 4))
    print("Checkpoint:", checkpoint_path)

    return model, history, checkpoint_path
