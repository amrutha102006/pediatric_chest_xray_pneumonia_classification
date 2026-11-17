
import csv
import time
import torch
import torch.nn as nn

from torch.amp import autocast, GradScaler
from sklearn.metrics import matthews_corrcoef

from src.model import build_resnet50


def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)

            with autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)

            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    return matthews_corrcoef(targets, predictions)


def train_model(
    loaders,
    checkpoint_dir,
    log_dir,
    epochs=10,
    learning_rate=1e-4
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Fresh ImageNet pretrained model; never load Experiment A weights.
    model = build_resnet50(pretrained=True).to(device)

    train_labels = [
        0 if record["class"] == "NORMAL" else 1
        for record in loaders["train"].dataset.records
    ]

    counts = torch.bincount(
        torch.tensor(train_labels), minlength=2
    )

    weights = counts.sum() / (2.0 * counts.float())
    weights = weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_mcc = -1.0
    best_epoch = 0
    history = []

    checkpoint_path = checkpoint_dir / "best_resnet50_letterbox.pth"
    log_path = log_dir / "training_history_letterbox.csv"

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        start = time.time()

        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):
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

            print("  Best letterbox checkpoint saved.")

        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=history[0].keys()
            )
            writer.writeheader()
            writer.writerows(history)

    print("\nLETTERBOX TRAINING COMPLETE")
    print("Best epoch:", best_epoch)
    print("Best validation MCC:", round(best_mcc, 4))
    print("Checkpoint:", checkpoint_path)
    print("History:", log_path)

    return model, history, checkpoint_path
