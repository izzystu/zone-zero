"""
Training loop for DroneDeploy semantic segmentation.

Model: U-Net with ResNet34 encoder (ImageNet pretrained)
Loss:  CrossEntropyLoss (ignore_index=6 for IGNORE pixels)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch  # early import for DLL compat

import argparse
import time
import numpy as np
from pathlib import Path

import segmentation_models_pytorch as smp

from config_seg import (
    CHECKPOINT_DIR, NUM_CLASSES, IGNORE_INDEX,
    BATCH_SIZE, LEARNING_RATE, EPOCHS, NUM_WORKERS,
    ENCODER_NAME, ENCODER_WEIGHTS, CLASS_NAMES,
)
from chip_dataset import DroneSegDataset, get_train_transforms, get_val_transforms


def compute_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int, ignore_index: int):
    """Compute per-class IoU, ignoring the IGNORE class.

    Args:
        preds: (N, H, W) predicted class indices
        targets: (N, H, W) ground truth class indices

    Returns:
        per_class_iou: dict mapping class name to IoU (or None if class absent)
        mean_iou: mean IoU over classes that are present
    """
    per_class_iou = {}
    ious = []

    for c in range(num_classes):
        if c == ignore_index:
            continue

        pred_c = (preds == c)
        target_c = (targets == c)

        # Mask out ignore pixels
        valid = (targets != ignore_index)
        pred_c = pred_c & valid
        target_c = target_c & valid

        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()

        if union == 0:
            per_class_iou[CLASS_NAMES[c]] = None
        else:
            iou = intersection / union
            per_class_iou[CLASS_NAMES[c]] = iou
            ious.append(iou)

    mean_iou = np.mean(ious) if ious else 0.0
    return per_class_iou, mean_iou


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    n_batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)  # (N, C, H, W)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches += 1

    return running_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    n_batches = 0

    all_preds = []
    all_targets = []

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        running_loss += loss.item()
        n_batches += 1

        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(masks.cpu())

    val_loss = running_loss / max(n_batches, 1)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    per_class_iou, mean_iou = compute_iou(all_preds, all_targets, NUM_CLASSES, IGNORE_INDEX)

    return val_loss, per_class_iou, mean_iou


def main():
    parser = argparse.ArgumentParser(description="Train U-Net segmentation model")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"Number of epochs (default: {EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # --- Datasets ---
    print("\nLoading datasets...")
    train_ds = DroneSegDataset("train", transforms=get_train_transforms())
    val_ds = DroneSegDataset("val", transforms=get_val_transforms())

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    # --- Model ---
    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=ENCODER_WEIGHTS,
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_miou = 0.0

    # Resume from checkpoint
    if args.resume:
        print(f"\nResuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_miou = ckpt.get("best_miou", 0.0)
        print(f"  Resumed at epoch {start_epoch}, best mIoU = {best_miou:.4f}")

    # --- Training loop ---
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    print(f"\nTraining for {args.epochs - start_epoch} epochs...")
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print("-" * 80)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, per_class_iou, mean_iou = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        # Log
        iou_str = " | ".join(
            f"{name}: {iou:.3f}" if iou is not None else f"{name}: ---"
            for name, iou in per_class_iou.items()
        )
        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"mIoU={mean_iou:.4f} | lr={lr:.2e} | {elapsed:.0f}s")
        print(f"  IoU: {iou_str}")

        # Save best
        is_best = mean_iou > best_miou
        if is_best:
            best_miou = mean_iou
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_miou": best_miou,
                "per_class_iou": per_class_iou,
            }, os.path.join(CHECKPOINT_DIR, "best_model.pth"))
            print(f"  ** New best mIoU: {best_miou:.4f} — checkpoint saved **")

        # Save latest (for resume)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_miou": best_miou,
        }, os.path.join(CHECKPOINT_DIR, "latest_model.pth"))

    print("-" * 80)
    print(f"Training complete. Best mIoU: {best_miou:.4f}")
    print(f"Best checkpoint: {os.path.join(CHECKPOINT_DIR, 'best_model.pth')}")


if __name__ == "__main__":
    main()
