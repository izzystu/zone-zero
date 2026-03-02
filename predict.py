"""
Full-scene inference using a trained segmentation model.

Sliding window (512x512, stride 256) over a full orthomosaic.
Averages overlapping softmax probabilities, then argmax.
Outputs an RGB label PNG and returns the raw class mask for pipeline use.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch  # early import for DLL compat

import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config_seg import (
    DATASET_DIR, OUTPUT_DIR, CHECKPOINT_DIR,
    NUM_CLASSES, IGNORE_INDEX, CHIP_SIZE,
    ENCODER_NAME, ENCODER_WEIGHTS,
    IMAGENET_MEAN, IMAGENET_STD,
    CLASS_COLORS_ARRAY, CLASS_NAMES, TEST_SCENES,
)


PREDICT_STRIDE = 256  # smaller stride than training for better overlap averaging


def load_model(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    """Load a trained U-Net model from checkpoint."""
    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=None,  # loading from checkpoint, not pretrained
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    miou = ckpt.get("best_miou", ckpt.get("per_class_iou", "?"))
    epoch = ckpt.get("epoch", "?")
    print(f"Loaded checkpoint: epoch={epoch}, mIoU={miou}")
    return model


def predict_scene(model, ortho: np.ndarray, device: torch.device,
                  chip_size: int = CHIP_SIZE, stride: int = PREDICT_STRIDE) -> np.ndarray:
    """Run sliding-window inference on a full orthomosaic.

    Args:
        model: trained segmentation model
        ortho: (H, W, 3) uint8 RGB array
        device: torch device
        chip_size: window size (should match training)
        stride: step size for sliding window

    Returns:
        class_mask: (H, W) uint8 array of predicted class indices
    """
    h, w = ortho.shape[:2]

    # Accumulate softmax probabilities for overlap averaging
    prob_sum = np.zeros((NUM_CLASSES, h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    # Preprocessing transform (same as validation)
    transform = A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    # Pad image if needed so sliding window covers edges
    pad_h = (chip_size - h % chip_size) % chip_size
    pad_w = (chip_size - w % chip_size) % chip_size
    if pad_h > 0 or pad_w > 0:
        ortho_padded = np.pad(ortho, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        ortho_padded = ortho

    hp, wp = ortho_padded.shape[:2]

    n_patches = 0
    with torch.no_grad():
        for y in range(0, hp - chip_size + 1, stride):
            for x in range(0, wp - chip_size + 1, stride):
                chip = ortho_padded[y:y+chip_size, x:x+chip_size]
                augmented = transform(image=chip)
                tensor = augmented["image"].unsqueeze(0).to(device)  # (1, 3, H, W)

                logits = model(tensor)  # (1, C, H, W)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]  # (C, H, W)

                # Map back to original image coords (clip to un-padded size)
                y_end = min(y + chip_size, h)
                x_end = min(x + chip_size, w)
                cy = y_end - y
                cx = x_end - x

                prob_sum[:, y:y_end, x:x_end] += probs[:, :cy, :cx]
                count[y:y_end, x:x_end] += 1.0
                n_patches += 1

    print(f"  Inference: {n_patches} patches ({h}x{w} image, stride={stride})")

    # Average and argmax
    count = np.maximum(count, 1.0)
    prob_avg = prob_sum / count[np.newaxis, :, :]
    class_mask = prob_avg.argmax(axis=0).astype(np.uint8)

    return class_mask


def class_mask_to_rgb(class_mask: np.ndarray) -> np.ndarray:
    """Convert a class index mask (H, W) to an RGB image (H, W, 3)."""
    h, w = class_mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, color in enumerate(CLASS_COLORS_ARRAY):
        rgb[class_mask == idx] = color
    return rgb


def main():
    parser = argparse.ArgumentParser(description="Run segmentation inference on a full scene")
    parser.add_argument("--scene", type=str, default=TEST_SCENES[0],
                        help=f"Scene ID to predict (default: {TEST_SCENES[0]})")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(CHECKPOINT_DIR, "best_model.pth"),
                        help="Path to model checkpoint")
    parser.add_argument("--stride", type=int, default=PREDICT_STRIDE,
                        help=f"Sliding window stride (default: {PREDICT_STRIDE})")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    model = load_model(args.checkpoint, device)

    # Load ortho
    ortho_path = Path(DATASET_DIR) / "images" / f"{args.scene}-ortho.tif"
    print(f"\nLoading scene: {ortho_path}")
    Image.MAX_IMAGE_PIXELS = None
    ortho = np.array(Image.open(ortho_path))[:, :, :3]
    print(f"  Dimensions: {ortho.shape[1]}x{ortho.shape[0]}")

    # Predict
    print("\nRunning inference...")
    class_mask = predict_scene(model, ortho, device, stride=args.stride)

    # Save RGB prediction
    pred_rgb = class_mask_to_rgb(class_mask)
    out_path = Path(args.output_dir) / f"{args.scene}-predicted.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred_rgb).save(out_path)
    print(f"\nPrediction saved to: {out_path}")

    # Quick class distribution
    print("\nClass distribution:")
    total = class_mask.size
    for idx, name in enumerate(CLASS_NAMES):
        count = (class_mask == idx).sum()
        if count > 0:
            print(f"  {name:12s}: {count:>10,} px ({count/total*100:5.1f}%)")

    # Load and compare to ground truth if available
    gt_path = Path(DATASET_DIR) / "labels" / f"{args.scene}-label.png"
    if gt_path.exists():
        from chip_dataset import rgb_to_class_mask
        gt_rgb = np.array(Image.open(gt_path))[:, :, :3]
        gt_mask = rgb_to_class_mask(gt_rgb)

        valid = gt_mask != IGNORE_INDEX
        accuracy = (class_mask[valid] == gt_mask[valid]).mean()
        print(f"\nOverall pixel accuracy (excl. IGNORE): {accuracy:.4f} ({accuracy*100:.1f}%)")


if __name__ == "__main__":
    main()
