"""
Chip generation and PyTorch Dataset for DroneDeploy segmentation.

Two modes:
  1. CLI: generate chips from full-scene orthomosaics + labels
  2. Import: DroneSegDataset for training/validation dataloaders
"""

os_env_setup = True  # flag to confirm env was set
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch  # early import before numpy/rasterio for DLL compat

import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

from config_seg import (
    DATASET_DIR, CHIP_DIR, CLASS_NAMES, CLASS_COLORS,
    CHIP_SIZE, CHIP_STRIDE, IGNORE_INDEX, IGNORE_THRESHOLD,
    IMAGENET_MEAN, IMAGENET_STD, TRAIN_SCENES, VAL_SCENES, TEST_SCENES,
)


# ---------------------------------------------------------------------------
# Label conversion
# ---------------------------------------------------------------------------

def _build_color_lut():
    """Build a lookup table mapping RGB tuples to class indices."""
    lut = {}
    for idx, name in enumerate(CLASS_NAMES):
        lut[CLASS_COLORS[name]] = idx
    return lut

_COLOR_LUT = _build_color_lut()


def rgb_to_class_mask(label_rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB label image (H, W, 3) to a class index array (H, W).

    Pixels that don't match any known color are mapped to IGNORE_INDEX.
    """
    h, w, _ = label_rgb.shape
    mask = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    for color, idx in _COLOR_LUT.items():
        match = np.all(label_rgb == color, axis=2)
        mask[match] = idx
    return mask


# ---------------------------------------------------------------------------
# Chip generation
# ---------------------------------------------------------------------------

def generate_chips(scene_ids: list[str], split_name: str):
    """Slide a window across each scene and save image/label chip pairs.

    Chips where more than IGNORE_THRESHOLD of pixels are IGNORE are skipped.
    Images saved as PNG, labels as .npy (uint8 class indices).
    """
    Image.MAX_IMAGE_PIXELS = None  # large orthos

    img_dir = Path(CHIP_DIR) / split_name / "images"
    lbl_dir = Path(CHIP_DIR) / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    total_chips = 0
    skipped_chips = 0

    for scene_id in tqdm(scene_ids, desc=f"Chipping {split_name}"):
        ortho_path = Path(DATASET_DIR) / "images" / f"{scene_id}-ortho.tif"
        label_path = Path(DATASET_DIR) / "labels" / f"{scene_id}-label.png"

        if not ortho_path.exists() or not label_path.exists():
            print(f"  SKIP {scene_id}: missing files")
            continue

        ortho = np.array(Image.open(ortho_path))[:, :, :3]  # drop alpha
        label_rgb = np.array(Image.open(label_path))[:, :, :3]
        label_mask = rgb_to_class_mask(label_rgb)

        h, w = ortho.shape[:2]

        for y in range(0, h - CHIP_SIZE + 1, CHIP_STRIDE):
            for x in range(0, w - CHIP_SIZE + 1, CHIP_STRIDE):
                lbl_chip = label_mask[y:y+CHIP_SIZE, x:x+CHIP_SIZE]

                # Skip chips dominated by IGNORE
                ignore_frac = np.mean(lbl_chip == IGNORE_INDEX)
                if ignore_frac > IGNORE_THRESHOLD:
                    skipped_chips += 1
                    continue

                img_chip = ortho[y:y+CHIP_SIZE, x:x+CHIP_SIZE]

                chip_name = f"{scene_id}_{y}_{x}"
                Image.fromarray(img_chip).save(img_dir / f"{chip_name}.png")
                np.save(lbl_dir / f"{chip_name}.npy", lbl_chip)
                total_chips += 1

    print(f"  {split_name}: {total_chips} chips saved, {skipped_chips} skipped (>{IGNORE_THRESHOLD*100:.0f}% ignore)")
    return total_chips


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------

def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class DroneSegDataset(torch.utils.data.Dataset):
    """Loads pre-generated chips for training or validation."""

    def __init__(self, split: str, transforms=None):
        self.transforms = transforms
        img_dir = Path(CHIP_DIR) / split / "images"
        lbl_dir = Path(CHIP_DIR) / split / "labels"

        self.img_paths = sorted(img_dir.glob("*.png"))
        self.lbl_paths = [lbl_dir / (p.stem + ".npy") for p in self.img_paths]

        assert len(self.img_paths) > 0, f"No chips found in {img_dir}"
        print(f"  DroneSegDataset({split}): {len(self.img_paths)} chips")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.img_paths[idx]))[:, :, :3]  # ensure RGB
        mask = np.load(self.lbl_paths[idx])  # uint8 class indices

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]  # (3, H, W) float32
            mask = augmented["mask"]    # (H, W) uint8 → needs long for CE loss
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32) / 255.0)
            mask = torch.from_numpy(mask)

        return image, mask.long()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate training chips from DroneDeploy scenes")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        help="Which splits to generate (default: all)")
    args = parser.parse_args()

    split_map = {"train": TRAIN_SCENES, "val": VAL_SCENES, "test": TEST_SCENES}
    for split in args.splits:
        if split not in split_map:
            print(f"Unknown split: {split}")
            continue
        generate_chips(split_map[split], split)
