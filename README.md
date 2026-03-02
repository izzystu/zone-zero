# Zone 0 Defensible Space Compliance — ML Segmentation Pipeline

Automated detection of wildfire defensible space violations from drone imagery using deep learning semantic segmentation.

**Zone 0** is the 0–5 foot zone immediately surrounding a structure where California fire code (and similar regulations in other fire-prone states) requires removal of combustible vegetation. Identifying violations at scale currently requires manual inspection — this project automates it.

## The Pipeline

Raw drone orthomosaic → ML semantic segmentation → Zone 0 compliance analysis

1. **Segment** — A U-Net model classifies every pixel in a drone image as building, vegetation, ground, car, water, or clutter
2. **Measure** — Distance transforms identify all vegetation within 5 feet (Zone 0) and 30 feet (Zone 1) of building footprints
3. **Report** — Generates a compliance map highlighting violations with area measurements in square feet

![Zone 0 Compliance Report](docs/zone0-report.jpg)

## Results

Trained on 40 scenes from the [DroneDeploy Segmentation Dataset](https://www.dronedeploy.com/resources/datasets/) (10 cm/pixel aerial imagery), evaluated on 7 held-out test scenes the model never saw during training.

**Residential test scene performance:**

| Metric | Value |
|---|---|
| Overall pixel accuracy | 90.8% |
| Building pixel accuracy | 94.5% |
| Vegetation pixel accuracy | 81.1% |
| Zone 0 violations (ground truth) | 22,806 sq ft |
| Zone 0 violations (ML predicted) | 23,441 sq ft |
| Zone 0 detection accuracy | 97.2% |

The model's Zone 0 violation estimates are within 3% of ground truth — accurate enough to prioritize properties for inspection and flag non-compliant parcels at scale.

![Engineering Comparison — Ground Truth vs ML Prediction](docs/zone0-comparison.jpg)

## Potential Improvements

- **More training data** — The current model trains on just 40 scenes (~7,000 chips). Aerial segmentation models typically benefit significantly from larger datasets; augmenting with additional labeled drone imagery (e.g., the full DroneDeploy dataset, ISPRS Potsdam/Vaihingen, or custom-labeled WUI scenes) would likely be the single biggest accuracy improvement
- **Post-processing** — Morphological operations (closing, opening) to merge fragmented building predictions into clean footprints, reducing the building overcount
- **Larger encoder** — ResNet50 or EfficientNet-B4 for higher building IoU at the cost of longer training
- **Per-building reporting** — Label connected building components and generate per-structure Zone 0 compliance scores
- **Georeferencing** — Integrate with GeoTIFF metadata to produce GIS-compatible violation polygons with real-world coordinates
- **Multi-resolution** — Combine 10 cm drone imagery with 10 m satellite data for large-area screening before targeted drone inspection
- **Transfer learning** — Fine-tune on region-specific datasets (California WUI communities) for better generalization to local vegetation types and building styles

## Technical Details

| Component | Details |
|---|---|
| Model | U-Net with ResNet34 encoder (ImageNet pretrained) |
| Library | segmentation-models-pytorch |
| Training | 20 epochs, AdamW optimizer, CosineAnnealing LR schedule |
| Input | 512x512 chips at 10 cm/pixel resolution |
| Inference | Sliding window with overlap averaging over full orthomosaics |
| Loss | CrossEntropyLoss with ignore_index for unlabeled pixels |
| Classes | Building, Vegetation, Ground, Car, Water, Clutter (7 including Ignore) |
| Hardware | NVIDIA RTX 4070 GPU, ~80 min training time |

### Architecture

```
drone image (H x W x 3)
    │
    ├── chip_dataset.py ──► 512x512 training chips with augmentation
    │
    ├── train.py ──► U-Net model (best checkpoint saved by validation mIoU)
    │
    ├── predict.py ──► sliding-window inference ──► full-scene segmentation mask
    │
    └── zone0_pipeline.py ──► distance transform ──► Zone 0/1 violation map + report
```

## Setup

**Prerequisites:** Python 3.11+, CUDA-capable GPU (recommended), conda

```bash
# Create environment
conda create -n zone0 python=3.11
conda activate zone0

# Install dependencies (GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Set dataset path
# Windows PowerShell:
$env:ZONE0_DATASET_DIR = "C:\path\to\dataset-medium"
# Linux/Mac:
export ZONE0_DATASET_DIR=/path/to/dataset-medium
```

## Usage

```bash
# 1. Generate training chips from full-scene orthomosaics
python chip_dataset.py

# 2. Train the model (default 20 epochs)
python train.py --epochs 20

# 3. Run inference on a single scene
python predict.py --scene <scene_id>

# 4. Full pipeline: segmentation → Zone 0 analysis → report
python zone0_pipeline.py --scene <scene_id>
```

## Project Structure

```
zone-zero/
├── config_seg.py        # Dataset paths, class definitions, training hyperparameters
├── chip_dataset.py      # Chip generation + PyTorch Dataset with augmentations
├── train.py             # Training loop with validation and checkpointing
├── predict.py           # Sliding-window full-scene inference
├── zone0_analysis.py    # Zone 0 proximity analysis (distance transforms)
├── zone0_pipeline.py    # End-to-end pipeline: inference → compliance report
├── .env.example         # Environment variable template
├── requirements.txt     # Python dependencies
├── LICENSE              # MIT License
└── docs/                # Report images for README
```

## Dataset

This project uses the [DroneDeploy Semantic Segmentation Benchmark](https://github.com/dronedeploy/dd-ml-segmentation-benchmark) ([Kaggle mirror](https://www.kaggle.com/datasets/mightyrains/drone-deploy-medium-dataset)) — 55 aerial scenes at 10 cm/pixel with pixel-level labels for 7 land cover classes. The dataset is split 40/8/7 for train/validation/test, with splits at the scene level to prevent data leakage.
