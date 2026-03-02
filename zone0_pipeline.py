"""
End-to-end Zone 0 compliance pipeline:
  Raw drone image → ML segmentation → Zone 0 compliance report

Loads a trained segmentation model, runs inference on a test scene,
then feeds the predicted building/vegetation masks into the Zone 0
proximity analysis. Generates a comparison figure showing ground truth
vs ML predictions side by side.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch  # early import for DLL compat

import argparse
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config_seg import (
    DATASET_DIR, OUTPUT_DIR, CHECKPOINT_DIR,
    CLASS_COLORS, CLASS_NAMES, IGNORE_INDEX, TEST_SCENES, PIXEL_SIZE_CM,
)
from chip_dataset import rgb_to_class_mask
from predict import load_model, predict_scene, class_mask_to_rgb
from zone0_analysis import (
    ZONE_0_FEET, ZONE_0_PIXELS, ZONE_1_FEET, ZONE_1_PIXELS,
    extract_class_mask, compute_zone0_violations, compute_stats,
)


def compute_accuracy_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """Compute per-class and overall accuracy between prediction and ground truth."""
    valid = gt_mask != IGNORE_INDEX
    overall_acc = (pred_mask[valid] == gt_mask[valid]).mean()

    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        if idx == IGNORE_INDEX:
            continue
        gt_c = (gt_mask == idx) & valid
        if gt_c.sum() == 0:
            continue
        correct = (pred_mask[gt_c] == idx).sum()
        per_class[name] = correct / gt_c.sum()

    return overall_acc, per_class


def run_zone0_on_mask(class_mask: np.ndarray):
    """Run Zone 0 analysis on a class index mask (from either GT or ML).

    Returns building_mask, vegetation_mask, zone0_violations, zone1_violations, stats.
    """
    # Convert class mask to RGB so we can reuse zone0_analysis.extract_class_mask
    # which expects RGB. Or we can directly create boolean masks.
    building_mask = (class_mask == CLASS_NAMES.index("BUILDING"))
    vegetation_mask = (class_mask == CLASS_NAMES.index("VEGETATION"))

    _, zone0_violations, zone1_violations = compute_zone0_violations(
        building_mask, vegetation_mask
    )

    stats, _ = compute_stats(
        building_mask, vegetation_mask, zone0_violations, zone1_violations
    )

    return building_mask, vegetation_mask, zone0_violations, zone1_violations, stats


def create_report_figure(
    scene_id: str,
    ortho: np.ndarray,
    pred_rgb: np.ndarray,
    pred_z0: np.ndarray,
    pred_z1: np.ndarray,
    pred_bldg: np.ndarray,
    pred_stats: dict,
    output_path: str,
):
    """Create a user-friendly 3-panel vertical report (no ground truth)."""

    h, w = pred_bldg.shape
    coords = np.argwhere(pred_bldg)
    if len(coords) > 0:
        cy, cx = coords.mean(axis=0).astype(int)
    else:
        cy, cx = h // 2, w // 2

    crop_size = 2000
    y1 = max(0, cy - crop_size // 2)
    y2 = min(h, y1 + crop_size)
    x1 = max(0, cx - crop_size // 2)
    x2 = min(w, x1 + crop_size)

    fig, axes = plt.subplots(3, 1, figsize=(10, 28))
    fig.suptitle(
        "Automated Zone 0 Defensible Space Analysis\n"
        f"Drone imagery at {PIXEL_SIZE_CM} cm/pixel resolution",
        fontsize=16, fontweight="bold", y=0.98,
    )

    # Panel 1: Raw orthomosaic
    ax = axes[0]
    ax.imshow(ortho[y1:y2, x1:x2, :3])
    ax.set_title("Drone Orthomosaic", fontsize=13, fontweight="bold", pad=10)
    ax.axis("off")

    # Panel 2: ML segmentation
    ax = axes[1]
    ax.imshow(pred_rgb[y1:y2, x1:x2])
    ax.set_title("ML Semantic Segmentation", fontsize=13, fontweight="bold", pad=10)
    display_names = {"BUILDING": "Building", "CLUTTER": "Clutter", "VEGETATION": "Vegetation",
                     "WATER": "Water", "GROUND": "Ground", "CAR": "Car"}
    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_COLORS[n]) / 255, label=display_names.get(n, n))
        for n in CLASS_NAMES if n != "IGNORE"
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9,
              framealpha=0.9, edgecolor="gray")
    ax.axis("off")

    # Panel 3: Zone 0 compliance map
    ax = axes[2]
    ortho_crop = ortho[y1:y2, x1:x2, :3]
    base = ortho_crop.copy().astype(float) / 255 * 0.5

    z0_crop = pred_z0[y1:y2, x1:x2]
    z1_crop = pred_z1[y1:y2, x1:x2]
    bldg_crop = pred_bldg[y1:y2, x1:x2]

    base[z1_crop] = [1.0, 0.85, 0.0]
    base[z0_crop] = [1.0, 0.0, 0.0]
    base[bldg_crop] = [0.2, 0.4, 1.0]

    ax.imshow(base)
    ax.set_title("Zone 0 Compliance Results", fontsize=13, fontweight="bold", pad=10)

    legend_patches = [
        mpatches.Patch(color="red", label=f"Zone 0 violation (0\u2013{ZONE_0_FEET} ft)"),
        mpatches.Patch(color=(1.0, 0.85, 0.0), label=f"Zone 1 vegetation ({ZONE_0_FEET}\u2013{ZONE_1_FEET} ft)"),
        mpatches.Patch(color=(0.2, 0.4, 1.0), label="Building footprint"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9,
              framealpha=0.9, edgecolor="gray")
    ax.axis("off")

    # Stats box
    px_to_sqm = (PIXEL_SIZE_CM / 100) ** 2
    z0_sqm = pred_stats["zone0_violation_sqft"] / 10.764
    stats_text = (
        f"Buildings detected: ~{pred_stats['building_count_approx']}\n"
        f"Zone 0 violations: {pred_stats['zone0_violation_sqft']:,.0f} sq ft ({z0_sqm:,.0f} sq m)\n"
        f"Zone 1 vegetation: {pred_stats['zone1_vegetation_sqft']:,.0f} sq ft"
    )
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment="bottom", fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray"))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nReport figure saved to: {output_path}")
    plt.close()


def create_comparison_figure(
    scene_id: str,
    ortho: np.ndarray,
    gt_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    gt_z0: np.ndarray,
    gt_z1: np.ndarray,
    gt_bldg: np.ndarray,
    pred_z0: np.ndarray,
    pred_z1: np.ndarray,
    pred_bldg: np.ndarray,
    gt_stats: dict,
    pred_stats: dict,
    accuracy: float,
    per_class_acc: dict,
    output_path: str,
):
    """Create a 2x3 comparison figure: GT vs ML predictions."""

    # Find a crop region centered on buildings
    h, w = gt_bldg.shape
    coords = np.argwhere(gt_bldg)
    if len(coords) > 0:
        cy, cx = coords.mean(axis=0).astype(int)
    else:
        cy, cx = h // 2, w // 2

    crop_size = 2000
    y1 = max(0, cy - crop_size // 2)
    y2 = min(h, y1 + crop_size)
    x1 = max(0, cx - crop_size // 2)
    x2 = min(w, x1 + crop_size)

    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    fig.suptitle(
        f"Zone 0 Compliance Pipeline — {scene_id}\n"
        f"Pixel Accuracy: {accuracy*100:.1f}% | "
        f"Zone 0 = {ZONE_0_FEET} ft ({ZONE_0_PIXELS} px)",
        fontsize=14, fontweight="bold",
    )

    # --- Row 1: Labels ---
    # (0,0) Raw ortho
    ax = axes[0, 0]
    ax.imshow(ortho[y1:y2, x1:x2, :3])
    ax.set_title("Raw Orthomosaic (10 cm/pixel)")
    ax.axis("off")

    # (0,1) Ground truth labels
    ax = axes[0, 1]
    ax.imshow(gt_rgb[y1:y2, x1:x2])
    ax.set_title("Ground Truth Labels")
    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_COLORS[n]) / 255, label=n)
        for n in CLASS_NAMES if n != "IGNORE"
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=7)
    ax.axis("off")

    # (0,2) ML predicted labels
    ax = axes[0, 2]
    ax.imshow(pred_rgb[y1:y2, x1:x2])
    ax.set_title("ML Predicted Labels")
    acc_lines = [f"{n}: {a*100:.0f}%" for n, a in per_class_acc.items()]
    acc_text = "\n".join(acc_lines)
    ax.text(0.02, 0.02, acc_text, transform=ax.transAxes, fontsize=7,
            verticalalignment="bottom", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    ax.axis("off")

    # --- Row 2: Zone 0 violations ---
    def draw_zone0(ax, z0, z1, bldg, ortho_crop, title, stats):
        base = ortho_crop.copy().astype(float) / 255 * 0.5
        base[z0] = [1.0, 0.0, 0.0]
        base[z1] = [1.0, 1.0, 0.0]
        base[bldg] = [0.2, 0.4, 1.0]
        ax.imshow(base)
        ax.set_title(title)
        legend_patches = [
            mpatches.Patch(color="red", label=f"Zone 0 (0-{ZONE_0_FEET} ft)"),
            mpatches.Patch(color="yellow", label=f"Zone 1 ({ZONE_0_FEET}-{ZONE_1_FEET} ft)"),
            mpatches.Patch(color=(0.2, 0.4, 1.0), label="Building"),
        ]
        ax.legend(handles=legend_patches, loc="lower right", fontsize=7)
        stats_text = (
            f"Buildings: ~{stats['building_count_approx']}\n"
            f"Zone 0: {stats['zone0_violation_sqft']:,.0f} sqft\n"
            f"Vegetation: {stats['total_vegetation_sqft']:,.0f} sqft"
        )
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=8,
                verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
        ax.axis("off")

    ortho_crop = ortho[y1:y2, x1:x2, :3]

    # (1,0) — empty, add summary text
    ax = axes[1, 0]
    ax.axis("off")
    summary = (
        f"COMPLIANCE COMPARISON\n"
        f"{'='*35}\n\n"
        f"{'Metric':<25s} {'GT':>10s} {'ML':>10s}\n"
        f"{'-'*45}\n"
        f"{'Buildings':<25s} {gt_stats['building_count_approx']:>10d} {pred_stats['building_count_approx']:>10d}\n"
        f"{'Building area (sqft)':<25s} {gt_stats['building_area_sqft']:>10,.0f} {pred_stats['building_area_sqft']:>10,.0f}\n"
        f"{'Total vegetation (sqft)':<25s} {gt_stats['total_vegetation_sqft']:>10,.0f} {pred_stats['total_vegetation_sqft']:>10,.0f}\n"
        f"{'Zone 0 violations (sqft)':<25s} {gt_stats['zone0_violation_sqft']:>10,.0f} {pred_stats['zone0_violation_sqft']:>10,.0f}\n"
        f"{'Zone 1 vegetation (sqft)':<25s} {gt_stats['zone1_vegetation_sqft']:>10,.0f} {pred_stats['zone1_vegetation_sqft']:>10,.0f}\n"
        f"\n{'Pixel accuracy':<25s} {accuracy*100:>9.1f}%\n"
    )
    if gt_stats['zone0_violation_sqft'] > 0:
        z0_ratio = pred_stats['zone0_violation_sqft'] / gt_stats['zone0_violation_sqft']
        summary += f"{'Z0 detection ratio':<25s} {z0_ratio:>9.1%}\n"
    ax.text(0.05, 0.95, summary, transform=ax.transAxes, fontsize=9,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    # (1,1) GT Zone 0
    draw_zone0(
        axes[1, 1],
        gt_z0[y1:y2, x1:x2], gt_z1[y1:y2, x1:x2], gt_bldg[y1:y2, x1:x2],
        ortho_crop, "Zone 0 — Ground Truth", gt_stats,
    )

    # (1,2) ML Zone 0
    draw_zone0(
        axes[1, 2],
        pred_z0[y1:y2, x1:x2], pred_z1[y1:y2, x1:x2], pred_bldg[y1:y2, x1:x2],
        ortho_crop, "Zone 0 — ML Prediction", pred_stats,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nComparison figure saved to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="End-to-end Zone 0 compliance pipeline")
    parser.add_argument("--scene", type=str, default=TEST_SCENES[0],
                        help=f"Scene ID (default: {TEST_SCENES[0]})")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(CHECKPOINT_DIR, "best_model.pth"))
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Step 1: Load model
    print("\n--- Step 1: Load trained model ---")
    model = load_model(args.checkpoint, device)

    # Step 2: Load scene
    print("\n--- Step 2: Load scene ---")
    Image.MAX_IMAGE_PIXELS = None
    ortho_path = Path(DATASET_DIR) / "images" / f"{args.scene}-ortho.tif"
    label_path = Path(DATASET_DIR) / "labels" / f"{args.scene}-label.png"

    ortho = np.array(Image.open(ortho_path))[:, :, :3]
    gt_label_rgb = np.array(Image.open(label_path))[:, :, :3]
    gt_mask = rgb_to_class_mask(gt_label_rgb)
    print(f"  Scene: {args.scene}")
    print(f"  Dimensions: {ortho.shape[1]}x{ortho.shape[0]}")

    # Step 3: Run ML inference
    print("\n--- Step 3: ML inference ---")
    pred_mask = predict_scene(model, ortho, device)
    pred_rgb = class_mask_to_rgb(pred_mask)

    # Step 4: Accuracy metrics
    print("\n--- Step 4: Accuracy metrics ---")
    accuracy, per_class_acc = compute_accuracy_metrics(pred_mask, gt_mask)
    print(f"  Overall pixel accuracy: {accuracy*100:.1f}%")
    for name, acc in per_class_acc.items():
        print(f"    {name:12s}: {acc*100:.1f}%")

    # Step 5: Zone 0 analysis on both GT and ML masks
    print("\n--- Step 5: Zone 0 analysis ---")
    gt_bldg, gt_veg, gt_z0, gt_z1, gt_stats = run_zone0_on_mask(gt_mask)
    pred_bldg, pred_veg, pred_z0, pred_z1, pred_stats = run_zone0_on_mask(pred_mask)

    print(f"\n  {'Metric':<30s} {'GT':>12s} {'ML':>12s}")
    print(f"  {'-'*54}")
    print(f"  {'Buildings':<30s} {gt_stats['building_count_approx']:>12d} {pred_stats['building_count_approx']:>12d}")
    print(f"  {'Zone 0 violations (sqft)':<30s} {gt_stats['zone0_violation_sqft']:>12,.0f} {pred_stats['zone0_violation_sqft']:>12,.0f}")
    print(f"  {'Zone 1 vegetation (sqft)':<30s} {gt_stats['zone1_vegetation_sqft']:>12,.0f} {pred_stats['zone1_vegetation_sqft']:>12,.0f}")

    # Step 6: Generate report figures
    print("\n--- Step 6: Generate figures ---")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # User-friendly report (no ground truth)
    report_path = Path(args.output_dir) / f"{args.scene}-zone0-report.png"
    create_report_figure(
        scene_id=args.scene,
        ortho=ortho,
        pred_rgb=pred_rgb,
        pred_z0=pred_z0, pred_z1=pred_z1, pred_bldg=pred_bldg,
        pred_stats=pred_stats,
        output_path=str(report_path),
    )

    # Engineering comparison (GT vs ML)
    comparison_path = Path(args.output_dir) / f"{args.scene}-zone0-comparison.png"
    create_comparison_figure(
        scene_id=args.scene,
        ortho=ortho,
        gt_rgb=gt_label_rgb,
        pred_rgb=pred_rgb,
        gt_z0=gt_z0, gt_z1=gt_z1, gt_bldg=gt_bldg,
        pred_z0=pred_z0, pred_z1=pred_z1, pred_bldg=pred_bldg,
        gt_stats=gt_stats, pred_stats=pred_stats,
        accuracy=accuracy, per_class_acc=per_class_acc,
        output_path=str(comparison_path),
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
