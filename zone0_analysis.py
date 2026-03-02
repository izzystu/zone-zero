"""
Zone 0 Defensible Space Analysis - Proof of Concept

Uses the DroneDeploy segmentation dataset to demonstrate
detecting vegetation within 5 feet of building structures.

At 10 cm/pixel resolution, 5 feet = ~15 pixels.
"""

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import sys

# --- Configuration ---
DATASET_DIR = os.environ.get("ZONE0_DATASET_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
SCENE_ID = "1d4fbe33f3_F1BE1D4184INSPIRE"
PIXEL_SIZE_CM = 10  # 10 cm per pixel
ZONE_0_FEET = 5
ZONE_0_PIXELS = int(ZONE_0_FEET * 30.48 / PIXEL_SIZE_CM)  # 5 ft = 152.4 cm = ~15 pixels
ZONE_1_FEET = 30
ZONE_1_PIXELS = int(ZONE_1_FEET * 30.48 / PIXEL_SIZE_CM)  # 30 ft = ~91 pixels

# Label colors (RGB) from DroneDeploy config
COLORS = {
    "BUILDING":   (230, 25, 75),
    "CLUTTER":    (145, 30, 180),
    "VEGETATION": (60, 180, 75),
    "WATER":      (245, 130, 48),
    "GROUND":     (255, 255, 255),
    "CAR":        (0, 130, 200),
    "IGNORE":     (255, 0, 255),
}


def load_label_mask(scene_id):
    """Load the label PNG and return class masks."""
    path = os.path.join(DATASET_DIR, "labels", f"{scene_id}-label.png")
    print(f"Loading label: {path}")
    label_img = np.array(Image.open(path))  # shape: (H, W, 3)
    print(f"  Label dimensions: {label_img.shape[1]} x {label_img.shape[0]} pixels")
    print(f"  Ground coverage: {label_img.shape[1]*PIXEL_SIZE_CM/100:.0f}m x {label_img.shape[0]*PIXEL_SIZE_CM/100:.0f}m")
    return label_img


def extract_class_mask(label_img, class_name):
    """Extract a boolean mask for a given class from the RGB label image."""
    color = COLORS[class_name]
    return np.all(label_img == color, axis=2)


def compute_zone0_violations(building_mask, vegetation_mask):
    """
    Find vegetation pixels within Zone 0 distance of buildings.

    1. Compute distance transform from building edges
    2. Find vegetation pixels within the threshold distance
    """
    # Distance transform: for every non-building pixel, compute distance
    # to the nearest building pixel (in pixel units)
    distance_from_building = ndimage.distance_transform_edt(~building_mask)

    # Zone 0 violations: vegetation within 15 pixels (5 feet) of a building
    zone0_violations = vegetation_mask & (distance_from_building <= ZONE_0_PIXELS)

    # Zone 1 violations: vegetation within 91 pixels (30 feet) but outside Zone 0
    zone1_violations = vegetation_mask & (distance_from_building <= ZONE_1_PIXELS) & ~zone0_violations

    return distance_from_building, zone0_violations, zone1_violations


def compute_stats(building_mask, vegetation_mask, zone0_violations, zone1_violations):
    """Compute compliance statistics."""
    total_pixels = building_mask.shape[0] * building_mask.shape[1]
    building_pixels = np.sum(building_mask)
    veg_pixels = np.sum(vegetation_mask)
    z0_pixels = np.sum(zone0_violations)
    z1_pixels = np.sum(zone1_violations)

    # Convert pixel counts to square meters (each pixel = 0.1m x 0.1m = 0.01 sq m)
    px_to_sqm = (PIXEL_SIZE_CM / 100) ** 2
    px_to_sqft = px_to_sqm * 10.764

    stats = {
        "scene_area_sqm": total_pixels * px_to_sqm,
        "building_count_approx": 0,  # filled below
        "building_area_sqft": building_pixels * px_to_sqft,
        "total_vegetation_sqft": veg_pixels * px_to_sqft,
        "zone0_violation_sqft": z0_pixels * px_to_sqft,
        "zone1_vegetation_sqft": z1_pixels * px_to_sqft,
        "zone0_violation_pixels": z0_pixels,
    }

    # Count approximate number of buildings using connected components
    labeled_buildings, num_buildings = ndimage.label(building_mask)
    stats["building_count_approx"] = num_buildings

    return stats, labeled_buildings


def create_visualization(label_img, ortho_img, building_mask, vegetation_mask,
                         zone0_violations, zone1_violations, distance_from_building,
                         stats, output_path):
    """Create a multi-panel visualization of the analysis."""

    # Work on a cropped region to make it visually clear
    # Find a region with buildings and vegetation nearby
    h, w = building_mask.shape

    # Find the center of mass of buildings for a good crop region
    building_coords = np.argwhere(building_mask)
    if len(building_coords) > 0:
        cy, cx = building_coords.mean(axis=0).astype(int)
    else:
        cy, cx = h // 2, w // 2

    # Crop to a 2000x2000 region (200m x 200m) centered on buildings
    crop_size = 2000
    y1 = max(0, cy - crop_size // 2)
    y2 = min(h, y1 + crop_size)
    x1 = max(0, cx - crop_size // 2)
    x2 = min(w, x1 + crop_size)

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle(f"Zone 0 Defensible Space Analysis\n"
                 f"Scene: {SCENE_ID} | Resolution: {PIXEL_SIZE_CM} cm/pixel | "
                 f"Zone 0 = {ZONE_0_FEET} ft ({ZONE_0_PIXELS} px)",
                 fontsize=14, fontweight="bold")

    # Panel 1: Original drone orthomosaic
    ax1 = axes[0, 0]
    ax1.imshow(ortho_img[y1:y2, x1:x2, :3])  # RGB only (drop alpha)
    ax1.set_title("1. Drone Orthomosaic (10 cm/pixel)")
    ax1.axis("off")

    # Panel 2: Semantic segmentation (label mask)
    ax2 = axes[0, 1]
    ax2.imshow(label_img[y1:y2, x1:x2])
    ax2.set_title("2. Semantic Segmentation Labels")
    legend_patches = [
        mpatches.Patch(color=np.array(c)/255, label=name)
        for name, c in COLORS.items() if name != "IGNORE"
    ]
    ax2.legend(handles=legend_patches, loc="lower right", fontsize=8)
    ax2.axis("off")

    # Panel 3: Distance from buildings with zone overlays
    ax3 = axes[1, 0]
    dist_crop = distance_from_building[y1:y2, x1:x2].copy()
    dist_display = np.clip(dist_crop, 0, ZONE_1_PIXELS * 1.5)
    ax3.imshow(dist_display, cmap="YlOrRd_r")
    # Overlay building outlines
    from scipy.ndimage import binary_dilation, binary_erosion
    building_crop = building_mask[y1:y2, x1:x2]
    building_outline = binary_dilation(building_crop, iterations=2) & ~building_crop
    ax3.imshow(np.where(building_outline, 1, np.nan)[..., None].repeat(3, axis=2),
               alpha=0.8)
    ax3.set_title(f"3. Distance from Buildings\n(darker = closer)")
    ax3.axis("off")

    # Panel 4: Zone 0 violations highlighted
    ax4 = axes[1, 1]
    # Start with a dimmed version of the ortho
    base = ortho_img[y1:y2, x1:x2, :3].copy().astype(float) / 255 * 0.5

    # Highlight Zone 0 violations in RED
    z0_crop = zone0_violations[y1:y2, x1:x2]
    base[z0_crop] = [1.0, 0.0, 0.0]  # bright red

    # Highlight Zone 1 vegetation in YELLOW
    z1_crop = zone1_violations[y1:y2, x1:x2]
    base[z1_crop] = [1.0, 1.0, 0.0]  # yellow

    # Show buildings in BLUE
    base[building_crop] = [0.2, 0.4, 1.0]  # blue

    ax4.imshow(base)
    ax4.set_title(f"4. Zone 0 Violations\n"
                  f"RED = vegetation within {ZONE_0_FEET} ft | "
                  f"YELLOW = vegetation within {ZONE_1_FEET} ft")
    legend_patches = [
        mpatches.Patch(color="red", label=f"Zone 0 violation (0-{ZONE_0_FEET} ft)"),
        mpatches.Patch(color="yellow", label=f"Zone 1 vegetation ({ZONE_0_FEET}-{ZONE_1_FEET} ft)"),
        mpatches.Patch(color=(0.2, 0.4, 1.0), label="Building footprint"),
    ]
    ax4.legend(handles=legend_patches, loc="lower right", fontsize=9)
    ax4.axis("off")

    # Add stats text
    fig.text(0.5, 0.02,
             f"Buildings: ~{stats['building_count_approx']} | "
             f"Zone 0 Violations: {stats['zone0_violation_sqft']:,.0f} sq ft | "
             f"Total Vegetation: {stats['total_vegetation_sqft']:,.0f} sq ft",
             ha="center", fontsize=12, style="italic",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nVisualization saved to: {output_path}")
    plt.close()


def main():
    print("=" * 60)
    print("ZONE 0 DEFENSIBLE SPACE ANALYSIS - POC")
    print("=" * 60)
    print(f"\nZone 0 distance: {ZONE_0_FEET} feet = {ZONE_0_PIXELS} pixels at {PIXEL_SIZE_CM} cm/px")
    print(f"Zone 1 distance: {ZONE_1_FEET} feet = {ZONE_1_PIXELS} pixels at {PIXEL_SIZE_CM} cm/px")

    # Step 1: Load the label mask
    print("\n--- Step 1: Load label mask ---")
    label_img = load_label_mask(SCENE_ID)

    # Step 2: Extract building and vegetation masks
    print("\n--- Step 2: Extract class masks ---")
    building_mask = extract_class_mask(label_img, "BUILDING")
    vegetation_mask = extract_class_mask(label_img, "VEGETATION")
    ground_mask = extract_class_mask(label_img, "GROUND")
    print(f"  Building pixels:   {np.sum(building_mask):>12,} ({np.mean(building_mask)*100:.1f}%)")
    print(f"  Vegetation pixels: {np.sum(vegetation_mask):>12,} ({np.mean(vegetation_mask)*100:.1f}%)")
    print(f"  Ground pixels:     {np.sum(ground_mask):>12,} ({np.mean(ground_mask)*100:.1f}%)")

    # Step 3: Compute Zone 0 violations
    print("\n--- Step 3: Compute distance transform & zone violations ---")
    distance_from_building, zone0_violations, zone1_violations = compute_zone0_violations(
        building_mask, vegetation_mask
    )
    print(f"  Zone 0 violation pixels: {np.sum(zone0_violations):>10,}")
    print(f"  Zone 1 vegetation pixels: {np.sum(zone1_violations):>10,}")

    # Step 4: Compute statistics
    print("\n--- Step 4: Compliance statistics ---")
    stats, labeled_buildings = compute_stats(
        building_mask, vegetation_mask, zone0_violations, zone1_violations
    )
    print(f"  Approximate buildings:     {stats['building_count_approx']}")
    print(f"  Building area:             {stats['building_area_sqft']:,.0f} sq ft")
    print(f"  Total vegetation:          {stats['total_vegetation_sqft']:,.0f} sq ft")
    print(f"  Zone 0 violations:         {stats['zone0_violation_sqft']:,.0f} sq ft")
    print(f"  Zone 1 vegetation:         {stats['zone1_vegetation_sqft']:,.0f} sq ft")

    if stats['total_vegetation_sqft'] > 0:
        pct = stats['zone0_violation_sqft'] / stats['total_vegetation_sqft'] * 100
        print(f"  % of vegetation in Zone 0: {pct:.1f}%")

    # Step 5: Visualize
    print("\n--- Step 5: Generate visualization ---")
    ortho_path = os.path.join(DATASET_DIR, "images", f"{SCENE_ID}-ortho.tif")
    print(f"Loading orthomosaic: {ortho_path}")

    # Increase PIL limit for large images
    Image.MAX_IMAGE_PIXELS = None
    ortho_img = np.array(Image.open(ortho_path))

    output_path = os.path.join(os.path.dirname(__file__), "zone0_analysis_result.png")
    create_visualization(
        label_img, ortho_img, building_mask, vegetation_mask,
        zone0_violations, zone1_violations, distance_from_building,
        stats, output_path
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
