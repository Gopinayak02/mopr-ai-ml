# D:\SVAM\scripts\07a_precrop_tifs.py
# Pre-crops each village TIF to building polygon bounding box + buffer
# Reduces large TIFs from GB to small manageable crops
# Run BEFORE 07_sam2_inference.py
#
# Run: (svamitva) D:\SVAM> python scripts\07a_precrop_tifs.py

import os
import numpy as np
import rasterio
import rasterio.features
import geopandas as gpd
from rasterio.windows import from_bounds

BASE     = r"D:\SVAM"
DATA_DIR = os.path.join(BASE, "organised_data")
CROP_DIR = os.path.join(BASE, "processed", "cropped_tifs")
os.makedirs(CROP_DIR, exist_ok=True)

BUFFER_M = 100  # 100 metre buffer around building extent

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — Pre-crop TIFs to building extent")
print("=" * 65)
print(f"  Buffer : {BUFFER_M}m around building polygons")
print(f"  Output : {CROP_DIR}")
print()

results = []

for village in VILLAGES:
    tif_path  = os.path.join(DATA_DIR, village, "orthophoto.tif")
    shp_path  = os.path.join(DATA_DIR, village, "buildings.shp")
    crop_path = os.path.join(CROP_DIR, f"{village}_crop.tif")

    # skip if already cropped
    if os.path.exists(crop_path):
        size_gb = os.path.getsize(crop_path) / 1e9
        print(f"  [{village}] already cropped ({size_gb:.2f}GB) — skipping")
        results.append((village, size_gb, "CACHED"))
        continue

    if not os.path.exists(tif_path) or not os.path.exists(shp_path):
        print(f"  [{village}] SKIP — missing files")
        continue

    print(f"  [{village}]")

    # load SHP and get building extent
    gdf = gpd.read_file(shp_path)

    with rasterio.open(tif_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        tif_bounds = src.bounds
        orig_gb   = os.path.getsize(tif_path) / 1e9

        # clip SHP to TIF bounds
        from shapely.geometry import box as shapely_box
        tif_geom = shapely_box(tif_bounds.left, tif_bounds.bottom,
                               tif_bounds.right, tif_bounds.top)
        gdf_clip = gdf[gdf.geometry.intersects(tif_geom)].copy()

        if len(gdf_clip) == 0:
            print(f"    SKIP — no building overlap")
            continue

        # get building bounding box + buffer
        bounds   = gdf_clip.total_bounds  # [minx, miny, maxx, maxy]
        crop_left   = max(bounds[0] - BUFFER_M, tif_bounds.left)
        crop_bottom = max(bounds[1] - BUFFER_M, tif_bounds.bottom)
        crop_right  = min(bounds[2] + BUFFER_M, tif_bounds.right)
        crop_top    = min(bounds[3] + BUFFER_M, tif_bounds.top)

        print(f"    Original  : {src.width}x{src.height}px  ({orig_gb:.2f}GB)")
        print(f"    Buildings : {len(gdf_clip)} polygons")
        print(f"    Crop box  : {crop_right-crop_left:.0f}m x {crop_top-crop_bottom:.0f}m")

        # compute pixel window from geographic bounds
        window = from_bounds(
            crop_left, crop_bottom, crop_right, crop_top,
            transform=src.transform
        )

        # read only the crop window — sequential, fast
        print(f"    Reading crop from disk ...")
        data = src.read(window=window)

        win_transform = src.window_transform(window)
        out_meta = src.meta.copy()
        out_meta.update({
            "height"   : data.shape[1],
            "width"    : data.shape[2],
            "transform": win_transform,
        })

        # save cropped TIF
        print(f"    Saving cropped TIF ...")
        with rasterio.open(crop_path, "w", **out_meta) as dst:
            dst.write(data)

        del data

    crop_gb = os.path.getsize(crop_path) / 1e9
    reduction = (1 - crop_gb/orig_gb) * 100
    print(f"    Cropped   : {crop_gb:.2f}GB  (reduced by {reduction:.0f}%)")
    results.append((village, crop_gb, f"OK -{reduction:.0f}%"))
    print()

# ── Summary ───────────────────────────────────────────────────
print("=" * 65)
print("  CROP SUMMARY")
print("=" * 65)
print(f"\n  {'Village':<22} {'Size (GB)':>10}  Status")
print("  " + "-" * 45)
total = 0
for village, size, status in results:
    print(f"  {village:<22} {size:>10.2f}  {status}")
    total += size

print(f"\n  Total cropped size : {total:.2f} GB")
print(f"  Crops saved to     : {CROP_DIR}")
print(f"\n  Next step: python scripts\\07b_yolo_on_crops.py")
print("\n" + "=" * 65 + "\n")
