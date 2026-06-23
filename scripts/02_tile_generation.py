# D:\SVAM\scripts\02_tile_generation.py
# Cuts all 10 village TIFs into 512x512 tiles with 128px stride
# Burns building shapefiles into binary masks per tile
# Filters empty tiles (< 1% building pixels)
# Saves metadata CSV for back-projection to GeoJSON later
#
# Run: (svamitva) D:\SVAM> python scripts\02_tile_generation.py

import os
import csv
import cv2
import numpy as np
import rasterio
import rasterio.features
import rasterio.transform
import geopandas as gpd
from rasterio.windows import Window
from shapely.geometry import box
from tqdm import tqdm

BASE     = r"D:\SVAM"
DATA_DIR = os.path.join(BASE, "organised_data")
OUT_IMG  = os.path.join(BASE, "processed", "tiles", "images")
OUT_MASK = os.path.join(BASE, "processed", "tiles", "masks")
META_DIR = os.path.join(BASE, "processed", "tile_metadata")

os.makedirs(OUT_IMG,  exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────
TILE_SIZE    = 512    # pixels
STRIDE       = 128    # pixels  →  75% overlap
MIN_BUILDING = 0.01   # skip tile if < 1% building pixels
MIN_VALID    = 0.50   # skip tile if > 50% black/nodata pixels
BANDS        = [1, 2, 3]  # RGB only — drop NIR (band 4)

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — Tile Generation")
print("=" * 65)
print(f"  Villages     : {len(VILLAGES)}")
print(f"  Tile size    : {TILE_SIZE} x {TILE_SIZE} px")
print(f"  Stride       : {STRIDE} px  ({int((1-STRIDE/TILE_SIZE)*100)}% overlap)")
print(f"  Min building : {MIN_BUILDING*100:.0f}% of tile pixels")
print(f"  Min valid    : {MIN_VALID*100:.0f}% non-black pixels")
print()

meta_rows         = []
total_saved       = 0
total_skip_empty  = 0
total_skip_nodata = 0
village_stats     = []

for village in VILLAGES:
    vdir     = os.path.join(DATA_DIR, village)
    tif_path = os.path.join(vdir, "orthophoto.tif")
    shp_path = os.path.join(vdir, "buildings.shp")

    print(f"  [{village}]")

    if not os.path.exists(tif_path):
        print(f"    SKIP — orthophoto.tif not found\n")
        continue
    if not os.path.exists(shp_path):
        print(f"    SKIP — buildings.shp not found\n")
        continue

    # ── Load and clip shapefile to TIF extent ─────────────────
    gdf = gpd.read_file(shp_path)
    print(f"    SHP loaded  : {len(gdf)} building polygons")

    with rasterio.open(tif_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)

        print(f"    TIF dims    : {width} x {height} px  |  EPSG:{epsg}  |  res:{res_m:.4f}m")

        # clip SHP to TIF bounding box
        tif_bounds = src.bounds
        tif_box    = box(tif_bounds.left, tif_bounds.bottom,
                         tif_bounds.right, tif_bounds.top)
        gdf_clip   = gdf[gdf.geometry.intersects(tif_box)].copy()
        print(f"    SHP clipped : {len(gdf_clip)} polygons overlap TIF")

        if len(gdf_clip) == 0:
            print(f"    WARNING: 0 building polygons overlap TIF — skipping\n")
            village_stats.append({
                "village": village, "saved": 0,
                "skip_empty": 0, "skip_nodata": 0, "status": "NO_OVERLAP"
            })
            continue

        # ── Rasterize buildings → full-village binary mask ────
        print(f"    Rasterizing building polygons ...")
        shapes = [(geom, 1) for geom in gdf_clip.geometry if geom is not None]
        full_mask = rasterio.features.rasterize(
            shapes,
            out_shape   = (height, width),
            transform   = transform,
            fill        = 0,
            dtype       = np.uint8,
            all_touched = False,
        )

        bldg_px    = int(full_mask.sum())
        total_px   = width * height
        bldg_pct   = bldg_px / total_px * 100
        print(f"    Building px : {bldg_px:,} / {total_px:,}  ({bldg_pct:.2f}%)")

        if bldg_px == 0:
            print(f"    WARNING: Rasterization = 0 building pixels — check SHP alignment\n")
            village_stats.append({
                "village": village, "saved": 0,
                "skip_empty": 0, "skip_nodata": 0, "status": "ZERO_MASK"
            })
            continue

        # ── Tile loop ─────────────────────────────────────────
        n_cols      = (width  - TILE_SIZE) // STRIDE + 1
        n_rows      = (height - TILE_SIZE) // STRIDE + 1
        total_tiles = n_cols * n_rows

        print(f"    Grid        : {n_cols} cols x {n_rows} rows = {total_tiles:,} candidates")

        saved        = 0
        skip_empty   = 0
        skip_nodata  = 0

        pbar = tqdm(
            total   = total_tiles,
            desc    = f"    {village}",
            unit    = "tile",
            ncols   = 68,
            leave   = True,
        )

        for row_idx in range(n_rows):
            for col_idx in range(n_cols):

                x_off = col_idx * STRIDE
                y_off = row_idx * STRIDE

                # safety — skip if tile goes beyond TIF edge
                if x_off + TILE_SIZE > width or y_off + TILE_SIZE > height:
                    pbar.update(1)
                    continue

                # ── Check mask tile first (cheap) ──────────────
                mask_tile = full_mask[
                    y_off : y_off + TILE_SIZE,
                    x_off : x_off + TILE_SIZE,
                ]
                bldg_frac = float(mask_tile.sum()) / (TILE_SIZE * TILE_SIZE)

                if bldg_frac < MIN_BUILDING:
                    skip_empty += 1
                    pbar.update(1)
                    continue

                # ── Read image tile (only if mask passed) ──────
                window   = Window(x_off, y_off, TILE_SIZE, TILE_SIZE)
                img_tile = src.read(BANDS, window=window)  # (3, H, W)

                # check nodata
                valid_frac = float(np.count_nonzero(
                    img_tile.sum(axis=0)
                )) / (TILE_SIZE * TILE_SIZE)

                if valid_frac < MIN_VALID:
                    skip_nodata += 1
                    pbar.update(1)
                    continue

                # ── Build filename ──────────────────────────────
                tile_name = f"{village}_r{row_idx:05d}_c{col_idx:05d}"

                # ── Save RGB image as PNG ───────────────────────
                img_hw  = np.transpose(img_tile, (1, 2, 0))  # HWC
                img_bgr = img_hw[:, :, ::-1].copy()          # RGB→BGR for cv2
                cv2.imwrite(
                    os.path.join(OUT_IMG, tile_name + ".png"),
                    img_bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, 3]
                )

                # ── Save binary mask as PNG ─────────────────────
                cv2.imwrite(
                    os.path.join(OUT_MASK, tile_name + ".png"),
                    (mask_tile * 255).astype(np.uint8),
                    [cv2.IMWRITE_PNG_COMPRESSION, 3]
                )

                # ── Tile geographic origin (top-left corner) ───
                origin_x, origin_y = rasterio.transform.xy(
                    transform, y_off, x_off, offset="ul"
                )

                # ── Metadata row ────────────────────────────────
                meta_rows.append({
                    "tile_name"   : tile_name,
                    "village"     : village,
                    "epsg"        : epsg,
                    "row"         : row_idx,
                    "col"         : col_idx,
                    "x_off_px"   : x_off,
                    "y_off_px"   : y_off,
                    "origin_x"   : round(float(origin_x), 4),
                    "origin_y"   : round(float(origin_y), 4),
                    "tile_size_px": TILE_SIZE,
                    "res_m"      : round(res_m, 6),
                    "bldg_frac"  : round(bldg_frac, 4),
                })

                saved += 1
                pbar.update(1)

        pbar.close()

        total_saved       += saved
        total_skip_empty  += skip_empty
        total_skip_nodata += skip_nodata

        print(f"    Saved       : {saved:,} tiles")
        print(f"    Skip empty  : {skip_empty:,}  |  skip nodata: {skip_nodata:,}")

        village_stats.append({
            "village"    : village,
            "saved"      : saved,
            "skip_empty" : skip_empty,
            "skip_nodata": skip_nodata,
            "status"     : "OK",
        })

    print()

# ── Save metadata CSV ──────────────────────────────────────────
meta_path = os.path.join(META_DIR, "tile_metadata.csv")
if meta_rows:
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=meta_rows[0].keys())
        writer.writeheader()
        writer.writerows(meta_rows)
    print(f"  Metadata CSV : {meta_path}")
    print(f"  Total rows   : {len(meta_rows):,}")

# ── Final summary ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("  TILE GENERATION SUMMARY")
print("=" * 65)
print(f"\n  {'Village':<22} {'Saved':>8} {'SkipEmpty':>10} {'SkipNodata':>11}  Status")
print("  " + "-" * 60)
for s in village_stats:
    print(f"  {s['village']:<22} {s['saved']:>8,} {s['skip_empty']:>10,} {s['skip_nodata']:>11,}  {s['status']}")

print(f"\n  Total tiles saved  : {total_saved:,}")
print(f"  Total skip empty   : {total_skip_empty:,}")
print(f"  Total skip nodata  : {total_skip_nodata:,}")
print(f"\n  Images  → {OUT_IMG}")
print(f"  Masks   → {OUT_MASK}")
print(f"  Metadata→ {meta_path}")
print(f"\n  Next step: python scripts\\03_train_test_split.py")
print("\n" + "=" * 65 + "\n")
