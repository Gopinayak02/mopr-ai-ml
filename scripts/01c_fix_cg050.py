# D:\SVAM\scripts\01c_fix_cg05.py
# Special handler for cg_village_05 — 34GB district-level ortho
# Strategy: crop TIF to building shapefile extent first,
#           then reproject the small cropped TIF to UTM
# Much faster than reprojecting the full 34GB file
#
# Run: (svamitva) D:\SVAM> python scripts\01c_fix_cg05.py

import os
import shutil
import numpy as np
import rasterio
import rasterio.mask
import geopandas as gpd
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box

VDIR     = r"D:\SVAM\organised_data\cg_village_05"
TIF_SRC  = os.path.join(VDIR, "orthophoto.tif")
SHP_SRC  = os.path.join(VDIR, "buildings.shp")

TIF_CROP   = os.path.join(VDIR, "orthophoto_cropped.tif")
TIF_FINAL  = os.path.join(VDIR, "orthophoto_utm.tif")
SHP_REPROJ = os.path.join(VDIR, "buildings_reproj.shp")

TARGET_EPSG = 32644

print("\n" + "=" * 65)
print("  cg_village_05 — Crop + Reproject Fix")
print("=" * 65)

# ── Step 1: Check current state ───────────────────────────────
print("\n[STEP 1] Checking current file state ...")

# clean up any stuck partial output from last run
for f in os.listdir(VDIR):
    if "reproj" in f and not "backup" in f:
        fp = os.path.join(VDIR, f)
        print(f"  Removing stuck partial file: {f}")
        os.remove(fp)

# check TIF CRS
with rasterio.open(TIF_SRC) as src:
    tif_epsg = src.crs.to_epsg()
    tif_bounds = src.bounds
    tif_crs = src.crs
    print(f"  TIF CRS    : EPSG:{tif_epsg}")
    print(f"  TIF size   : {os.path.getsize(TIF_SRC)/1e9:.2f} GB")
    print(f"  TIF dims   : {src.width} x {src.height} px")
    print(f"  TIF bounds : {tif_bounds}")

# check SHP CRS
gdf = gpd.read_file(SHP_SRC)
shp_epsg = gdf.crs.to_epsg()
print(f"  SHP CRS    : EPSG:{shp_epsg}")
print(f"  SHP feats  : {len(gdf)} building polygons")

# ── Step 2: Reproject SHP to match TIF CRS (3857) for cropping ─
print(f"\n[STEP 2] Reprojecting SHP to EPSG:{tif_epsg} for crop alignment ...")

if shp_epsg != tif_epsg:
    gdf_match = gdf.to_crs(epsg=tif_epsg)
    print(f"  SHP reprojected from EPSG:{shp_epsg} to EPSG:{tif_epsg}")
else:
    gdf_match = gdf
    print(f"  SHP already in EPSG:{tif_epsg}")

# ── Step 3: Get crop bounds from SHP extent + buffer ──────────
print(f"\n[STEP 3] Computing crop extent from building polygons ...")

shp_bounds = gdf_match.total_bounds  # [minx, miny, maxx, maxy]
# add 500m buffer in SHP CRS units (metres if UTM, or ~500 pixels if 3857)
buffer = 2000  # buffer in CRS units
crop_box = box(
    shp_bounds[0] - buffer,
    shp_bounds[1] - buffer,
    shp_bounds[2] + buffer,
    shp_bounds[3] + buffer,
)

print(f"  SHP bounds  : {shp_bounds}")
print(f"  Crop box    : {crop_box.bounds}")

# clip crop box to TIF bounds
tif_box = box(tif_bounds.left, tif_bounds.bottom, tif_bounds.right, tif_bounds.top)
crop_box = crop_box.intersection(tif_box)
print(f"  Final crop  : {crop_box.bounds}")

# ── Step 4: Crop TIF to building extent ───────────────────────
print(f"\n[STEP 4] Cropping 34GB TIF to building extent ...")
print(f"  Output: {TIF_CROP}")
print(f"  This should take 2-5 minutes ...")

with rasterio.open(TIF_SRC) as src:
    out_image, out_transform = rasterio.mask.mask(
        src,
        [crop_box.__geo_interface__],
        crop=True,
        all_touched=True,
    )
    out_meta = src.meta.copy()
    out_meta.update({
        "height"   : out_image.shape[1],
        "width"    : out_image.shape[2],
        "transform": out_transform,
    })
    with rasterio.open(TIF_CROP, "w", **out_meta) as dst:
        dst.write(out_image)

crop_size = os.path.getsize(TIF_CROP) / 1e9
print(f"  Cropped TIF size: {crop_size:.2f} GB")
print(f"  Crop done.")

# ── Step 5: Reproject cropped TIF to UTM ──────────────────────
print(f"\n[STEP 5] Reprojecting cropped TIF to EPSG:{TARGET_EPSG} ...")
print(f"  Input : {TIF_CROP} ({crop_size:.2f} GB)")
print(f"  Output: {TIF_FINAL}")

with rasterio.open(TIF_CROP) as src:
    dst_crs = rasterio.crs.CRS.from_epsg(TARGET_EPSG)
    transform, width, height = calculate_default_transform(
        src.crs, dst_crs, src.width, src.height, *src.bounds
    )
    kwargs = src.meta.copy()
    kwargs.update({
        "crs"      : dst_crs,
        "transform": transform,
        "width"    : width,
        "height"   : height,
    })
    print(f"  Output dims: {width} x {height} px")

    with rasterio.open(TIF_FINAL, "w", **kwargs) as dst:
        for i in range(1, src.count + 1):
            reproject(
                source        = rasterio.band(src, i),
                destination   = rasterio.band(dst, i),
                src_transform = src.transform,
                src_crs       = src.crs,
                dst_transform = transform,
                dst_crs       = dst_crs,
                resampling    = Resampling.bilinear,
            )
            print(f"  Band {i}/{src.count} done.")

final_size = os.path.getsize(TIF_FINAL) / 1e9
print(f"  Output size: {final_size:.2f} GB")
print(f"  Reproject done.")

# ── Step 6: Reproject SHP to UTM ──────────────────────────────
print(f"\n[STEP 6] Reprojecting buildings.shp to EPSG:{TARGET_EPSG} ...")

gdf_utm = gdf.to_crs(epsg=TARGET_EPSG)
gdf_utm.to_file(SHP_REPROJ)
print(f"  Features    : {len(gdf_utm)}")
print(f"  SHP reproject done.")

# ── Step 7: Replace originals ─────────────────────────────────
print(f"\n[STEP 7] Replacing originals with corrected files ...")

# backup original TIF
tif_backup = os.path.join(VDIR, "orthophoto_3857_original.tif")
if not os.path.exists(tif_backup):
    print(f"  Backing up original TIF → {os.path.basename(tif_backup)}")
    shutil.move(TIF_SRC, tif_backup)
else:
    print(f"  Backup already exists, removing old TIF ...")
    os.remove(TIF_SRC)

shutil.move(TIF_FINAL, TIF_SRC)
print(f"  orthophoto.tif replaced with UTM version.")

# remove cropped intermediate
os.remove(TIF_CROP)
print(f"  Intermediate crop file removed.")

# backup original SHP
for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
    orig = os.path.join(VDIR, f"buildings{ext}")
    backup = os.path.join(VDIR, f"buildings_3857_backup{ext}")
    reproj = os.path.join(VDIR, f"buildings_reproj{ext}")
    if os.path.exists(orig) and not os.path.exists(backup):
        shutil.move(orig, backup)
    elif os.path.exists(orig):
        os.remove(orig)
    if os.path.exists(reproj):
        shutil.move(reproj, orig)

print(f"  buildings.shp replaced with UTM version.")

# ── Step 8: Verify ────────────────────────────────────────────
print(f"\n[STEP 8] Verifying results ...")

with rasterio.open(TIF_SRC) as src:
    final_epsg = src.crs.to_epsg()
    print(f"  TIF EPSG   : {final_epsg} — {'PASS' if final_epsg == TARGET_EPSG else 'FAIL'}")
    print(f"  TIF dims   : {src.width} x {src.height}")
    print(f"  TIF size   : {os.path.getsize(TIF_SRC)/1e9:.2f} GB")

gdf_check = gpd.read_file(SHP_SRC)
shp_final_epsg = gdf_check.crs.to_epsg()
print(f"  SHP EPSG   : {shp_final_epsg} — {'PASS' if shp_final_epsg == TARGET_EPSG else 'FAIL'}")
print(f"  SHP feats  : {len(gdf_check)}")

print(f"""
  Files in cg_village_05:
    orthophoto.tif              ← new UTM (EPSG:32644) cropped TIF
    buildings.shp               ← new UTM (EPSG:32644) shapefile
    orthophoto_3857_original.tif← original 34GB backup (delete when happy)
    buildings_3857_backup.*     ← original SHP backup (delete when happy)

  Next step: python scripts\\01_crs_audit.py
""")
print("=" * 65 + "\n")
