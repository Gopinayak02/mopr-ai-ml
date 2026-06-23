# D:\SVAM\scripts\01c_fix_cg05.py
# Fixed version — uses windowed crop to avoid RAM overflow
# Crops 34GB TIF using rasterio window (no full load into RAM)
# Then reprojects the small cropped file to UTM
#
# Run: (svamitva) D:\SVAM> python scripts\01c_fix_cg05.py

import os
import shutil
import rasterio
import geopandas as gpd
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import from_bounds

VDIR       = r"D:\SVAM\organised_data\cg_village_05"
TIF_SRC    = os.path.join(VDIR, "orthophoto.tif")
SHP_SRC    = os.path.join(VDIR, "buildings.shp")
TIF_CROP   = os.path.join(VDIR, "orthophoto_cropped.tif")
TIF_FINAL  = os.path.join(VDIR, "orthophoto_utm.tif")
SHP_REPROJ = os.path.join(VDIR, "buildings_reproj.shp")
TARGET_EPSG = 32644

print("\n" + "=" * 65)
print("  cg_village_05 — Windowed Crop + Reproject Fix")
print("=" * 65)

# ── Step 1: Clean up any partial files ────────────────────────
print("\n[STEP 1] Cleaning up partial files ...")
for fname in ["orthophoto_reproj.tif", "orthophoto_cropped.tif", "orthophoto_utm.tif"]:
    fp = os.path.join(VDIR, fname)
    if os.path.exists(fp):
        os.remove(fp)
        print(f"  Removed: {fname}")

# check state
with rasterio.open(TIF_SRC) as src:
    tif_epsg   = src.crs.to_epsg()
    tif_bounds = src.bounds
    tif_crs    = src.crs
    tif_res    = src.res
    print(f"  TIF CRS  : EPSG:{tif_epsg}")
    print(f"  TIF size : {os.path.getsize(TIF_SRC)/1e9:.2f} GB")
    print(f"  TIF dims : {src.width} x {src.height} px")

gdf      = gpd.read_file(SHP_SRC)
shp_epsg = gdf.crs.to_epsg()
print(f"  SHP CRS  : EPSG:{shp_epsg}")
print(f"  SHP feats: {len(gdf)}")

# ── Step 2: Compute crop window from SHP bounds ───────────────
print(f"\n[STEP 2] Computing crop window from SHP extent ...")

# reproject SHP to match TIF CRS for window calculation
if shp_epsg != tif_epsg:
    gdf_match = gdf.to_crs(epsg=tif_epsg)
else:
    gdf_match = gdf

bounds = gdf_match.total_bounds  # [minx, miny, maxx, maxy]
buffer = 500  # units in EPSG:3857 (roughly 500m at this latitude)

crop_left   = max(bounds[0] - buffer, tif_bounds.left)
crop_bottom = max(bounds[1] - buffer, tif_bounds.bottom)
crop_right  = min(bounds[2] + buffer, tif_bounds.right)
crop_top    = min(bounds[3] + buffer, tif_bounds.top)

print(f"  SHP bounds   : {bounds}")
print(f"  Crop window  : left={crop_left:.2f} bottom={crop_bottom:.2f}")
print(f"                 right={crop_right:.2f} top={crop_top:.2f}")

# ── Step 3: Windowed crop — NO full RAM load ──────────────────
print(f"\n[STEP 3] Windowed crop of TIF (no RAM overflow) ...")
print(f"  Output: {TIF_CROP}")

with rasterio.open(TIF_SRC) as src:
    # convert geographic bounds → pixel window
    window = from_bounds(
        crop_left, crop_bottom, crop_right, crop_top,
        transform=src.transform
    )

    # read only the window — NOT the full TIF
    data = src.read(window=window)
    win_transform = src.window_transform(window)

    out_meta = src.meta.copy()
    out_meta.update({
        "height"   : data.shape[1],
        "width"    : data.shape[2],
        "transform": win_transform,
    })

    crop_gb = data.nbytes / 1e9
    print(f"  Window data  : {data.shape[1]} x {data.shape[2]} px")
    print(f"  Memory used  : {crop_gb:.2f} GB")

    with rasterio.open(TIF_CROP, "w", **out_meta) as dst:
        dst.write(data)

del data  # free RAM immediately
crop_size = os.path.getsize(TIF_CROP) / 1e9
print(f"  Cropped file : {crop_size:.2f} GB — done.")

# ── Step 4: Reproject cropped TIF to UTM ──────────────────────
print(f"\n[STEP 4] Reprojecting cropped TIF → EPSG:{TARGET_EPSG} ...")
print(f"  Input : {crop_size:.2f} GB")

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
    print(f"  Output dims  : {width} x {height} px")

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
print(f"  Output size  : {final_size:.2f} GB — done.")

# remove intermediate crop
os.remove(TIF_CROP)
print(f"  Crop file removed.")

# ── Step 5: Reproject SHP to UTM ──────────────────────────────
print(f"\n[STEP 5] Reprojecting buildings.shp → EPSG:{TARGET_EPSG} ...")
gdf_utm = gdf.to_crs(epsg=TARGET_EPSG)
gdf_utm.to_file(SHP_REPROJ)
print(f"  Features     : {len(gdf_utm)} — done.")

# ── Step 6: Replace originals with backups ────────────────────
print(f"\n[STEP 6] Replacing originals ...")

# TIF
tif_backup = os.path.join(VDIR, "orthophoto_3857_original.tif")
if not os.path.exists(tif_backup):
    shutil.move(TIF_SRC, tif_backup)
    print(f"  TIF backed up → orthophoto_3857_original.tif")
else:
    os.remove(TIF_SRC)
    print(f"  Old TIF removed.")
shutil.move(TIF_FINAL, TIF_SRC)
print(f"  orthophoto.tif → replaced with UTM version.")

# SHP
for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
    orig   = os.path.join(VDIR, f"buildings{ext}")
    backup = os.path.join(VDIR, f"buildings_3857_backup{ext}")
    reproj = os.path.join(VDIR, f"buildings_reproj{ext}")
    if os.path.exists(orig) and not os.path.exists(backup):
        shutil.move(orig, backup)
    elif os.path.exists(orig):
        os.remove(orig)
    if os.path.exists(reproj):
        shutil.move(reproj, orig)
print(f"  buildings.shp → replaced with UTM version.")

# ── Step 7: Verify ────────────────────────────────────────────
print(f"\n[STEP 7] Verifying ...")
with rasterio.open(TIF_SRC) as src:
    fe = src.crs.to_epsg()
    print(f"  TIF EPSG : {fe} — {'PASS' if fe == TARGET_EPSG else 'FAIL'}")
    print(f"  TIF dims : {src.width} x {src.height} px")
    print(f"  TIF size : {os.path.getsize(TIF_SRC)/1e9:.2f} GB")

gdf_v = gpd.read_file(SHP_SRC)
se = gdf_v.crs.to_epsg()
print(f"  SHP EPSG : {se} — {'PASS' if se == TARGET_EPSG else 'FAIL'}")
print(f"  SHP feats: {len(gdf_v)}")

print(f"""
  Done! cg_village_05 is now UTM (EPSG:32644).
  Backup: orthophoto_3857_original.tif (delete after audit passes)

  Next: python scripts\\01_crs_audit.py
""")
print("=" * 65 + "\n")
