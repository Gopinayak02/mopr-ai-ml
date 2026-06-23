# D:\SVAM\scripts\01b_reproject.py
# Fixes all CRS mismatches found in 01_crs_audit.py
#
# Pattern 1: cg_village_01 to 04 — reproject SHP 3857 → 32644
# Pattern 2: cg_village_05      — reproject TIF 3857 → 32644 + SHP 3857 → 32644
# Pattern 3: pb_village_02, 05  — reproject TIF 3857 → 32643
# Pattern 4: pb_village_01,03,04— already OK, skip
#
# Reprojected files saved alongside originals:
#   orthophoto.tif    → kept as-is if already UTM
#   orthophoto_reproj.tif → new UTM TIF (replaces original after verify)
#   buildings.shp     → kept as-is if already UTM
#   buildings_reproj.shp → new UTM SHP (replaces original after verify)
#
# Run: (svamitva) D:\SVAM> python scripts\01b_reproject.py

import os
import shutil
import rasterio
import geopandas as gpd
from rasterio.warp import calculate_default_transform, reproject, Resampling

BASE     = r"D:\SVAM"
DATA_DIR = os.path.join(BASE, "organised_data")
LOG_DIR  = os.path.join(BASE, "logs", "crs_audit")
os.makedirs(LOG_DIR, exist_ok=True)

# ── Reproject plan per village ────────────────────────────────
# action: what needs doing
#   reproject_shp_only  — TIF ok, SHP needs reproject
#   reproject_tif_only  — SHP ok, TIF needs reproject
#   reproject_both      — both need reproject
#   skip                — already correct
PLAN = {
    "cg_village_01": {"action": "reproject_shp_only",  "target": 32644},
    "cg_village_02": {"action": "reproject_shp_only",  "target": 32644},
    "cg_village_03": {"action": "reproject_shp_only",  "target": 32644},
    "cg_village_04": {"action": "reproject_shp_only",  "target": 32644},
    "cg_village_05": {"action": "reproject_both",       "target": 32644},
    "pb_village_01": {"action": "skip",                 "target": 32643},
    "pb_village_02": {"action": "reproject_tif_only",  "target": 32643},
    "pb_village_03": {"action": "skip",                 "target": 32643},
    "pb_village_04": {"action": "skip",                 "target": 32643},
    "pb_village_05": {"action": "reproject_tif_only",  "target": 32643},
}

# ── Helper: reproject TIF ─────────────────────────────────────
def reproject_tif(src_path, dst_path, target_epsg):
    print(f"      Reprojecting TIF → EPSG:{target_epsg} ...")
    print(f"      Source : {src_path}")
    print(f"      Output : {dst_path}")

    with rasterio.open(src_path) as src:
        src_crs  = src.crs
        dst_crs  = rasterio.crs.CRS.from_epsg(target_epsg)

        transform, width, height = calculate_default_transform(
            src_crs, dst_crs, src.width, src.height, *src.bounds
        )

        kwargs = src.meta.copy()
        kwargs.update({
            "crs"      : dst_crs,
            "transform": transform,
            "width"    : width,
            "height"   : height,
        })

        size_gb = os.path.getsize(src_path) / 1e9
        print(f"      Source size  : {size_gb:.2f} GB")
        print(f"      Output dims  : {width} x {height} px")
        print(f"      This may take several minutes for large TIFs ...")

        with rasterio.open(dst_path, "w", **kwargs) as dst:
            for band_idx in range(1, src.count + 1):
                reproject(
                    source      = rasterio.band(src, band_idx),
                    destination = rasterio.band(dst, band_idx),
                    src_transform = src.transform,
                    src_crs       = src_crs,
                    dst_transform = transform,
                    dst_crs       = dst_crs,
                    resampling    = Resampling.bilinear,
                )
                print(f"      Band {band_idx}/{src.count} done.")

    out_size = os.path.getsize(dst_path) / 1e9
    print(f"      Output size  : {out_size:.2f} GB")
    print(f"      TIF reproject: DONE")

# ── Helper: reproject SHP ─────────────────────────────────────
def reproject_shp(src_path, dst_path, target_epsg):
    print(f"      Reprojecting SHP → EPSG:{target_epsg} ...")
    gdf     = gpd.read_file(src_path)
    gdf_utm = gdf.to_crs(epsg=target_epsg)
    gdf_utm.to_file(dst_path)
    print(f"      Features     : {len(gdf_utm)}")
    print(f"      SHP reproject: DONE")

# ── Helper: replace original with reprojected ─────────────────
def replace_original(reproj_path, original_path, label):
    backup_path = original_path.replace(".tif", "_3857_backup.tif").replace(".shp", "_3857_backup.shp")

    # backup original
    shutil.move(original_path, backup_path)
    print(f"      Backup saved : {os.path.basename(backup_path)}")

    # move reproj to original name
    shutil.move(reproj_path, original_path)
    print(f"      {label} replaced with reprojected version.")

    # for shapefiles, also handle .shx .dbf .prj .cpg
    if original_path.endswith(".shp"):
        for ext in [".shx", ".dbf", ".prj", ".cpg"]:
            reproj_side = reproj_path.replace(".shp", ext)
            orig_side   = original_path.replace(".shp", ext)
            backup_side = backup_path.replace("_backup.shp", f"_backup{ext}")
            if os.path.exists(orig_side):
                shutil.move(orig_side, backup_side)
            if os.path.exists(reproj_side):
                shutil.move(reproj_side, orig_side)

# ── Main ──────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SVAM-AiMapper — CRS Reprojection")
print("=" * 65)
print()

results = []

for village, plan in PLAN.items():
    action  = plan["action"]
    target  = plan["target"]
    vdir    = os.path.join(DATA_DIR, village)
    tif_src = os.path.join(vdir, "orthophoto.tif")
    shp_src = os.path.join(vdir, "buildings.shp")

    print(f"  [{village}]  action: {action}  target: EPSG:{target}")

    if action == "skip":
        print(f"    Already correct — skipping.")
        results.append((village, "SKIPPED"))
        print()
        continue

    tif_ok = True
    shp_ok = True

    # ── Reproject TIF ─────────────────────────────────────────
    if action in ["reproject_tif_only", "reproject_both"]:
        if os.path.exists(tif_src):
            tif_reproj = os.path.join(vdir, "orthophoto_reproj.tif")
            try:
                reproject_tif(tif_src, tif_reproj, target)
                replace_original(tif_reproj, tif_src, "TIF")
            except Exception as e:
                print(f"    ERROR reprojecting TIF: {e}")
                tif_ok = False
        else:
            print(f"    TIF not found: {tif_src}")
            tif_ok = False

    # ── Reproject SHP ─────────────────────────────────────────
    if action in ["reproject_shp_only", "reproject_both"]:
        if os.path.exists(shp_src):
            shp_reproj = os.path.join(vdir, "buildings_reproj.shp")
            try:
                reproject_shp(shp_src, shp_reproj, target)
                replace_original(shp_reproj, shp_src, "SHP")
            except Exception as e:
                print(f"    ERROR reprojecting SHP: {e}")
                shp_ok = False
        else:
            print(f"    SHP not found: {shp_src}")
            shp_ok = False

    # verify result
    if os.path.exists(tif_src) and action in ["reproject_tif_only", "reproject_both"]:
        with rasterio.open(tif_src) as src:
            actual_epsg = src.crs.to_epsg()
        tif_verified = actual_epsg == target
        print(f"    TIF verify   : EPSG:{actual_epsg} — {'PASS' if tif_verified else 'FAIL'}")
    else:
        tif_verified = True

    if os.path.exists(shp_src) and action in ["reproject_shp_only", "reproject_both"]:
        gdf = gpd.read_file(shp_src)
        actual_epsg = gdf.crs.to_epsg()
        shp_verified = actual_epsg == target
        print(f"    SHP verify   : EPSG:{actual_epsg} — {'PASS' if shp_verified else 'FAIL'}")
    else:
        shp_verified = True

    status = "OK" if (tif_ok and shp_ok and tif_verified and shp_verified) else "FAILED"
    results.append((village, status))
    print(f"    STATUS       : {status}")
    print()

# ── Summary ───────────────────────────────────────────────────
print("=" * 65)
print("  REPROJECTION SUMMARY")
print("=" * 65)
print(f"\n  {'Village':<22} {'Result'}")
print("  " + "-" * 40)
all_ok = True
for village, status in results:
    print(f"  {village:<22} {status}")
    if status == "FAILED":
        all_ok = False

if all_ok:
    print(f"""
  All reprojections complete.
  Backup files (*_3857_backup.*) kept in each village folder.
  Delete them manually once you confirm tiling works correctly.

  Next step: python scripts\\01_crs_audit.py
  Run audit again to confirm all villages show OK.
""")
else:
    print("\n  Some reprojections FAILED — check errors above.")

print("=" * 65 + "\n")
