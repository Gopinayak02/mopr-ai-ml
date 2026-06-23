# D:\SVAM\scripts\01d_fix_pb_3857.py
# Fixes pb_village_02 and pb_village_05
# Both have TIF in EPSG:3857, SHP already correct EPSG:32643
# Action: reproject TIF only → EPSG:32643
#
# Run: (svamitva) D:\SVAM> python scripts\01d_fix_pb_3857.py

import os
import shutil
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

BASE     = r"D:\SVAM"
DATA_DIR = os.path.join(BASE, "organised_data")

VILLAGES = [
    {"name": "pb_village_02", "target": 32643},
    {"name": "pb_village_05", "target": 32643},
]

def reproject_tif_windowed(src_path, dst_path, target_epsg):
    """Reproject TIF band by band — no full RAM load."""
    with rasterio.open(src_path) as src:
        dst_crs = rasterio.crs.CRS.from_epsg(target_epsg)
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
        print(f"    Input dims   : {src.width} x {src.height} px")
        print(f"    Output dims  : {width} x {height} px")
        print(f"    Input size   : {os.path.getsize(src_path)/1e9:.2f} GB")

        with rasterio.open(dst_path, "w", **kwargs) as dst:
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
                print(f"    Band {i}/{src.count} done.")

    out_size = os.path.getsize(dst_path) / 1e9
    print(f"    Output size  : {out_size:.2f} GB")

print("\n" + "=" * 65)
print("  PB Villages TIF Reproject — EPSG:3857 → EPSG:32643")
print("=" * 65)

results = []

for v in VILLAGES:
    name    = v["name"]
    target  = v["target"]
    vdir    = os.path.join(DATA_DIR, name)
    tif_src = os.path.join(vdir, "orthophoto.tif")
    tif_out = os.path.join(vdir, "orthophoto_utm.tif")
    tif_bak = os.path.join(vdir, "orthophoto_3857_backup.tif")

    print(f"\n  [{name}]")

    # clean any partial from previous run
    if os.path.exists(tif_out):
        os.remove(tif_out)
        print(f"    Removed partial output from previous run.")

    # check current TIF CRS
    with rasterio.open(tif_src) as src:
        current_epsg = src.crs.to_epsg()

    if current_epsg == target:
        print(f"    TIF already EPSG:{target} — skipping.")
        results.append((name, "ALREADY_OK"))
        continue

    print(f"    TIF CRS      : EPSG:{current_epsg} → reprojecting to EPSG:{target}")

    try:
        reproject_tif_windowed(tif_src, tif_out, target)

        # backup original
        shutil.move(tif_src, tif_bak)
        print(f"    Backup saved : orthophoto_3857_backup.tif")

        # move reprojected to main name
        shutil.move(tif_out, tif_src)
        print(f"    orthophoto.tif replaced with UTM version.")

        # verify
        with rasterio.open(tif_src) as src:
            final_epsg = src.crs.to_epsg()
        passed = final_epsg == target
        print(f"    Verify       : EPSG:{final_epsg} — {'PASS' if passed else 'FAIL'}")

        results.append((name, "OK" if passed else "FAILED"))

    except Exception as e:
        print(f"    ERROR: {e}")
        results.append((name, f"ERROR: {e}"))

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SUMMARY")
print("=" * 65)
print(f"\n  {'Village':<22} {'Result'}")
print("  " + "-" * 40)
for name, status in results:
    print(f"  {name:<22} {status}")

all_ok = all(s in ["OK", "ALREADY_OK"] for _, s in results)

print(f"""
  {'All TIF reprojections complete.' if all_ok else 'Some failed — check errors above.'}

  Next step: python scripts\\01_crs_audit.py
  Run audit to confirm all 10 villages show OK.
""")
print("=" * 65 + "\n")
