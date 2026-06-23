# run this once on your A4000 workstation
# save as D:\SVAM\scripts\setup_folders.py

import os

BASE = r"D:\SVAM"

# ── village names ──────────────────────────────────────────────
CG_VILLAGES = [f"cg_village_0{i}" for i in range(1, 6)]
PB_VILLAGES = [f"pb_village_0{i}" for i in range(1, 6)]
ALL_VILLAGES = CG_VILLAGES + PB_VILLAGES

# ── raw data: one folder per village ───────────────────────────
for village in ALL_VILLAGES:
    village_path = os.path.join(BASE, "raw_data", village)
    os.makedirs(village_path, exist_ok=True)
    # create placeholder README so folder is visible in explorer
    with open(os.path.join(village_path, "README.txt"), "w") as f:
        f.write(f"Place files here for {village}:\n")
        f.write("  orthophoto.tif      <- main drone TIF\n")
        f.write("  buildings.shp       <- building polygons\n")
        f.write("  buildings.shx       <- shapefile index\n")
        f.write("  buildings.dbf       <- attribute table\n")
        f.write("  buildings.prj       <- CRS definition\n")

# ── processed output folders ───────────────────────────────────
processed_dirs = [
    r"processed\tiles\images",
    r"processed\tiles\masks",
    r"processed\annotations\yolo",
    r"processed\annotations\roboflow",
    r"processed\roof_chips\RCC",
    r"processed\roof_chips\Tiled",
    r"processed\roof_chips\Tin",
    r"processed\roof_chips\Thatched",
    r"processed\models\yolo",
    r"processed\models\sam2",
    r"processed\models\effnet",
    r"processed\outputs\geojson",
    r"processed\outputs\gpkg",
    r"processed\outputs\csv",
    r"logs",
    r"scripts",
]

for d in processed_dirs:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

print("=" * 55)
print("  SVAM folder structure created successfully")
print("=" * 55)
print(f"\n  Root : {BASE}")
print(f"\n  Villages created:")
for v in ALL_VILLAGES:
    path = os.path.join(BASE, "raw_data", v)
    tag  = "CG (EPSG:32644)" if v.startswith("cg") else "PB (EPSG:32643)"
    print(f"    {v}   [{tag}]")

print("\n  Now copy your files into each village folder:")
print("    orthophoto.tif + buildings.shp/.shx/.dbf/.prj")
print("\n  Once all files are placed, run:")
print("    python scripts\\01_crs_audit.py")