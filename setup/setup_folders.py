# D:\SVAM\scripts\setup_folders.py
# Run this to create the complete SVAM folder structure
# Called automatically by setup_svam_env.bat

import os

BASE = r"D:\SVAM"

CG_VILLAGES = [f"cg_village_0{i}" for i in range(1, 6)]
PB_VILLAGES = [f"pb_village_0{i}" for i in range(1, 6)]
ALL_VILLAGES = CG_VILLAGES + PB_VILLAGES

# ── raw_data: one folder per village ──────────────────────────
for village in ALL_VILLAGES:
    path = os.path.join(BASE, "raw_data", village)
    os.makedirs(path, exist_ok=True)
    readme = os.path.join(path, "README.txt")
    state  = "CG (EPSG:32644 — UTM Zone 44N)" if village.startswith("cg") else "PB (EPSG:32643 — UTM Zone 43N)"
    with open(readme, "w") as f:
        f.write(f"Village  : {village}\n")
        f.write(f"State    : {state}\n\n")
        f.write("Place these files here:\n")
        f.write("  orthophoto.tif      <- main drone/satellite TIF\n")
        f.write("  buildings.shp       <- building polygon geometry\n")
        f.write("  buildings.shx       <- shapefile spatial index\n")
        f.write("  buildings.dbf       <- attribute table\n")
        f.write("  buildings.prj       <- CRS projection definition\n\n")
        f.write("Rename your TIF to 'orthophoto.tif' before placing.\n")

# ── processed output folders ──────────────────────────────────
dirs = [
    r"processed\tiles\images",
    r"processed\tiles\masks",
    r"processed\annotations\yolo",
    r"processed\annotations\roboflow",
    r"processed\roof_chips\RCC",
    r"processed\roof_chips\Tiled",
    r"processed\roof_chips\Tin",
    r"processed\roof_chips\Thatched",
    r"processed\models\yolo\weights",
    r"processed\models\sam2\weights",
    r"processed\models\effnet\weights",
    r"processed\outputs\geojson",
    r"processed\outputs\gpkg",
    r"processed\outputs\csv",
    r"processed\tile_metadata",
    r"logs\tensorboard",
    r"logs\wandb",
    r"logs\crs_audit",
    r"scripts",
    r"notebooks",
    r"configs",
]

for d in dirs:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

# ── write default YOLO config ──────────────────────────────────
yolo_cfg = os.path.join(BASE, "configs", "yolo_buildings.yaml")
with open(yolo_cfg, "w") as f:
    f.write("# YOLO11 config for SVAM building detection\n")
    f.write(f"path: {os.path.join(BASE, 'processed')}\n")
    f.write("train: tiles/images/train\n")
    f.write("val:   tiles/images/val\n")
    f.write("test:  tiles/images/test\n\n")
    f.write("nc: 1\n")
    f.write("names: ['building']\n")

# ── write default EfficientNet config ─────────────────────────
effnet_cfg = os.path.join(BASE, "configs", "effnet_rooftype.yaml")
with open(effnet_cfg, "w") as f:
    f.write("# EfficientNetV2 config for roof material classification\n")
    f.write("model: tf_efficientnetv2_s\n")
    f.write("num_classes: 4\n")
    f.write("classes: ['RCC', 'Tiled', 'Tin', 'Thatched']\n")
    f.write("img_size: 224\n")
    f.write("batch_size: 32\n")
    f.write("epochs: 50\n")
    f.write("lr: 0.0001\n")
    f.write("weight_decay: 0.0001\n")
    f.write(f"data_dir: {os.path.join(BASE, 'processed', 'roof_chips')}\n")
    f.write(f"save_dir: {os.path.join(BASE, 'processed', 'models', 'effnet', 'weights')}\n")

print("\n" + "=" * 55)
print("  SVAM folder structure created")
print("=" * 55)

print(f"\n  Root        : {BASE}")
print(f"\n  Villages    :")
for v in ALL_VILLAGES:
    tag = "EPSG:32644" if v.startswith("cg") else "EPSG:32643"
    print(f"    {v:<22}  [{tag}]")

print(f"\n  Configs     : D:\\SVAM\\configs\\")
print(f"  Logs        : D:\\SVAM\\logs\\")
print(f"  Notebooks   : D:\\SVAM\\notebooks\\")
print(f"\n  Next step   : Copy TIFs and shapefiles into each village folder")
print(f"  Then run    : python scripts\\01_crs_audit.py\n")
