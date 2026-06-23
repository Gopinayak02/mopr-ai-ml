# D:\SVAM\scripts\00_organise_data.py
# Final clean organiser — 5 CG + 5 PB = 10 villages
# Run: (svamitva) D:\SVAM> python scripts\00_organise_data.py

import os
import shutil

BASE = r"D:\SVAM"
RAW  = os.path.join(BASE, "raw_data")
SHP  = os.path.join(BASE, "shapefiles")
OUT  = os.path.join(BASE, "organised_data")

SHP_EXTS = [".shp", ".shx", ".dbf", ".prj", ".cpg"]

# PB and CG have different building prefix spellings
# PB = Built_Up_Area_typ  (no 'e')
# CG = Built_Up_Area_type (with 'e')
PB_LAYERS = {
    "Built_Up_Area_typ"  : "buildings",
    "Road"               : "road",
    "Road_Centre_Line"   : "road_centre",
    "Water_Body"         : "water",
    "Water_Body_Line"    : "water_line",
    "Waterbody_Point"    : "water_point",
    "Utility"            : "utility",
    "Utility_Poly_"      : "utility_poly",
    "Railway"            : "railway",
    "Bridge"             : "bridge",
}

CG_LAYERS = {
    "Built_Up_Area_type" : "buildings",
    "Road"               : "road",
    "Road_Centre_Line"   : "road_centre",
    "Water_Body"         : "water",
    "Water_Body_Line"    : "water_line",
    "Waterbody_Point"    : "water_point",
    "Utility"            : "utility",
    "Utility_Poly"       : "utility_poly",
    "Railway"            : "railway",
    "Bridge"             : "bridge",
}

VILLAGES = [
    # ── CG villages (EPSG:32644 expected) ─────────────────────
    {
        "std"            : "cg_village_01",
        "tif_src_folder" : "CG_village1",
        "shp_src_folder" : "CG_village1",
        "expected_epsg"  : 32644,
        "layers"         : CG_LAYERS,
        "note"           : "Clean UTM TIF",
    },
    {
        "std"            : "cg_village_02",
        "tif_src_folder" : "CG_village2",
        "shp_src_folder" : "CG_village2",
        "expected_epsg"  : 32644,
        "layers"         : CG_LAYERS,
        "note"           : "Clean UTM TIF",
    },
    {
        "std"            : "cg_village_03",
        "tif_src_folder" : "CG_village3",
        "shp_src_folder" : "CG_village3",
        "expected_epsg"  : 32644,
        "layers"         : CG_LAYERS,
        "note"           : "Clean UTM TIF",
    },
    {
        "std"            : "cg_village_04",
        "tif_src_folder" : "CG_village4",
        "shp_src_folder" : "CG_village4",
        "expected_epsg"  : 32644,
        "layers"         : CG_LAYERS,
        "note"           : "Clean UTM TIF",
    },
    {
        "std"            : "cg_village_05",
        "tif_src_folder" : "CG_village5",
        "shp_src_folder" : "CG_village5",
        "expected_epsg"  : 32644,
        "layers"         : CG_LAYERS,
        "note"           : "WARNING: 34GB district-level ortho, _3857 in filename",
        "warn"           : True,
    },
    # ── PB villages (EPSG:32643 expected) ─────────────────────
    {
        "std"            : "pb_village_01",
        "tif_src_folder" : "PB_village1",
        "shp_src_folder" : "PB_village1",
        "expected_epsg"  : 32643,
        "layers"         : PB_LAYERS,
        "note"           : "NADALA — clean UTM TIF",
    },
    {
        "std"            : "pb_village_02",
        "tif_src_folder" : "PB_village2",
        "shp_src_folder" : "PB_village2",
        "expected_epsg"  : 32643,
        "layers"         : PB_LAYERS,
        "note"           : "fattu_bhila — kept _3857 version (1.85GB). PART2 discarded.",
        "warn"           : True,
    },
    {
        "std"            : "pb_village_03",
        "tif_src_folder" : "PB_village6",
        "shp_src_folder" : "PB_village6",
        "expected_epsg"  : 32643,
        "layers"         : PB_LAYERS,
        "note"           : "PINDORI MAYA SINGH — spaces removed on rename",
    },
    {
        "std"            : "pb_village_04",
        "tif_src_folder" : "PB_village7",
        "shp_src_folder" : "PB_village7",
        "expected_epsg"  : 32643,
        "layers"         : PB_LAYERS,
        "note"           : "TIMMOWAL — clean TIF",
    },
    {
        "std"            : "pb_village_05",
        "tif_src_folder" : "PB_village5",
        "shp_src_folder" : "PB_village5",
        "expected_epsg"  : 32643,
        "layers"         : PB_LAYERS,
        "note"           : "bagga — kept _3857 version (2.44GB). PART1 discarded.",
        "warn"           : True,
    },
]

DISCARDED = [
    {"src": "PB_village3", "reason": "fattu_bhila PART2 (1.28GB) — duplicate, PB_village2 larger (1.85GB)"},
    {"src": "PB_village4", "reason": "bagga PART1 (1.61GB) — duplicate, PB_village5 larger (2.44GB)"},
]

def find_tif(folder):
    if not os.path.exists(folder):
        return None
    for f in os.listdir(folder):
        if f.lower().endswith(".tif") and not f.endswith(".aux.xml"):
            return os.path.join(folder, f)
    return None

def copy_shp(src_folder, src_prefix, dst_folder, dst_prefix):
    found = []
    for ext in SHP_EXTS:
        src = os.path.join(src_folder, src_prefix + ext)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_folder, dst_prefix + ext))
            found.append(ext)
    return found

# ── Main ──────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SVAM-AiMapper — Data Organiser (10 villages final)")
print("=" * 65)
print(f"\n  Source TIFs       : {RAW}")
print(f"  Source shapefiles : {SHP}")
print(f"  Output            : {OUT}")
print()
print("  NOTE: Copying ~54GB total. CG_village5 is 34GB alone.")
print("  Do not close this terminal.\n")

os.makedirs(OUT, exist_ok=True)

summary  = []
warnings = []

for v in VILLAGES:
    std     = v["std"]
    layers  = v["layers"]
    dst_dir = os.path.join(OUT, std)
    os.makedirs(dst_dir, exist_ok=True)

    print(f"  [{std}]  ← {v['tif_src_folder']}")

    # ── TIF ───────────────────────────────────────────────────
    tif_path = find_tif(os.path.join(RAW, v["tif_src_folder"]))
    tif_ok   = False
    tif_size = ""

    if tif_path:
        size_gb  = os.path.getsize(tif_path) / 1e9
        tif_size = f"{size_gb:.2f} GB"
        dst_tif  = os.path.join(dst_dir, "orthophoto.tif")
        print(f"    TIF  : {os.path.basename(tif_path)}")
        print(f"    Size : {tif_size} — copying ...")
        shutil.copy2(tif_path, dst_tif)
        tif_ok = True
        print(f"    TIF  : done.")
    else:
        print(f"    TIF  : NOT FOUND in {os.path.join(RAW, v['tif_src_folder'])}")
        warnings.append(f"MISSING TIF: {std}")

    # ── Shapefiles ────────────────────────────────────────────
    shp_folder   = os.path.join(SHP, v["shp_src_folder"])
    buildings_ok = False
    shp_log      = {}

    if os.path.exists(shp_folder):
        for src_prefix, dst_name in layers.items():
            found = copy_shp(shp_folder, src_prefix, dst_dir, dst_name)
            shp_log[dst_name] = "OK" if found else "not found"
            if dst_name == "buildings" and found:
                buildings_ok = True

        b_status = "OK" if buildings_ok else "MISSING"
        r_status = shp_log.get("road", "not found")
        w_status = shp_log.get("water", "not found")
        u_status = shp_log.get("utility", "not found")
        print(f"    SHP  : buildings={b_status} | road={r_status} | water={w_status} | utility={u_status}")

        if not buildings_ok:
            warnings.append(f"MISSING buildings.shp: {std} — check prefix in {shp_folder}")
    else:
        print(f"    SHP  : folder NOT FOUND — {shp_folder}")
        warnings.append(f"MISSING shapefile folder: {std}")

    # ── Write README ──────────────────────────────────────────
    with open(os.path.join(dst_dir, "README.txt"), "w") as f:
        f.write(f"Village      : {std}\n")
        f.write(f"Source TIF   : {v['tif_src_folder']}\n")
        f.write(f"Source SHP   : {v['shp_src_folder']}\n")
        f.write(f"Expected CRS : EPSG:{v['expected_epsg']}\n")
        f.write(f"TIF size     : {tif_size}\n")
        f.write(f"Note         : {v['note']}\n\n")
        f.write("Shapefiles copied:\n")
        for k, val in shp_log.items():
            f.write(f"  {k:<20} : {val}\n")

    status = "OK" if (tif_ok and buildings_ok) else "INCOMPLETE"
    if v.get("warn") and tif_ok and buildings_ok:
        status = "OK+WARN"

    summary.append({
        "std"      : std,
        "tif"      : tif_size if tif_ok else "MISSING",
        "buildings": "OK" if buildings_ok else "MISSING",
        "status"   : status,
        "note"     : v["note"],
    })
    print()

# ── Discarded log ─────────────────────────────────────────────
with open(os.path.join(OUT, "DISCARDED_VILLAGES.txt"), "w") as f:
    f.write("Villages excluded from pipeline (duplicates/fragments):\n\n")
    for d in DISCARDED:
        f.write(f"  {d['src']:<20} : {d['reason']}\n")

# ── Final summary ─────────────────────────────────────────────
print("=" * 65)
print("  FINAL SUMMARY — 10 villages")
print("=" * 65)
print(f"\n  {'Village':<22} {'TIF size':<12} {'Buildings':<12} {'Status'}")
print("  " + "-" * 60)
for s in summary:
    print(f"  {s['std']:<22} {s['tif']:<12} {s['buildings']:<12} {s['status']}")

if warnings:
    print(f"\n  WARNINGS ({len(warnings)}):")
    print("  " + "-" * 60)
    for w in warnings:
        print(f"    {w}")
else:
    print("\n  No warnings. All 10 villages organised cleanly.")

print(f"""
  Discarded villages : {os.path.join(OUT, 'DISCARDED_VILLAGES.txt')}
  Output folder      : {OUT}

  Next step: python scripts\\01_crs_audit.py
""")
print("=" * 65 + "\n")
