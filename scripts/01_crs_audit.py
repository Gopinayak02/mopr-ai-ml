# D:\SVAM\scripts\01_crs_audit.py
# Scans every village in organised_data\
# Reports CRS of TIF and buildings.shp
# Flags mismatches, _3857 TIFs, and reprojection needs
# Run: (svamitva) D:\SVAM> python scripts\01_crs_audit.py

import os
import rasterio
import geopandas as gpd
from pyproj import CRS

BASE     = r"D:\SVAM"
DATA_DIR = os.path.join(BASE, "organised_data")
LOG_DIR  = os.path.join(BASE, "logs", "crs_audit")
os.makedirs(LOG_DIR, exist_ok=True)

# Expected CRS per village prefix
EXPECTED = {
    "cg": 32644,   # UTM Zone 44N
    "pb": 32643,   # UTM Zone 43N
}

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

# ── Helpers ───────────────────────────────────────────────────
def get_tif_info(tif_path):
    """Read CRS, resolution, size, band count from TIF."""
    try:
        with rasterio.open(tif_path) as src:
            crs      = src.crs
            epsg     = crs.to_epsg() if crs else None
            res_x    = abs(src.transform.a)
            res_y    = abs(src.transform.e)
            width    = src.width
            height   = src.height
            bands    = src.count
            dtype    = src.dtypes[0]
            bounds   = src.bounds
            size_gb  = os.path.getsize(tif_path) / 1e9
        return {
            "epsg"   : epsg,
            "crs_str": str(crs) if crs else "UNKNOWN",
            "res_x"  : round(res_x, 4),
            "res_y"  : round(res_y, 4),
            "width"  : width,
            "height" : height,
            "bands"  : bands,
            "dtype"  : dtype,
            "bounds" : bounds,
            "size_gb": round(size_gb, 2),
            "error"  : None,
        }
    except Exception as e:
        return {"error": str(e), "epsg": None}

def get_shp_info(shp_path):
    """Read CRS and feature count from shapefile."""
    try:
        gdf   = gpd.read_file(shp_path)
        epsg  = gdf.crs.to_epsg() if gdf.crs else None
        count = len(gdf)
        geom  = gdf.geom_type.iloc[0] if len(gdf) > 0 else "empty"
        return {
            "epsg"    : epsg,
            "crs_str" : str(gdf.crs) if gdf.crs else "UNKNOWN",
            "features": count,
            "geom"    : geom,
            "error"   : None,
        }
    except Exception as e:
        return {"error": str(e), "epsg": None, "features": 0}

def epsg_name(epsg):
    if epsg is None:
        return "UNKNOWN"
    try:
        return CRS.from_epsg(epsg).name
    except:
        return f"EPSG:{epsg}"

# ── Main audit ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  SVAM-AiMapper — CRS Audit Report")
print("=" * 70)
print(f"  Scanning: {DATA_DIR}")
print(f"  Villages: {len(VILLAGES)}")
print()

results  = []
issues   = []
log_lines = []

for village in VILLAGES:
    state    = village.split("_")[0]          # "cg" or "pb"
    expected = EXPECTED.get(state, None)
    vdir     = os.path.join(DATA_DIR, village)

    tif_path = os.path.join(vdir, "orthophoto.tif")
    shp_path = os.path.join(vdir, "buildings.shp")

    print(f"  {village}")
    print(f"  {'─' * 60}")

    row = {
        "village"  : village,
        "expected" : expected,
        "tif_epsg" : None,
        "shp_epsg" : None,
        "status"   : "OK",
        "flags"    : [],
    }

    # ── TIF audit ─────────────────────────────────────────────
    if os.path.exists(tif_path):
        t = get_tif_info(tif_path)
        if t["error"]:
            print(f"    TIF   : ERROR — {t['error']}")
            row["flags"].append(f"TIF_ERROR: {t['error']}")
            row["status"] = "ERROR"
        else:
            row["tif_epsg"] = t["epsg"]
            print(f"    TIF   : EPSG:{t['epsg']}  ({epsg_name(t['epsg'])})")
            print(f"    Size  : {t['size_gb']} GB  |  {t['width']} x {t['height']} px  |  {t['bands']} bands  |  {t['dtype']}")
            print(f"    Res   : {t['res_x']} x {t['res_y']} m/px")
            print(f"    Bounds: xmin={t['bounds'].left:.2f}  xmax={t['bounds'].right:.2f}")
            print(f"            ymin={t['bounds'].bottom:.2f}  ymax={t['bounds'].top:.2f}")

            # Flag checks
            if t["epsg"] == 3857:
                row["flags"].append("TIF_EPSG_3857: needs reproject to UTM before tiling")
                row["status"] = "NEEDS_REPROJECT"
                print(f"    FLAG  : TIF is EPSG:3857 (Web Mercator) — must reproject to EPSG:{expected}")

            elif t["epsg"] == 4326:
                row["flags"].append("TIF_EPSG_4326: geographic degrees, needs reproject to UTM")
                row["status"] = "NEEDS_REPROJECT"
                print(f"    FLAG  : TIF is EPSG:4326 (Geographic) — must reproject to EPSG:{expected}")

            elif t["epsg"] != expected:
                row["flags"].append(f"TIF_CRS_MISMATCH: got EPSG:{t['epsg']}, expected EPSG:{expected}")
                row["status"] = "CRS_MISMATCH"
                print(f"    FLAG  : CRS mismatch — got EPSG:{t['epsg']}, expected EPSG:{expected}")

            else:
                print(f"    CRS   : OK (matches expected EPSG:{expected})")

            if t["bands"] not in [3, 4]:
                row["flags"].append(f"UNUSUAL_BANDS: {t['bands']} bands (expected 3 or 4)")
                print(f"    FLAG  : Unusual band count: {t['bands']}")

            if t["res_x"] > 1.0:
                row["flags"].append(f"LOW_RES: {t['res_x']}m/px — may be district-level ortho")
                print(f"    FLAG  : Resolution {t['res_x']}m/px is coarser than 1m — check if village-level")
    else:
        print(f"    TIF   : NOT FOUND")
        row["flags"].append("TIF_MISSING")
        row["status"] = "MISSING"

    # ── Buildings shapefile audit ──────────────────────────────
    if os.path.exists(shp_path):
        s = get_shp_info(shp_path)
        if s["error"]:
            print(f"    SHP   : ERROR — {s['error']}")
            row["flags"].append(f"SHP_ERROR: {s['error']}")
            row["status"] = "ERROR"
        else:
            row["shp_epsg"] = s["epsg"]
            print(f"    SHP   : EPSG:{s['epsg']}  ({epsg_name(s['epsg'])})")
            print(f"    Feats : {s['features']} building polygons  |  geom: {s['geom']}")

            if s["epsg"] == 3857:
                row["flags"].append("SHP_EPSG_3857: shapefile in Web Mercator")
                if row["status"] == "OK":
                    row["status"] = "NEEDS_REPROJECT"
                print(f"    FLAG  : SHP is EPSG:3857 — must reproject")

            elif s["epsg"] == 4326:
                row["flags"].append("SHP_EPSG_4326: shapefile in geographic degrees")
                if row["status"] == "OK":
                    row["status"] = "NEEDS_REPROJECT"
                print(f"    FLAG  : SHP is EPSG:4326 — must reproject")

            elif s["epsg"] != expected:
                row["flags"].append(f"SHP_CRS_MISMATCH: got EPSG:{s['epsg']}, expected EPSG:{expected}")
                if row["status"] == "OK":
                    row["status"] = "CRS_MISMATCH"
                print(f"    FLAG  : SHP CRS mismatch — got EPSG:{s['epsg']}, expected EPSG:{expected}")

            else:
                print(f"    SHP   : OK (matches expected EPSG:{expected})")

            # TIF vs SHP CRS match check
            if row["tif_epsg"] and s["epsg"] and row["tif_epsg"] != s["epsg"]:
                row["flags"].append(f"TIF_SHP_MISMATCH: TIF EPSG:{row['tif_epsg']} != SHP EPSG:{s['epsg']}")
                row["status"] = "TIF_SHP_MISMATCH"
                print(f"    FLAG  : TIF and SHP have different CRS — will cause mask misalignment!")

            if s["features"] == 0:
                row["flags"].append("SHP_EMPTY: no building polygons found")
                print(f"    FLAG  : buildings.shp has 0 features — check shapefile")
    else:
        print(f"    SHP   : NOT FOUND")
        row["flags"].append("SHP_MISSING")
        if row["status"] == "OK":
            row["status"] = "MISSING"

    if row["status"] == "OK":
        print(f"    STATUS: OK — ready for tiling")
    else:
        print(f"    STATUS: {row['status']}")
        for f in row["flags"]:
            issues.append(f"  {village}: {f}")

    results.append(row)
    log_lines.append(f"{village}: TIF_EPSG={row['tif_epsg']} SHP_EPSG={row['shp_epsg']} STATUS={row['status']} FLAGS={row['flags']}")
    print()

# ── Summary table ─────────────────────────────────────────────
print("=" * 70)
print("  CRS AUDIT SUMMARY")
print("=" * 70)
print(f"\n  {'Village':<22} {'Expected':>10} {'TIF EPSG':>10} {'SHP EPSG':>10}  {'Status'}")
print("  " + "-" * 66)

ok_count      = 0
reproject_list = []

for r in results:
    tif_str = str(r["tif_epsg"]) if r["tif_epsg"] else "MISSING"
    shp_str = str(r["shp_epsg"]) if r["shp_epsg"] else "MISSING"
    exp_str = str(r["expected"]) if r["expected"] else "?"
    status  = r["status"]

    # colour indicators
    ok_mark = "OK" if status == "OK" else status
    print(f"  {r['village']:<22} {exp_str:>10} {tif_str:>10} {shp_str:>10}  {ok_mark}")

    if status == "OK":
        ok_count += 1
    if status == "NEEDS_REPROJECT":
        reproject_list.append(r["village"])

print(f"\n  Villages ready    : {ok_count} / {len(results)}")
print(f"  Need reproject    : {len(reproject_list)}")

if reproject_list:
    print(f"\n  Villages needing CRS reprojection before tiling:")
    for v in reproject_list:
        r = next(x for x in results if x["village"] == v)
        print(f"    {v}  TIF:{r['tif_epsg']}  SHP:{r['shp_epsg']}  → target EPSG:{r['expected']}")

if issues:
    print(f"\n  All issues found ({len(issues)}):")
    print("  " + "-" * 66)
    for issue in issues:
        print(issue)

# ── Save log ──────────────────────────────────────────────────
log_path = os.path.join(LOG_DIR, "crs_audit_report.txt")
with open(log_path, "w") as f:
    f.write("SVAM-AiMapper CRS Audit Report\n")
    f.write("=" * 60 + "\n\n")
    for line in log_lines:
        f.write(line + "\n")
    f.write("\nIssues:\n")
    for issue in issues:
        f.write(issue + "\n")

print(f"\n  Log saved: {log_path}")

if ok_count == len(results):
    print(f"\n  All villages ready. Next step:")
    print(f"    python scripts\\02_tile_generation.py")
elif reproject_list:
    print(f"\n  Reproject needed first. Next step:")
    print(f"    python scripts\\01b_reproject.py")

print("\n" + "=" * 70 + "\n")
