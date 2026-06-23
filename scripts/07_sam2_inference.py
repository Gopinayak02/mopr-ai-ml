# D:\SVAM\scripts\07_sam2_inference.py
# Fixed version — uses building mask to skip empty regions
# Only reads TIF tiles where buildings actually exist
# Much faster — skips 99% of empty tiles without disk reads
#
# Run: (svamitva) D:\SVAM> python scripts\07_sam2_inference.py

import os
import gc
import json
import cv2
import numpy as np
import torch
import rasterio
import rasterio.features
import geopandas as gpd
from rasterio.windows import Window
from shapely.geometry import box
from ultralytics import YOLO
from tqdm import tqdm

BASE        = r"D:\SVAM"
DATA_DIR    = os.path.join(BASE, "organised_data")
BEST_PT     = os.path.join(BASE, "processed", "models", "yolo", "svam_buildings", "weights", "best.pt")
SAM2_DIR    = os.path.join(BASE, "processed", "sam2")
BOX_DIR     = os.path.join(SAM2_DIR, "boxes")
MASK_DIR    = os.path.join(SAM2_DIR, "masks")
OVERLAY_DIR = os.path.join(SAM2_DIR, "overlays")

for d in [BOX_DIR, MASK_DIR, OVERLAY_DIR]:
    os.makedirs(d, exist_ok=True)

TILE_SIZE   = 512
STRIDE      = 256
CONF_THRESH = 0.30
IOU_THRESH  = 0.45
BANDS       = [1, 2, 3]

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — SAM 2 Inference (mask-guided, fast)")
print("=" * 65)
print(f"  Villages : {len(VILLAGES)}")
print(f"  Strategy : only process tiles overlapping building polygons")
print()

# ═══════════════════════════════════════════════════════════════
# STAGE 1 — YOLO detection (mask-guided tile selection)
# ═══════════════════════════════════════════════════════════════
print("  STAGE 1 — YOLO Detection (mask-guided)")
print("  " + "-" * 60)

model_yolo = YOLO(BEST_PT)
model_yolo.to("cuda:0")

all_boxes = {}

for village in VILLAGES:
    tif_path = os.path.join(DATA_DIR, village, "orthophoto.tif")
    shp_path = os.path.join(DATA_DIR, village, "buildings.shp")

    # skip if already processed
    box_path = os.path.join(BOX_DIR, f"{village}_boxes.json")
    img_npy  = os.path.join(BOX_DIR, f"{village}_tiles.npy")
    if os.path.exists(box_path) and os.path.exists(img_npy):
        print(f"\n  [{village}] already processed — loading from cache")
        with open(box_path) as f:
            data = json.load(f)
        # reload for SAM2 stage
        tile_imgs = np.load(img_npy)
        cached = []
        for i, det in enumerate(data["detections"]):
            cached.append({
                "tile"  : det["tile"],
                "x_off" : det["x_off"],
                "y_off" : det["y_off"],
                "epsg"  : data["epsg"],
                "boxes" : det["boxes"],
                "img"   : tile_imgs[i].tolist() if i < len(tile_imgs) else [],
            })
        all_boxes[village] = cached
        print(f"    Loaded {len(cached)} tiles with detections")
        continue

    if not os.path.exists(tif_path) or not os.path.exists(shp_path):
        print(f"\n  [{village}] SKIP — missing TIF or SHP")
        continue

    print(f"\n  [{village}]")

    # ── Load SHP and rasterize to find building tile positions ─
    gdf = gpd.read_file(shp_path)

    with rasterio.open(tif_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)

        # clip SHP to TIF bounds
        tif_box_geom = box(src.bounds.left, src.bounds.bottom,
                           src.bounds.right, src.bounds.top)
        gdf_clip = gdf[gdf.geometry.intersects(tif_box_geom)].copy()

        print(f"    TIF     : {width}x{height}px  |  EPSG:{epsg}")
        print(f"    SHP     : {len(gdf_clip)} building polygons overlap TIF")

        if len(gdf_clip) == 0:
            print(f"    SKIP — no buildings overlap TIF")
            continue

        # ── Rasterize buildings → coarse mask (downscaled 8x) ──
        # Use 8x downscale for fast tile pre-filtering
        SCALE    = 8
        ds_w     = width  // SCALE
        ds_h     = height // SCALE
        ds_trans = rasterio.transform.Affine(
            transform.a * SCALE, transform.b, transform.c,
            transform.d, transform.e * SCALE, transform.f,
        )
        shapes = [(geom, 1) for geom in gdf_clip.geometry if geom is not None]
        coarse_mask = rasterio.features.rasterize(
            shapes,
            out_shape   = (ds_h, ds_w),
            transform   = ds_trans,
            fill        = 0,
            dtype       = np.uint8,
            all_touched = True,   # more inclusive at coarse scale
        )

        bldg_px = int(coarse_mask.sum())
        print(f"    Coarse mask: {bldg_px} / {ds_w*ds_h} px have buildings")

        if bldg_px == 0:
            print(f"    SKIP — zero building pixels after rasterization")
            continue

        # ── Find only tiles that overlap building regions ───────
        n_cols = (width  - TILE_SIZE) // STRIDE + 1
        n_rows = (height - TILE_SIZE) // STRIDE + 1

        # pre-compute which tiles have buildings using coarse mask
        tile_size_coarse = TILE_SIZE // SCALE
        stride_coarse    = STRIDE    // SCALE

        candidate_tiles = []
        for row_idx in range(n_rows):
            for col_idx in range(n_cols):
                # coarse coordinates
                cx = col_idx * stride_coarse
                cy = row_idx * stride_coarse
                cx2 = min(cx + tile_size_coarse, ds_w)
                cy2 = min(cy + tile_size_coarse, ds_h)
                if cx >= ds_w or cy >= ds_h:
                    continue
                # check coarse mask — any building pixels in this tile?
                patch = coarse_mask[cy:cy2, cx:cx2]
                if patch.sum() > 0:
                    candidate_tiles.append((row_idx, col_idx))

        total_tiles = n_cols * n_rows
        print(f"    Grid    : {n_cols}x{n_rows} = {total_tiles:,} total tiles")
        print(f"    Candidates with buildings: {len(candidate_tiles):,} tiles ({len(candidate_tiles)/total_tiles*100:.1f}%)")

        # ── Run YOLO only on candidate tiles ───────────────────
        village_boxes = []
        pbar = tqdm(
            candidate_tiles,
            desc  = f"    YOLO {village}",
            ncols = 65,
            unit  = "tile",
        )

        for row_idx, col_idx in pbar:
            x_off = col_idx * STRIDE
            y_off = row_idx * STRIDE

            if x_off + TILE_SIZE > width or y_off + TILE_SIZE > height:
                continue

            window   = Window(x_off, y_off, TILE_SIZE, TILE_SIZE)
            img_data = src.read(BANDS, window=window)
            img_hw   = np.transpose(img_data, (1,2,0)).astype(np.uint8)

            # skip mostly black
            if img_hw.mean() < 5:
                continue

            results = model_yolo.predict(
                img_hw,
                conf    = CONF_THRESH,
                iou     = IOU_THRESH,
                verbose = False,
                device  = 0,
            )

            if len(results[0].boxes) > 0:
                boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                confs      = results[0].boxes.conf.cpu().numpy()

                origin_x, origin_y = rasterio.transform.xy(
                    transform, y_off, x_off, offset="ul"
                )

                geo_boxes = []
                for bx, conf in zip(boxes_xyxy, confs):
                    x1,y1,x2,y2 = bx
                    geo_boxes.append({
                        "px_box" : [float(x1),float(y1),float(x2),float(y2)],
                        "geo_box": [
                            float(origin_x + x1*res_m),
                            float(origin_y - y1*res_m),
                            float(origin_x + x2*res_m),
                            float(origin_y - y2*res_m),
                        ],
                        "conf"   : float(conf),
                        "x_off"  : x_off,
                        "y_off"  : y_off,
                    })

                village_boxes.append({
                    "tile"  : f"r{row_idx:05d}_c{col_idx:05d}",
                    "x_off" : x_off,
                    "y_off" : y_off,
                    "epsg"  : epsg,
                    "boxes" : geo_boxes,
                    "img"   : img_hw.tolist(),
                })

        pbar.close()

    # save boxes JSON (without images)
    boxes_for_json = [
        {k:v for k,v in e.items() if k != "img"}
        for e in village_boxes
    ]
    with open(box_path, "w") as f:
        json.dump({"village":village,"epsg":epsg,"detections":boxes_for_json}, f)

    # save tile images as npy
    if village_boxes:
        tile_imgs = np.stack([
            np.array(e["img"], dtype=np.uint8) for e in village_boxes
        ])
        np.save(img_npy, tile_imgs)

    all_boxes[village] = village_boxes
    total_dets = sum(len(e["boxes"]) for e in village_boxes)
    print(f"    Detections: {total_dets:,} buildings in {len(village_boxes):,} tiles")

# unload YOLO
del model_yolo
torch.cuda.empty_cache()
gc.collect()
print(f"\n  YOLO unloaded. VRAM freed.")

# ═══════════════════════════════════════════════════════════════
# STAGE 2 — SAM 2 masking
# ═══════════════════════════════════════════════════════════════
print(f"\n  STAGE 2 — SAM 2 Masking")
print("  " + "-" * 60)

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sam2_checkpoint = os.path.join(BASE,"processed","models","sam2","sam2_hiera_base_plus.pt")
    sam2_config     = "sam2_hiera_b+.yaml"

    if not os.path.exists(sam2_checkpoint):
        print(f"  Downloading SAM 2 base+ checkpoint (~170MB)...")
        import urllib.request
        os.makedirs(os.path.dirname(sam2_checkpoint), exist_ok=True)
        url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt"
        urllib.request.urlretrieve(url, sam2_checkpoint)
        print(f"  Downloaded.")

    sam2_model = build_sam2(sam2_config, sam2_checkpoint, device="cuda:0")
    predictor  = SAM2ImagePredictor(sam2_model)
    print(f"  SAM 2 loaded on GPU.")

    for village in VILLAGES:
        if village not in all_boxes or not all_boxes[village]:
            print(f"\n  [{village}] SKIP — no detections")
            continue

        mask_npy = os.path.join(MASK_DIR, f"{village}_masks.npy")
        if os.path.exists(mask_npy):
            print(f"\n  [{village}] already masked — skipping")
            continue

        print(f"\n  [{village}]")
        village_data = all_boxes[village]
        img_npy      = os.path.join(BOX_DIR, f"{village}_tiles.npy")

        if not os.path.exists(img_npy):
            print(f"    SKIP — tile images not found")
            continue

        tile_imgs    = np.load(img_npy)
        village_masks = []
        total_masks   = 0

        pbar = tqdm(
            enumerate(village_data),
            total = len(village_data),
            desc  = f"    SAM2 {village}",
            ncols = 65,
            unit  = "tile",
        )

        for idx, entry in pbar:
            if idx >= len(tile_imgs):
                break
            img_hw = tile_imgs[idx]

            if not entry["boxes"]:
                continue

            with torch.inference_mode():
                predictor.set_image(img_hw)
                combined = np.zeros((img_hw.shape[0],img_hw.shape[1]),dtype=np.uint8)

                for bx in entry["boxes"]:
                    px_box = np.array(bx["px_box"])
                    masks, scores, _ = predictor.predict(
                        box              = px_box,
                        multimask_output = False,
                    )
                    if masks is not None and len(masks) > 0:
                        combined[masks[np.argmax(scores)] > 0] = 255
                        total_masks += 1

            village_masks.append({
                "tile" : entry["tile"],
                "x_off": entry["x_off"],
                "y_off": entry["y_off"],
                "mask" : combined,
            })

        pbar.close()

        # save masks
        if village_masks:
            arr = np.stack([m["mask"] for m in village_masks])
            np.save(mask_npy, arr)

            # save 5 overlay QC images
            overlay_v = os.path.join(OVERLAY_DIR, village)
            os.makedirs(overlay_v, exist_ok=True)
            for i, entry in enumerate(village_masks[:5]):
                img_bgr = cv2.cvtColor(tile_imgs[i], cv2.COLOR_RGB2BGR)
                overlay = img_bgr.copy()
                overlay[entry["mask"] > 0] = [0, 255, 0]
                blended = cv2.addWeighted(img_bgr, 0.6, overlay, 0.4, 0)
                cv2.imwrite(os.path.join(overlay_v, f"overlay_{i:03d}.png"), blended)

        print(f"    Masked: {total_masks:,} buildings → {mask_npy}")

    del sam2_model, predictor
    torch.cuda.empty_cache()
    gc.collect()
    print(f"\n  SAM 2 unloaded. VRAM freed.")

except ImportError as e:
    print(f"  SAM 2 import error: {e}")
except Exception as e:
    print(f"  SAM 2 error: {e}")
    import traceback; traceback.print_exc()

print("\n" + "=" * 65)
print("  SUMMARY")
print("=" * 65)
print(f"\n  Boxes   : {BOX_DIR}")
print(f"  Masks   : {MASK_DIR}")
print(f"  Overlays: {OVERLAY_DIR}")
print(f"\n  Check overlays\ for visual QC before proceeding.")
print(f"\n  Next step: python scripts\\08_extract_roof_chips.py")
print("\n" + "=" * 65 + "\n")
