# D:\SVAM\scripts\07_sam2_inference.py
# Strip-based reading — reads TIF row by row sequentially
# Eliminates random disk seeks that cause stuck progress on HDD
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
BEST_PT     = os.path.join(BASE, "processed", "models", "yolo",
                            "svam_buildings", "weights", "best.pt")
SAM2_DIR    = os.path.join(BASE, "processed", "sam2")
BOX_DIR     = os.path.join(SAM2_DIR, "boxes")
MASK_DIR    = os.path.join(SAM2_DIR, "masks")
OVERLAY_DIR = os.path.join(SAM2_DIR, "overlays")

for d in [BOX_DIR, MASK_DIR, OVERLAY_DIR]:
    os.makedirs(d, exist_ok=True)

TILE_SIZE   = 512
STRIDE      = 256
STRIP_HEIGHT = 1024   # read this many rows at once from disk (sequential)
CONF_THRESH = 0.30
IOU_THRESH  = 0.45
BANDS       = [1, 2, 3]

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — SAM 2 Inference (strip-based, HDD safe)")
print("=" * 65)
print(f"  Villages    : {len(VILLAGES)}")
print(f"  Strip height: {STRIP_HEIGHT}px (sequential disk reads)")
print()

# ═══════════════════════════════════════════════════════════════
# STAGE 1 — YOLO detection using strip-based reading
# ═══════════════════════════════════════════════════════════════
print("  STAGE 1 — YOLO Detection (strip-based)")
print("  " + "-" * 60)

model_yolo = YOLO(BEST_PT)
model_yolo.to("cuda:0")

all_boxes = {}

for village in VILLAGES:
    tif_path = os.path.join(DATA_DIR, village, "orthophoto.tif")
    shp_path = os.path.join(DATA_DIR, village, "buildings.shp")
    box_path = os.path.join(BOX_DIR, f"{village}_boxes.json")
    img_npy  = os.path.join(BOX_DIR, f"{village}_tiles.npy")

    # resume — skip already processed villages
    if os.path.exists(box_path) and os.path.exists(img_npy):
        print(f"\n  [{village}] cached — skipping YOLO")
        with open(box_path) as f:
            data = json.load(f)
        tile_imgs = np.load(img_npy)
        cached = []
        for i, det in enumerate(data["detections"]):
            cached.append({
                "tile" : det["tile"],
                "x_off": det["x_off"],
                "y_off": det["y_off"],
                "epsg" : data["epsg"],
                "boxes": det["boxes"],
                "img"  : tile_imgs[i].tolist() if i < len(tile_imgs) else [],
            })
        all_boxes[village] = cached
        total = sum(len(e["boxes"]) for e in cached)
        print(f"    Loaded: {total:,} buildings in {len(cached):,} tiles")
        continue

    if not os.path.exists(tif_path) or not os.path.exists(shp_path):
        print(f"\n  [{village}] SKIP — missing files")
        continue

    print(f"\n  [{village}]")

    gdf = gpd.read_file(shp_path)

    with rasterio.open(tif_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)

        tif_box_geom = box(src.bounds.left, src.bounds.bottom,
                           src.bounds.right, src.bounds.top)
        gdf_clip = gdf[gdf.geometry.intersects(tif_box_geom)].copy()
        print(f"    TIF : {width}x{height}px  EPSG:{epsg}")
        print(f"    SHP : {len(gdf_clip)} polygons")

        if len(gdf_clip) == 0:
            print(f"    SKIP — no building overlap")
            continue

        # ── Rasterize buildings at 8x downscale for pre-filter ──
        SCALE    = 8
        ds_w     = width  // SCALE
        ds_h     = height // SCALE
        ds_trans = rasterio.transform.Affine(
            transform.a * SCALE, transform.b, transform.c,
            transform.d, transform.e * SCALE, transform.f,
        )
        shapes = [(geom,1) for geom in gdf_clip.geometry if geom is not None]
        coarse = rasterio.features.rasterize(
            shapes, out_shape=(ds_h, ds_w),
            transform=ds_trans, fill=0,
            dtype=np.uint8, all_touched=True,
        )
        print(f"    Coarse mask: {int(coarse.sum()):,} / {ds_w*ds_h:,} px")

        # ── Compute strip layout ───────────────────────────────
        n_cols   = (width  - TILE_SIZE) // STRIDE + 1
        n_rows   = (height - TILE_SIZE) // STRIDE + 1
        n_strips = (height + STRIP_HEIGHT - 1) // STRIP_HEIGHT
        print(f"    Grid  : {n_cols}x{n_rows} tiles  |  {n_strips} strips")

        village_boxes = []
        tile_size_c   = TILE_SIZE  // SCALE
        stride_c      = STRIDE     // SCALE

        pbar = tqdm(
            range(n_strips),
            desc  = f"    {village}",
            ncols = 65,
            unit  = "strip",
        )

        for strip_idx in pbar:
            y_strip_start = strip_idx * STRIP_HEIGHT
            y_strip_end   = min(y_strip_start + STRIP_HEIGHT + TILE_SIZE, height)
            actual_h      = y_strip_end - y_strip_start

            if y_strip_start >= height:
                break

            # ── Sequential read of full strip ──────────────────
            strip_win  = Window(0, y_strip_start, width, actual_h)
            strip_data = src.read(BANDS, window=strip_win)  # (3,H,W)
            strip_img  = np.transpose(strip_data, (1,2,0)).astype(np.uint8)

            # skip fully black strips
            if strip_img.mean() < 3:
                continue

            # ── Extract tiles from strip (all in RAM) ──────────
            row_start = y_strip_start // STRIDE
            row_end   = min((y_strip_start + STRIP_HEIGHT) // STRIDE + 1, n_rows)

            for row_idx in range(row_start, row_end):
                y_off = row_idx * STRIDE
                if y_off < y_strip_start or y_off + TILE_SIZE > y_strip_end:
                    continue
                y_local = y_off - y_strip_start

                for col_idx in range(n_cols):
                    x_off = col_idx * STRIDE
                    if x_off + TILE_SIZE > width:
                        continue

                    # check coarse mask first (cheap)
                    cx  = col_idx * stride_c
                    cy  = row_idx * tile_size_c // tile_size_c * stride_c
                    cx2 = min(cx + tile_size_c, ds_w)
                    cy2 = min(cy + tile_size_c, ds_h)
                    if cx >= ds_w or cy >= ds_h:
                        continue
                    if coarse[cy:cy2, cx:cx2].sum() == 0:
                        continue

                    # extract tile from strip (RAM — no disk seek)
                    tile = strip_img[
                        y_local : y_local + TILE_SIZE,
                        x_off   : x_off   + TILE_SIZE,
                    ]

                    if tile.shape[0] < TILE_SIZE or tile.shape[1] < TILE_SIZE:
                        continue
                    if tile.mean() < 5:
                        continue

                    # YOLO inference
                    results = model_yolo.predict(
                        tile,
                        conf    = CONF_THRESH,
                        iou     = IOU_THRESH,
                        verbose = False,
                        device  = 0,
                    )

                    if len(results[0].boxes) > 0:
                        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                        confs      = results[0].boxes.conf.cpu().numpy()

                        ox, oy = rasterio.transform.xy(
                            transform, y_off, x_off, offset="ul"
                        )

                        geo_boxes = []
                        for bx, cf in zip(boxes_xyxy, confs):
                            x1,y1,x2,y2 = bx
                            geo_boxes.append({
                                "px_box" : [float(x1),float(y1),float(x2),float(y2)],
                                "geo_box": [
                                    float(ox + x1*res_m),
                                    float(oy - y1*res_m),
                                    float(ox + x2*res_m),
                                    float(oy - y2*res_m),
                                ],
                                "conf"   : float(cf),
                                "x_off"  : x_off,
                                "y_off"  : y_off,
                            })

                        village_boxes.append({
                            "tile" : f"r{row_idx:05d}_c{col_idx:05d}",
                            "x_off": x_off,
                            "y_off": y_off,
                            "epsg" : epsg,
                            "boxes": geo_boxes,
                            "img"  : tile.tolist(),
                        })

            # free strip from RAM immediately
            del strip_data, strip_img
            gc.collect()

        pbar.close()

    # save results
    boxes_json = [{k:v for k,v in e.items() if k!="img"}
                  for e in village_boxes]
    with open(box_path, "w") as f:
        json.dump({"village":village,"epsg":epsg,
                   "detections":boxes_json}, f)

    if village_boxes:
        imgs = np.stack([np.array(e["img"],dtype=np.uint8)
                         for e in village_boxes])
        np.save(img_npy, imgs)

    all_boxes[village] = village_boxes
    total_dets = sum(len(e["boxes"]) for e in village_boxes)
    print(f"    Detections: {total_dets:,} buildings in "
          f"{len(village_boxes):,} tiles")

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

    sam2_ckpt = os.path.join(BASE,"processed","models","sam2",
                              "sam2_hiera_base_plus.pt")
    sam2_cfg  = "sam2_hiera_b+.yaml"

    if not os.path.exists(sam2_ckpt):
        print("  Downloading SAM 2 base+ (~170MB)...")
        import urllib.request
        os.makedirs(os.path.dirname(sam2_ckpt), exist_ok=True)
        urllib.request.urlretrieve(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
            sam2_ckpt
        )
        print("  Downloaded.")

    sam2   = build_sam2(sam2_cfg, sam2_ckpt, device="cuda:0")
    pred   = SAM2ImagePredictor(sam2)
    print("  SAM 2 loaded.")

    for village in VILLAGES:
        mask_npy = os.path.join(MASK_DIR, f"{village}_masks.npy")
        if os.path.exists(mask_npy):
            print(f"\n  [{village}] already masked — skipping")
            continue

        if village not in all_boxes or not all_boxes[village]:
            print(f"\n  [{village}] SKIP — no detections")
            continue

        print(f"\n  [{village}]")
        vdata    = all_boxes[village]
        img_npy  = os.path.join(BOX_DIR, f"{village}_tiles.npy")
        if not os.path.exists(img_npy):
            print("    SKIP — tile images missing")
            continue

        tiles        = np.load(img_npy)
        vmasks       = []
        total_masks  = 0

        pbar = tqdm(enumerate(vdata), total=len(vdata),
                    desc=f"    SAM2 {village}", ncols=65, unit="tile")

        for idx, entry in pbar:
            if idx >= len(tiles) or not entry["boxes"]:
                continue
            img = tiles[idx]

            with torch.inference_mode():
                pred.set_image(img)
                combined = np.zeros(img.shape[:2], dtype=np.uint8)
                for bx in entry["boxes"]:
                    masks, scores, _ = pred.predict(
                        box=np.array(bx["px_box"]),
                        multimask_output=False,
                    )
                    if masks is not None and len(masks):
                        combined[masks[np.argmax(scores)] > 0] = 255
                        total_masks += 1

            vmasks.append({
                "tile" : entry["tile"],
                "x_off": entry["x_off"],
                "y_off": entry["y_off"],
                "mask" : combined,
            })

        pbar.close()

        if vmasks:
            np.save(mask_npy,
                    np.stack([m["mask"] for m in vmasks]))

            # QC overlays
            ovdir = os.path.join(OVERLAY_DIR, village)
            os.makedirs(ovdir, exist_ok=True)
            for i, m in enumerate(vmasks[:5]):
                bgr = cv2.cvtColor(tiles[i], cv2.COLOR_RGB2BGR)
                ov  = bgr.copy()
                ov[m["mask"]>0] = [0,255,0]
                cv2.imwrite(
                    os.path.join(ovdir, f"overlay_{i:03d}.png"),
                    cv2.addWeighted(bgr,0.6,ov,0.4,0)
                )

        print(f"    Masked: {total_masks:,} buildings → {mask_npy}")

    del sam2, pred
    torch.cuda.empty_cache()
    gc.collect()
    print("\n  SAM 2 unloaded.")

except Exception as e:
    print(f"  SAM 2 error: {e}")
    import traceback; traceback.print_exc()

print("\n" + "=" * 65)
print("  DONE")
print("=" * 65)
print(f"\n  Boxes   : {BOX_DIR}")
print(f"  Masks   : {MASK_DIR}")
print(f"  Overlays: {OVERLAY_DIR}")
print(f"\n  Next: python scripts\\08_extract_roof_chips.py")
print("\n" + "=" * 65 + "\n")
