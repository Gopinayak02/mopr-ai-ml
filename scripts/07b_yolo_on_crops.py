# D:\SVAM\scripts\07b_yolo_on_crops.py
# Runs YOLO + SAM2 on pre-cropped TIFs (small, fast)
# No more stuck progress — small crops fit in RAM easily
#
# Run AFTER 07a_precrop_tifs.py
# Run: (svamitva) D:\SVAM> python scripts\07b_yolo_on_crops.py

import os
import gc
import json
import cv2
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from ultralytics import YOLO
from tqdm import tqdm

BASE        = r"D:\SVAM"
CROP_DIR    = os.path.join(BASE, "processed", "cropped_tifs")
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
CONF_THRESH = 0.30
IOU_THRESH  = 0.45
BANDS       = [1, 2, 3]

VILLAGES = sorted([
    f.replace("_crop.tif","")
    for f in os.listdir(CROP_DIR)
    if f.endswith("_crop.tif")
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — YOLO + SAM2 on Cropped TIFs")
print("=" * 65)
print(f"  Villages : {len(VILLAGES)}")
print()

# ═══════════════════════════════════════════════════════════════
# STAGE 1 — YOLO on crops
# ═══════════════════════════════════════════════════════════════
print("  STAGE 1 — YOLO Detection on Cropped TIFs")
print("  " + "-" * 60)

model_yolo = YOLO(BEST_PT)
model_yolo.to("cuda:0")
all_boxes  = {}

for village in VILLAGES:
    crop_path = os.path.join(CROP_DIR, f"{village}_crop.tif")
    box_path  = os.path.join(BOX_DIR,  f"{village}_boxes.json")
    img_npy   = os.path.join(BOX_DIR,  f"{village}_tiles.npy")

    # resume
    if os.path.exists(box_path) and os.path.exists(img_npy):
        print(f"\n  [{village}] cached — skipping")
        with open(box_path) as f:
            data = json.load(f)
        tiles = np.load(img_npy)
        cached = []
        for i, det in enumerate(data["detections"]):
            cached.append({**det, "img": tiles[i].tolist()
                           if i < len(tiles) else []})
        all_boxes[village] = cached
        print(f"    {sum(len(e['boxes']) for e in cached):,} buildings loaded")
        continue

    if not os.path.exists(crop_path):
        print(f"\n  [{village}] SKIP — crop not found")
        continue

    print(f"\n  [{village}]")
    crop_gb = os.path.getsize(crop_path) / 1e9
    print(f"    Crop size : {crop_gb:.2f} GB")

    village_boxes = []

    with rasterio.open(crop_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)

        n_cols = (width  - TILE_SIZE) // STRIDE + 1
        n_rows = (height - TILE_SIZE) // STRIDE + 1
        total  = n_cols * n_rows
        print(f"    Dims  : {width}x{height}px  |  {n_cols}x{n_rows}={total:,} tiles")

        # read entire crop into RAM (small now!)
        print(f"    Loading crop into RAM ...")
        full_img = src.read(BANDS)               # (3, H, W)
        full_img = np.transpose(full_img,(1,2,0)).astype(np.uint8)  # HWC
        print(f"    RAM used : {full_img.nbytes/1e9:.2f} GB")

        pbar = tqdm(total=total, desc=f"    YOLO {village}",
                    ncols=65, unit="tile")

        for row_idx in range(n_rows):
            for col_idx in range(n_cols):
                x_off = col_idx * STRIDE
                y_off = row_idx * STRIDE
                if x_off+TILE_SIZE > width or y_off+TILE_SIZE > height:
                    pbar.update(1)
                    continue

                # extract from RAM — instant, no disk seek
                tile = full_img[y_off:y_off+TILE_SIZE,
                                x_off:x_off+TILE_SIZE]

                if tile.mean() < 5:
                    pbar.update(1)
                    continue

                results = model_yolo.predict(
                    tile, conf=CONF_THRESH, iou=IOU_THRESH,
                    verbose=False, device=0,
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
                            "px_box" : [float(x1),float(y1),
                                        float(x2),float(y2)],
                            "geo_box": [float(ox+x1*res_m),
                                        float(oy-y1*res_m),
                                        float(ox+x2*res_m),
                                        float(oy-y2*res_m)],
                            "conf"   : float(cf),
                            "x_off"  : x_off,
                            "y_off"  : y_off,
                        })
                    village_boxes.append({
                        "tile" : f"r{row_idx:05d}_c{col_idx:05d}",
                        "x_off": x_off, "y_off": y_off,
                        "epsg" : epsg,  "boxes": geo_boxes,
                        "img"  : tile.tolist(),
                    })
                pbar.update(1)
        pbar.close()
        del full_img
        gc.collect()

    # save
    with open(box_path,"w") as f:
        json.dump({"village":village,"epsg":epsg,
                   "detections":[{k:v for k,v in e.items()
                                  if k!="img"}
                                 for e in village_boxes]}, f)
    if village_boxes:
        np.save(img_npy, np.stack([
            np.array(e["img"],dtype=np.uint8)
            for e in village_boxes]))

    all_boxes[village] = village_boxes
    total_d = sum(len(e["boxes"]) for e in village_boxes)
    print(f"    Detections: {total_d:,} buildings in "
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
    if not os.path.exists(sam2_ckpt):
        print("  Downloading SAM 2 base+ (~170MB)...")
        import urllib.request
        os.makedirs(os.path.dirname(sam2_ckpt), exist_ok=True)
        urllib.request.urlretrieve(
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
            sam2_ckpt)
        print("  Downloaded.")

    sam2 = build_sam2("sam2_hiera_b+.yaml", sam2_ckpt, device="cuda:0")
    pred = SAM2ImagePredictor(sam2)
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
        vdata   = all_boxes[village]
        img_npy = os.path.join(BOX_DIR, f"{village}_tiles.npy")
        if not os.path.exists(img_npy):
            print("    SKIP — tile images missing")
            continue

        tiles   = np.load(img_npy)
        vmasks  = []
        n_masks = 0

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
                    m, s, _ = pred.predict(
                        box=np.array(bx["px_box"]),
                        multimask_output=False)
                    if m is not None and len(m):
                        combined[m[np.argmax(s)] > 0] = 255
                        n_masks += 1
            vmasks.append({"tile":entry["tile"],
                           "x_off":entry["x_off"],
                           "y_off":entry["y_off"],
                           "mask":combined})
        pbar.close()

        if vmasks:
            np.save(mask_npy,
                    np.stack([m["mask"] for m in vmasks]))
            ovdir = os.path.join(OVERLAY_DIR, village)
            os.makedirs(ovdir, exist_ok=True)
            for i, m in enumerate(vmasks[:5]):
                bgr = cv2.cvtColor(tiles[i], cv2.COLOR_RGB2BGR)
                ov  = bgr.copy()
                ov[m["mask"]>0] = [0,255,0]
                cv2.imwrite(
                    os.path.join(ovdir,f"overlay_{i:03d}.png"),
                    cv2.addWeighted(bgr,0.6,ov,0.4,0))

        print(f"    Masked: {n_masks:,} buildings → {mask_npy}")

    del sam2, pred
    torch.cuda.empty_cache()
    gc.collect()
    print("\n  SAM 2 unloaded.")

except Exception as e:
    print(f"  Error: {e}")
    import traceback; traceback.print_exc()

print("\n" + "=" * 65)
print("  DONE")
print("=" * 65)
print(f"\n  Masks   : {MASK_DIR}")
print(f"  Overlays: {OVERLAY_DIR}")
print(f"\n  Next: python scripts\\08_extract_roof_chips.py")
print("\n" + "=" * 65 + "\n")
