# D:\SVAM\scripts\07b_yolo_on_crops.py
# Chunked YOLO inference — processes TIF in small column chunks
# Each chunk is max 2GB to avoid RAM overflow
# No full TIF load into RAM
#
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

TILE_SIZE    = 512
STRIDE       = 256
CONF_THRESH  = 0.30
IOU_THRESH   = 0.45
BANDS        = [1, 2, 3]
CHUNK_COLS   = 4096   # process this many columns at a time (~500MB per chunk)

VILLAGES = sorted([
    f.replace("_crop.tif", "")
    for f in os.listdir(CROP_DIR)
    if f.endswith("_crop.tif")
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — YOLO on Cropped TIFs (chunked, low RAM)")
print("=" * 65)
print(f"  Villages   : {len(VILLAGES)}")
print(f"  Chunk cols : {CHUNK_COLS}px per chunk (~500MB each)")
print()

# ═══════════════════════════════════════════════════════════════
# STAGE 1 — YOLO chunked detection
# ═══════════════════════════════════════════════════════════════
print("  STAGE 1 — YOLO Detection (chunked)")
print("  " + "-" * 60)

model_yolo = YOLO(BEST_PT)
model_yolo.to("cuda:0")
all_boxes  = {}

for village in VILLAGES:
    crop_path = os.path.join(CROP_DIR, f"{village}_crop.tif")
    box_path  = os.path.join(BOX_DIR,  f"{village}_boxes.json")
    img_npy   = os.path.join(BOX_DIR,  f"{village}_tiles.npy")

    # resume — skip cached villages
    if os.path.exists(box_path) and os.path.exists(img_npy):
        print(f"\n  [{village}] cached — skipping")
        with open(box_path) as f:
            data = json.load(f)
        tiles = np.load(img_npy)
        cached = []
        for i, det in enumerate(data["detections"]):
            entry = dict(det)
            entry["img"] = tiles[i].tolist() if i < len(tiles) else []
            cached.append(entry)
        all_boxes[village] = cached
        print(f"    {sum(len(e['boxes']) for e in cached):,} buildings loaded")
        continue

    if not os.path.exists(crop_path):
        print(f"\n  [{village}] SKIP — crop not found")
        continue

    print(f"\n  [{village}]")
    crop_gb = os.path.getsize(crop_path) / 1e9
    print(f"    Crop  : {crop_gb:.2f} GB")

    village_boxes = []

    with rasterio.open(crop_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)

        n_col_tiles = (width  - TILE_SIZE) // STRIDE + 1
        n_row_tiles = (height - TILE_SIZE) // STRIDE + 1
        n_chunks    = (width  + CHUNK_COLS - 1) // CHUNK_COLS

        chunk_mb = (CHUNK_COLS * height * 3) / 1e6
        print(f"    Dims  : {width}x{height}px")
        print(f"    Chunks: {n_chunks} x ~{chunk_mb:.0f}MB each")

        pbar = tqdm(
            range(n_chunks),
            desc  = f"    {village}",
            ncols = 65,
            unit  = "chunk",
        )

        for chunk_idx in pbar:
            x_chunk_start = chunk_idx * CHUNK_COLS
            x_chunk_end   = min(x_chunk_start + CHUNK_COLS + TILE_SIZE, width)
            chunk_w       = x_chunk_end - x_chunk_start

            if x_chunk_start >= width:
                break

            # read this column chunk sequentially
            chunk_win  = Window(x_chunk_start, 0, chunk_w, height)
            chunk_data = src.read(BANDS, window=chunk_win)
            chunk_img  = np.transpose(chunk_data, (1,2,0)).astype(np.uint8)

            del chunk_data
            gc.collect()

            # skip empty chunks
            if chunk_img.mean() < 3:
                del chunk_img
                gc.collect()
                continue

            # find tile columns within this chunk
            col_start = x_chunk_start // STRIDE
            col_end   = min((x_chunk_start + CHUNK_COLS) // STRIDE + 1,
                            n_col_tiles)

            for row_idx in range(n_row_tiles):
                y_off = row_idx * STRIDE
                if y_off + TILE_SIZE > height:
                    continue

                for col_idx in range(col_start, col_end):
                    x_off   = col_idx * STRIDE
                    x_local = x_off - x_chunk_start

                    if x_local < 0 or x_local + TILE_SIZE > chunk_w:
                        continue
                    if x_off + TILE_SIZE > width:
                        continue

                    # extract tile from chunk (in RAM)
                    tile = chunk_img[
                        y_off   : y_off   + TILE_SIZE,
                        x_local : x_local + TILE_SIZE,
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
                        ox, oy     = rasterio.transform.xy(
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
                            "x_off": x_off,
                            "y_off": y_off,
                            "epsg" : epsg,
                            "boxes": geo_boxes,
                            "img"  : tile.tolist(),
                        })

            del chunk_img
            gc.collect()

        pbar.close()

    # save results
    boxes_json = [{k:v for k,v in e.items() if k != "img"}
                  for e in village_boxes]
    with open(box_path, "w") as f:
        json.dump({"village":village, "epsg":epsg,
                   "detections":boxes_json}, f)

    if village_boxes:
        np.save(img_npy, np.stack([
            np.array(e["img"], dtype=np.uint8)
            for e in village_boxes
        ]))

    all_boxes[village] = village_boxes
    total_d = sum(len(e["boxes"]) for e in village_boxes)
    print(f"    Done: {total_d:,} buildings in {len(village_boxes):,} tiles")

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

    sam2_ckpt = os.path.join(BASE, "processed", "models", "sam2",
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
            ovdir = os.path.join(OVERLAY_DIR, village)
            os.makedirs(ovdir, exist_ok=True)
            for i, m in enumerate(vmasks[:5]):
                bgr = cv2.cvtColor(tiles[i], cv2.COLOR_RGB2BGR)
                ov  = bgr.copy()
                ov[m["mask"] > 0] = [0, 255, 0]
                cv2.imwrite(
                    os.path.join(ovdir, f"overlay_{i:03d}.png"),
                    cv2.addWeighted(bgr, 0.6, ov, 0.4, 0))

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
