# D:\SVAM\scripts\07b_segformer_inference.py
# Runs trained SegFormer-B3 on all 10 villages
# Outputs pixel masks per village → ready for roof chip extraction
# Low RAM — processes one tile at a time, no full TIF load
#
# Run AFTER 07_train_segformer.py completes
# Run: (svamitva) D:\SVAM> python scripts\07b_segformer_inference.py

import os
import gc
import cv2
import numpy as np
import torch
from torch.cuda.amp import autocast
import rasterio
from rasterio.windows import Window
import segmentation_models_pytorch as smp
import geopandas as gpd
import rasterio.features
from shapely.geometry import box
from tqdm import tqdm

BASE       = r"D:\SVAM"
DATA_DIR   = os.path.join(BASE, "organised_data")
BEST_PT    = os.path.join(BASE, "processed", "models",
                           "segformer", "best.pt")
OUT_DIR    = os.path.join(BASE, "processed", "segformer_masks")
os.makedirs(OUT_DIR, exist_ok=True)

TILE_SIZE  = 512
STRIDE     = 256
BANDS      = [1, 2, 3]
DEVICE     = "cuda:0"
THRESHOLD  = 0.5

VILLAGES = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
    and d.startswith(("cg_", "pb_"))
])

print("\n" + "=" * 65)
print("  SVAM-AiMapper — SegFormer-B3 Inference")
print("=" * 65)
print(f"  Villages : {len(VILLAGES)}")
print(f"  Weights  : {BEST_PT}")
print()

# ── Load model ────────────────────────────────────────────────
print("  Loading SegFormer-B3 ...")
model = smp.Segformer(
    encoder_name    = "mit_b3",
    encoder_weights = None,
    in_channels     = 3,
    classes         = 2,
)
ckpt = torch.load(BEST_PT, map_location="cpu")
model.load_state_dict(ckpt["model_state"])
model = model.to(DEVICE)
model.eval()
print(f"  Loaded epoch {ckpt['epoch']}  |  "
      f"Best IoU: {ckpt['best_iou']:.4f}")

summary = []

for village in VILLAGES:
    tif_path  = os.path.join(DATA_DIR, village, "orthophoto.tif")
    shp_path  = os.path.join(DATA_DIR, village, "buildings.shp")
    out_npy   = os.path.join(OUT_DIR,  f"{village}_seg_masks.npy")
    out_meta  = os.path.join(OUT_DIR,  f"{village}_meta.npy")

    if os.path.exists(out_npy):
        print(f"\n  [{village}] already done — skipping")
        continue

    if not os.path.exists(tif_path):
        print(f"\n  [{village}] SKIP — TIF not found")
        continue

    print(f"\n  [{village}]")

    # get building extent for clipping
    gdf = gpd.read_file(shp_path)

    with rasterio.open(tif_path) as src:
        epsg      = src.crs.to_epsg()
        transform = src.transform
        width     = src.width
        height    = src.height
        res_m     = abs(transform.a)
        tif_bounds = src.bounds

        # clip to building extent + buffer
        tif_geom = box(tif_bounds.left, tif_bounds.bottom,
                       tif_bounds.right, tif_bounds.top)
        gdf_clip = gdf[gdf.geometry.intersects(tif_geom)]

        if len(gdf_clip) == 0:
            print(f"    SKIP — no building overlap")
            continue

        bounds  = gdf_clip.total_bounds
        buf     = 200  # 200m buffer
        x_min   = max(bounds[0]-buf, tif_bounds.left)
        y_min   = max(bounds[1]-buf, tif_bounds.bottom)
        x_max   = min(bounds[2]+buf, tif_bounds.right)
        y_max   = min(bounds[3]+buf, tif_bounds.top)

        # convert to pixel coords
        col_off = int((x_min - tif_bounds.left) / res_m)
        row_off = int((tif_bounds.top  - y_max)  / res_m)
        crop_w  = int((x_max - x_min) / res_m)
        crop_h  = int((y_max - y_min) / res_m)

        col_off = max(0, col_off)
        row_off = max(0, row_off)
        crop_w  = min(crop_w, width  - col_off)
        crop_h  = min(crop_h, height - row_off)

        print(f"    TIF   : {width}x{height}px")
        print(f"    Crop  : {crop_w}x{crop_h}px  "
              f"(offset {col_off},{row_off})")

        n_cols = (crop_w  - TILE_SIZE) // STRIDE + 1
        n_rows = (crop_h  - TILE_SIZE) // STRIDE + 1
        total  = n_cols * n_rows
        print(f"    Tiles : {n_cols}x{n_rows} = {total:,}")

        tile_results = []

        pbar = tqdm(total=total, desc=f"    {village}",
                    ncols=65, unit="tile")

        for row_idx in range(n_rows):
            for col_idx in range(n_cols):
                x_off = col_off + col_idx * STRIDE
                y_off = row_off + row_idx * STRIDE

                if (x_off + TILE_SIZE > width or
                    y_off + TILE_SIZE > height):
                    pbar.update(1)
                    continue

                # read tile
                window   = Window(x_off, y_off,
                                  TILE_SIZE, TILE_SIZE)
                img_data = src.read(BANDS, window=window)
                img_hw   = np.transpose(
                    img_data, (1,2,0)).astype(np.uint8)

                if img_hw.mean() < 5:
                    pbar.update(1)
                    continue

                # preprocess
                img_norm = img_hw.astype(np.float32) / 255.0
                img_t    = torch.FloatTensor(
                    np.transpose(img_norm, (2,0,1))
                ).unsqueeze(0).to(DEVICE)

                # inference
                with torch.no_grad(), autocast():
                    pred  = model(img_t)
                    probs = torch.softmax(pred, dim=1)
                    mask  = (probs[0,1] > THRESHOLD).cpu().numpy()

                if mask.sum() > 0:
                    # get geographic origin of tile
                    ox, oy = rasterio.transform.xy(
                        transform, y_off, x_off, offset="ul"
                    )
                    tile_results.append({
                        "tile" : f"r{row_idx:05d}_c{col_idx:05d}",
                        "x_off": x_off,
                        "y_off": y_off,
                        "ox"   : float(ox),
                        "oy"   : float(oy),
                        "mask" : mask.astype(np.uint8),
                        "img"  : img_hw,
                    })

                pbar.update(1)

        pbar.close()

    if tile_results:
        masks = np.stack([t["mask"] for t in tile_results])
        imgs  = np.stack([t["img"]  for t in tile_results])
        meta  = [{k:v for k,v in t.items()
                  if k not in ["mask","img"]}
                 for t in tile_results]

        np.save(out_npy,  masks)
        np.save(out_meta, np.array(meta, dtype=object))

        # save tile images for roof chip extraction
        img_npy = os.path.join(OUT_DIR, f"{village}_tile_imgs.npy")
        np.save(img_npy, imgs)

        # QC overlays
        ovdir = os.path.join(OUT_DIR, "overlays", village)
        os.makedirs(ovdir, exist_ok=True)
        for i in range(min(5, len(tile_results))):
            bgr = cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR)
            ov  = bgr.copy()
            ov[masks[i] > 0] = [0, 255, 0]
            cv2.imwrite(
                os.path.join(ovdir, f"overlay_{i:03d}.png"),
                cv2.addWeighted(bgr, 0.6, ov, 0.4, 0))

        n_bldg = sum(t["mask"].sum() > 0 for t in tile_results)
        print(f"    Saved : {len(tile_results):,} tiles with masks")
        print(f"    Bldgs : {n_bldg:,} tiles have building pixels")
        summary.append((village, len(tile_results), n_bldg, "OK"))
    else:
        print(f"    WARNING: no building masks found")
        summary.append((village, 0, 0, "NO_MASKS"))

    gc.collect()
    torch.cuda.empty_cache()

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SEGFORMER INFERENCE SUMMARY")
print("=" * 65)
print(f"\n  {'Village':<22} {'Tiles':>7} {'Bldg tiles':>11}  Status")
print("  " + "-" * 50)
for village, tiles, bldg, status in summary:
    print(f"  {village:<22} {tiles:>7,} {bldg:>11,}  {status}")

print(f"\n  Masks saved : {OUT_DIR}")
print(f"\n  Next step: python scripts\\08_extract_roof_chips.py")
print("\n" + "=" * 65 + "\n")
