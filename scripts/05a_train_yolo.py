# D:\SVAM\scripts\05_train_yolo.py
# YOLO11m training — fixed callback, resume-safe
# Run: (svamitva) D:\SVAM> python scripts\05_train_yolo.py

import os
import torch
from ultralytics import YOLO

BASE      = r"D:\SVAM"
DATA_YAML = os.path.join(BASE, "processed", "dataset", "dataset.yaml")
MODEL_DIR = os.path.join(BASE, "processed", "models", "yolo")
LAST_PT   = os.path.join(MODEL_DIR, "svam_buildings", "weights", "last.pt")
BEST_PT   = os.path.join(MODEL_DIR, "svam_buildings", "weights", "best.pt")
os.makedirs(MODEL_DIR, exist_ok=True)

print("\n" + "=" * 70)
print("  SVAM-AiMapper — YOLO11 Building Detector Training")
print("=" * 70)

if not torch.cuda.is_available():
    print("  ERROR: CUDA not available")
    exit(1)

gpu_name = torch.cuda.get_device_name(0)
vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"  GPU    : {gpu_name}  |  VRAM: {vram_gb:.1f} GB")

# ── Auto-detect resume vs fresh start ────────────────────────
if os.path.exists(LAST_PT):
    print(f"  Mode   : RESUME from last.pt")
    print(f"  Weights: {LAST_PT}")
    model  = YOLO(LAST_PT)
    RESUME = True
else:
    print(f"  Mode   : FRESH training from yolo11m.pt")
    model  = YOLO(r"D:\SVAM\yolo11m.pt")
    RESUME = False

print(f"  Data   : {DATA_YAML}")
print(f"  Save   : {MODEL_DIR}")
print()
print("  Training output will show per-epoch metrics from Ultralytics.")
print("  Safe stop: Ctrl+C  — best.pt is saved automatically each epoch.")
print("  Monitor : open another terminal → nvidia-smi -l 10")
print("=" * 70 + "\n")

# ── Train ─────────────────────────────────────────────────────
results = model.train(
    data          = DATA_YAML,
    epochs        = 100,
    imgsz         = 640,
    batch         = 16,
    lr0           = 0.01,
    lrf           = 0.01,
    warmup_epochs = 3,
    patience      = 20,
    device        = 0,
    workers       = 0,
    project       = MODEL_DIR,
    name          = "svam_buildings",
    save_period   = -1,
    exist_ok      = True,
    resume        = RESUME,
    plots         = True,
    val           = True,
    hsv_h         = 0.015,
    hsv_s         = 0.7,
    hsv_v         = 0.4,
    degrees       = 10.0,
    translate     = 0.1,
    scale         = 0.5,
    flipud        = 0.3,
    fliplr        = 0.5,
    mosaic        = 1.0,
    iou           = 0.6,
    conf          = 0.25,
)

# ── Post-training summary ─────────────────────────────────────
print("\n" + "=" * 70)
print("  TRAINING COMPLETE")
print("=" * 70)

if os.path.exists(BEST_PT):
    size_mb = os.path.getsize(BEST_PT) / 1e6
    print(f"\n  Best weights : {BEST_PT}")
    print(f"  File size    : {size_mb:.1f} MB")
else:
    print(f"\n  WARNING: best.pt not found at {BEST_PT}")

print(f"\n  Results: {os.path.join(MODEL_DIR, 'svam_buildings')}")
print(f"\n  Next step: python scripts\\06_validate_yolo.py")
print("\n" + "=" * 70 + "\n")
