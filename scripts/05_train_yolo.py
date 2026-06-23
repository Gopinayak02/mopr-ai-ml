# D:\SVAM\scripts\05_train_yolo.py
# Trains YOLO11m with clean one-line-per-epoch terminal output
# Run: (svamitva) D:\SVAM> python scripts\05_train_yolo.py

import os
import torch
from ultralytics import YOLO
from ultralytics.utils import callbacks

BASE      = r"D:\SVAM"
DATA_YAML = os.path.join(BASE, "processed", "dataset", "dataset.yaml")
MODEL_DIR = os.path.join(BASE, "processed", "models", "yolo")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Pre-flight checks ─────────────────────────────────────────
print("\n" + "=" * 75)
print("  SVAM-AiMapper — YOLO11 Building Detector Training")
print("=" * 75)

if not torch.cuda.is_available():
    print("  ERROR: CUDA not available")
    exit(1)

gpu_name = torch.cuda.get_device_name(0)
vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"  GPU      : {gpu_name}  |  VRAM: {vram_gb:.1f} GB")
print(f"  Dataset  : {DATA_YAML}")
print(f"  Save dir : {MODEL_DIR}")

train_img_dir = os.path.join(BASE, "processed", "dataset", "train", "images")
n_train = len([f for f in os.listdir(train_img_dir) if f.endswith(".png")])
print(f"  Train    : {n_train:,} images")
print()
print(f"  {'Ep':>4}  {'GPU':>6}  {'BoxLoss':>8}  {'ClsLoss':>8}  {'DflLoss':>8}  {'mAP50':>7}  {'mAP50-95':>9}  {'Status'}")
print("  " + "-" * 72)

# ── Custom callback for one-line-per-epoch output ─────────────
best_map50 = 0.0

def on_train_epoch_end(trainer):
    ep       = trainer.epoch + 1
    epochs   = trainer.epochs
    loss     = trainer.loss_items  # box, cls, dfl
    mem      = f"{torch.cuda.memory_reserved(0)/1e9:.1f}G"

    box_loss = float(loss[0]) if len(loss) > 0 else 0.0
    cls_loss = float(loss[1]) if len(loss) > 1 else 0.0
    dfl_loss = float(loss[2]) if len(loss) > 2 else 0.0

    print(
        f"  {ep:>4}/{epochs:<4}  {mem:>6}  "
        f"{box_loss:>8.4f}  {cls_loss:>8.4f}  {dfl_loss:>8.4f}  "
        f"{'':>7}  {'':>9}  training...",
        end="\r"
    )

def on_val_end(validator):
    global best_map50
    ep     = validator.trainer.epoch + 1
    epochs = validator.trainer.epochs
    mem    = f"{torch.cuda.memory_reserved(0)/1e9:.1f}G"

    loss   = validator.trainer.loss_items
    box_loss = float(loss[0]) if len(loss) > 0 else 0.0
    cls_loss = float(loss[1]) if len(loss) > 1 else 0.0
    dfl_loss = float(loss[2]) if len(loss) > 2 else 0.0

    metrics  = validator.metrics
    map50    = float(metrics.box.map50)    if hasattr(metrics, "box") else 0.0
    map5095  = float(metrics.box.map)      if hasattr(metrics, "box") else 0.0

    is_best  = map50 > best_map50
    if is_best:
        best_map50 = map50

    status = "BEST" if is_best else ""

    print(
        f"  {ep:>4}/{epochs:<4}  {mem:>6}  "
        f"{box_loss:>8.4f}  {cls_loss:>8.4f}  {dfl_loss:>8.4f}  "
        f"{map50:>7.4f}  {map5095:>9.4f}  {status}"
    )

# ── Load model and attach callbacks ───────────────────────────
model = YOLO(r"D:\SVAM\yolo11m.pt")
model.add_callback("on_train_epoch_end", on_train_epoch_end)
model.add_callback("on_val_end",         on_val_end)

print(f"  Starting training — ~8-12 hrs on A4000. Safe to leave overnight.")
print(f"  Monitor GPU: open another terminal → nvidia-smi -l 5")
print(f"  Safe stop  : Ctrl+C  (best.pt is already saved each epoch)\n")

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
    plots         = True,
    val           = True,
    verbose       = False,    # suppress YOLO internal prints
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
print("\n" + "=" * 75)
print("  TRAINING COMPLETE")
print("=" * 75)

best_pt = os.path.join(MODEL_DIR, "svam_buildings", "weights", "best.pt")
if os.path.exists(best_pt):
    size_mb = os.path.getsize(best_pt) / 1e6
    print(f"\n  Best weights : {best_pt}")
    print(f"  File size    : {size_mb:.1f} MB")
    print(f"  Best mAP@50  : {best_map50:.4f}")
else:
    print(f"\n  WARNING: best.pt not found")

print(f"\n  Results saved to:")
print(f"    {os.path.join(MODEL_DIR, 'svam_buildings')}")
print(f"\n  Next step: python scripts\\06_validate_yolo.py")
print("\n" + "=" * 75 + "\n")
