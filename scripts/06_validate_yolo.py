# D:\SVAM\scripts\06_validate_yolo.py
# Validates best.pt on the held-out test set
# Prints per-class metrics, confusion matrix, saves predictions
#
# Run: (svamitva) D:\SVAM> python scripts\06_validate_yolo.py

import os
import torch
from ultralytics import YOLO

BASE      = r"D:\SVAM"
DATA_YAML = os.path.join(BASE, "processed", "dataset", "dataset.yaml")
BEST_PT   = os.path.join(BASE, "processed", "models", "yolo", "svam_buildings", "weights", "best.pt")
VAL_DIR   = os.path.join(BASE, "processed", "models", "yolo", "svam_validation")
os.makedirs(VAL_DIR, exist_ok=True)

print("\n" + "=" * 65)
print("  SVAM-AiMapper — YOLO11 Validation on Test Set")
print("=" * 65)

if not os.path.exists(BEST_PT):
    print(f"  ERROR: best.pt not found at {BEST_PT}")
    exit(1)

size_mb = os.path.getsize(BEST_PT) / 1e6
print(f"  Weights  : {BEST_PT}")
print(f"  Size     : {size_mb:.1f} MB")
print(f"  Dataset  : {DATA_YAML}")
print(f"  Split    : test")
print()

# ── Load model ────────────────────────────────────────────────
model = YOLO(BEST_PT)

# ── Validate on test split ────────────────────────────────────
print("  Running validation on test set ...")
metrics = model.val(
    data    = DATA_YAML,
    split   = "test",
    imgsz   = 640,
    batch   = 16,
    device  = 0,
    workers = 0,
    project = VAL_DIR,
    name    = "test_results",
    plots   = True,
    save_json = False,
    conf    = 0.25,
    iou     = 0.6,
    verbose = True,
)

# ── Print results ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  TEST SET VALIDATION RESULTS")
print("=" * 65)

map50    = float(metrics.box.map50)
map5095  = float(metrics.box.map)
prec     = float(metrics.box.mp)
recall   = float(metrics.box.mr)

print(f"\n  Precision   : {prec:.4f}   (target ≥ 0.80)")
print(f"  Recall      : {recall:.4f}   (target ≥ 0.80)")
print(f"  mAP@50      : {map50:.4f}   (target ≥ 0.78)")
print(f"  mAP@50-95   : {map5095:.4f}   (target ≥ 0.60)")

print(f"\n  Status:")
all_pass = True
for name, val, target in [
    ("Precision", prec,   0.80),
    ("Recall",    recall, 0.80),
    ("mAP@50",    map50,  0.78),
    ("mAP@50-95", map5095,0.60),
]:
    status = "PASS" if val >= target else "FAIL"
    if val < target:
        all_pass = False
    print(f"    {name:<12} {val:.4f}  {'✓' if val >= target else '✗'}  {status}")

print(f"\n  Overall : {'ALL TARGETS MET — ready for SAM 2 inference' if all_pass else 'some targets missed — check training'}")
print(f"\n  Results saved to: {os.path.join(VAL_DIR, 'test_results')}")
print(f"    confusion_matrix.png")
print(f"    PR_curve.png")
print(f"    F1_curve.png")
print(f"\n  Next step: python scripts\\07_sam2_inference.py")
print("\n" + "=" * 65 + "\n")
