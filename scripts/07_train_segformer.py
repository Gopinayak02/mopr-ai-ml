# D:\SVAM\scripts\07_train_segformer.py
# Trains SegFormer-B3 for building segmentation
# Uses existing 108,798 tiles + binary masks from Phase 3
# Target: IoU >= 86%
#
# Run: (svamitva) D:\SVAM> python scripts\07_train_segformer.py

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import segmentation_models_pytorch as smp
from tqdm import tqdm
import json

BASE       = r"D:\SVAM"
DATASET    = os.path.join(BASE, "processed", "dataset")
SAVE_DIR   = os.path.join(BASE, "processed", "models", "segformer")
LOG_PATH   = os.path.join(BASE, "logs", "segformer_training.json")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# ── Config ────────────────────────────────────────────────────
IMG_SIZE   = 512
BATCH_SIZE = 16       # safe for A4000 16GB with SegFormer-B3
EPOCHS     = 10
LR         = 6e-5
PATIENCE   = 5      # early stopping
NUM_WORKERS= 0       # Windows
DEVICE     = "cuda:0"

print("\n" + "=" * 65)
print("  SVAM-AiMapper — SegFormer-B3 Building Segmentation")
print("=" * 65)

if not torch.cuda.is_available():
    print("  ERROR: CUDA not available")
    exit(1)

gpu = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"  GPU    : {gpu}  |  VRAM: {vram:.1f}GB")
print(f"  Dataset: {DATASET}")
print(f"  Save   : {SAVE_DIR}")
print()

# ── Dataset ───────────────────────────────────────────────────
class BuildingDataset(Dataset):
    def __init__(self, split, augment=False):
        self.img_dir  = os.path.join(DATASET, split, "images")
        self.mask_dir = os.path.join(DATASET, split, "masks")
        self.augment  = augment
        self.files    = sorted([
            f for f in os.listdir(self.img_dir)
            if f.endswith(".png")
        ])
        print(f"  {split:<6}: {len(self.files):,} tiles")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        # load image
        img = cv2.imread(
            os.path.join(self.img_dir, fname),
            cv2.IMREAD_COLOR
        )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # load mask
        mask = cv2.imread(
            os.path.join(self.mask_dir, fname),
            cv2.IMREAD_GRAYSCALE
        )
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                          interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.int64)

        # augmentation
        if self.augment:
            if np.random.rand() > 0.5:
                img  = cv2.flip(img,  1)
                mask = cv2.flip(mask, 1)
            if np.random.rand() > 0.5:
                img  = cv2.flip(img,  0)
                mask = cv2.flip(mask, 0)
            if np.random.rand() > 0.5:
                k = np.random.choice([1, 2, 3])
                img  = np.rot90(img,  k).copy()
                mask = np.rot90(mask, k).copy()
            # brightness / contrast jitter
            if np.random.rand() > 0.5:
                alpha = np.random.uniform(0.8, 1.2)
                beta  = np.random.randint(-20, 20)
                img   = np.clip(img.astype(np.float32)*alpha + beta,
                                0, 255).astype(np.uint8)

        # normalise image to 0-1
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC → CHW

        return torch.FloatTensor(img), torch.LongTensor(mask)

# ── Loss: Dice + CE combined ──────────────────────────────────
class DiceCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss()
        self.dice = smp.losses.DiceLoss(mode="multiclass")

    def forward(self, pred, target):
        return 0.5 * self.ce(pred, target) + \
               0.5 * self.dice(pred, target)

# ── IoU metric ────────────────────────────────────────────────
def compute_iou(pred_mask, true_mask, eps=1e-6):
    pred_bin = (pred_mask == 1).float()
    true_bin = (true_mask == 1).float()
    inter    = (pred_bin * true_bin).sum()
    union    = pred_bin.sum() + true_bin.sum() - inter
    return ((inter + eps) / (union + eps)).item()

# ── Build model ───────────────────────────────────────────────
print("  Loading SegFormer-B3 (SMP) ...")
model = smp.Segformer(
    encoder_name    = "mit_b3",
    encoder_weights = "imagenet",
    in_channels     = 3,
    classes         = 2,
)
model = model.to(DEVICE)

n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"  Parameters: {n_params:.1f}M")

# ── Data loaders ──────────────────────────────────────────────
print("\n  Loading datasets ...")
train_ds = BuildingDataset("train", augment=True)
val_ds   = BuildingDataset("val",   augment=False)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                      shuffle=True,  num_workers=NUM_WORKERS,
                      pin_memory=True, persistent_workers=False)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=NUM_WORKERS,
                      pin_memory=True, persistent_workers=False)

# ── Optimizer + scheduler ─────────────────────────────────────
optimizer = optim.AdamW(model.parameters(), lr=LR,
                        weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-6
)
criterion = DiceCELoss()
scaler    = GradScaler()  # AMP

# ── Training loop ─────────────────────────────────────────────
best_iou    = 0.0
patience_ct = 0
history     = []

print(f"\n  Config:")
print(f"    Batch  : {BATCH_SIZE}")
print(f"    Epochs : {EPOCHS}  (patience: {PATIENCE})")
print(f"    LR     : {LR}")
print(f"    Loss   : Dice + CrossEntropy")
print()
print(f"  {'Ep':>4}  {'TrainLoss':>10}  {'ValLoss':>8}  "
      f"{'ValIoU':>7}  {'LR':>8}  Status")
print("  " + "-" * 60)

for epoch in range(1, EPOCHS + 1):
    # ── Train ─────────────────────────────────────────────────
    model.train()
    train_loss = 0.0
    n_batches  = 0

    for imgs, masks in train_dl:
        imgs  = imgs.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()
        with autocast():
            preds = model(imgs)
            loss  = criterion(preds, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        n_batches  += 1

    train_loss /= max(n_batches, 1)

    # ── Validate ──────────────────────────────────────────────
    model.eval()
    val_loss = 0.0
    val_iou  = 0.0
    n_val    = 0

    with torch.no_grad():
        for imgs, masks in val_dl:
            imgs  = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            with autocast():
                preds = model(imgs)
                loss  = criterion(preds, masks)

            pred_mask = preds.argmax(dim=1)
            iou = compute_iou(pred_mask.cpu(), masks.cpu())

            val_loss += loss.item()
            val_iou  += iou
            n_val    += 1

    val_loss /= max(n_val, 1)
    val_iou  /= max(n_val, 1)

    scheduler.step()
    cur_lr = scheduler.get_last_lr()[0]

    # ── Save best ──────────────────────────────────────────────
    is_best = val_iou > best_iou
    status  = ""
    if is_best:
        best_iou    = val_iou
        patience_ct = 0
        torch.save({
            "epoch"     : epoch,
            "model_state": model.state_dict(),
            "optimizer" : optimizer.state_dict(),
            "best_iou"  : best_iou,
        }, os.path.join(SAVE_DIR, "best.pt"))
        status = "BEST"
    else:
        patience_ct += 1

    print(f"  {epoch:>4}/{EPOCHS:<4}  {train_loss:>10.4f}  "
          f"{val_loss:>8.4f}  {val_iou:>7.4f}  "
          f"{cur_lr:>8.6f}  {status}")

    history.append({
        "epoch"     : epoch,
        "train_loss": round(train_loss, 4),
        "val_loss"  : round(val_loss,   4),
        "val_iou"   : round(val_iou,    4),
        "lr"        : round(cur_lr,     8),
    })

    # save training log
    with open(LOG_PATH, "w") as f:
        json.dump(history, f, indent=2)

    # early stopping
    if patience_ct >= PATIENCE:
        print(f"\n  Early stopping at epoch {epoch} "
              f"(no improvement for {PATIENCE} epochs)")
        break

# ── Final summary ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  TRAINING COMPLETE")
print("=" * 65)

best_pt = os.path.join(SAVE_DIR, "best.pt")
if os.path.exists(best_pt):
    ckpt = torch.load(best_pt, map_location="cpu")
    print(f"\n  Best epoch : {ckpt['epoch']}")
    print(f"  Best IoU   : {ckpt['best_iou']:.4f}  "
          f"(target ≥ 0.86)")
    status = "PASS" if ckpt['best_iou'] >= 0.86 else "needs more training"
    print(f"  Status     : {status}")
    print(f"  Saved at   : {best_pt}")

print(f"  Training log: {LOG_PATH}")
print(f"\n  Next step: python scripts\\07b_segformer_inference.py")
print("\n" + "=" * 65 + "\n")
