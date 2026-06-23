# D:\SVAM\scripts\07c_finetune_segformer.py
# Fine-tunes existing SegFormer checkpoint (IoU 0.8435)
# Uses 15000 train tiles per epoch for speed on HDD
# Target: IoU >= 0.86 in 3-5 epochs (~15 min each)
#
# Run: (svamitva) D:\SVAM> python scripts\07c_finetune_segformer.py

import os
import cv2
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
import segmentation_models_pytorch as smp
from transformers import SegformerConfig, SegformerForSemanticSegmentation
import torch.nn.functional as F

BASE       = r"D:\SVAM"
DATASET    = os.path.join(BASE, "processed", "dataset")
CKPT_IN    = r"F:\hackathon\checkpoints\segformer_best_fixed.pth"
SAVE_DIR   = os.path.join(BASE, "processed", "models", "segformer")
LOG_PATH   = os.path.join(BASE, "logs", "segformer_finetune.json")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

IMG_SIZE    = 512
BATCH_SIZE  = 16
EPOCHS      = 15
LR          = 2e-5
PATIENCE    = 5
NUM_WORKERS = 0
DEVICE      = "cuda:0"
TRAIN_SUBSET= 15000   # tiles per epoch
VAL_SUBSET  = 4000    # val tiles per epoch

print("\n" + "=" * 65)
print("  SVAM-AiMapper — SegFormer Fine-tune (subset sampling)")
print("=" * 65)

if not torch.cuda.is_available():
    print("  ERROR: CUDA not available"); exit(1)

print(f"  GPU        : {torch.cuda.get_device_name(0)}")
print(f"  VRAM       : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
print(f"  Checkpoint : {CKPT_IN}")
print(f"  Train/epoch: {TRAIN_SUBSET:,} tiles  (~15 min/epoch)")
print(f"  Val/epoch  : {VAL_SUBSET:,} tiles")
print()

class BuildingDataset(Dataset):
    def __init__(self, split, augment=False):
        self.img_dir  = os.path.join(DATASET, split, "images")
        self.mask_dir = os.path.join(DATASET, split, "masks")
        self.augment  = augment
        all_files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.endswith(".png")
        ])
        # sample subset for speed on HDD
        limit = TRAIN_SUBSET if augment else VAL_SUBSET
        random.seed(42)
        self.files = random.sample(all_files, min(limit, len(all_files)))
        print(f"  {split:<6}: {len(self.files):,} / {len(all_files):,} tiles sampled")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img   = cv2.imread(os.path.join(self.img_dir,  fname), cv2.IMREAD_COLOR)
        img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img   = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        mask  = cv2.imread(os.path.join(self.mask_dir, fname), cv2.IMREAD_GRAYSCALE)
        mask  = cv2.resize(mask, (IMG_SIZE, IMG_SIZE),
                           interpolation=cv2.INTER_NEAREST)
        mask  = (mask > 127).astype(np.int64)

        if self.augment:
            if np.random.rand() > 0.5:
                img  = cv2.flip(img, 1); mask = cv2.flip(mask, 1)
            if np.random.rand() > 0.5:
                img  = cv2.flip(img, 0); mask = cv2.flip(mask, 0)
            if np.random.rand() > 0.5:
                k = np.random.choice([1,2,3])
                img  = np.rot90(img,  k).copy()
                mask = np.rot90(mask, k).copy()
            if np.random.rand() > 0.5:
                alpha = np.random.uniform(0.8, 1.2)
                beta  = np.random.randint(-20, 20)
                img   = np.clip(img.astype(np.float32)*alpha+beta,
                                0, 255).astype(np.uint8)

        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return torch.FloatTensor(img), torch.LongTensor(mask)

# ── Load model ────────────────────────────────────────────────
print("  Loading SegFormer from checkpoint ...")
state = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
decoder_hidden = state["decode_head.linear_fuse.weight"].shape[0]

config = SegformerConfig(
    num_channels=3, num_encoder_blocks=4,
    depths=[3,4,18,3], sr_ratios=[8,4,2,1],
    hidden_sizes=[64,128,320,512], downsampling_rates=[4,8,16,32],
    num_attention_heads=[1,2,5,8], mlp_ratios=[4,4,4,4],
    decoder_hidden_size=decoder_hidden,
    num_labels=1, id2label={0:"building"}, label2id={"building":0},
)

model = SegformerForSemanticSegmentation(config)
model.load_state_dict(state, strict=True)
model = model.to(DEVICE)
print(f"  Model loaded  — starting IoU: 0.8435")

# ── Loss ──────────────────────────────────────────────────────
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary")
    def forward(self, logits, target):
        t = target.float().unsqueeze(1)
        return 0.5*self.bce(logits,t) + 0.5*self.dice(logits,t)

def compute_iou(pred, target, eps=1e-6):
    pb = (pred>0.5).float(); tb=(target>0).float()
    i  = (pb*tb).sum(); u=pb.sum()+tb.sum()-i
    return ((i+eps)/(u+eps)).item()

# ── Data ──────────────────────────────────────────────────────
print("\n  Loading datasets ...")
train_ds = BuildingDataset("train", augment=True)
val_ds   = BuildingDataset("val",   augment=False)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                      shuffle=True,  num_workers=0, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=0, pin_memory=True)

# ── Optimizer ─────────────────────────────────────────────────
optimizer = optim.AdamW([
    {"params": model.segformer.parameters(),   "lr": LR/5},
    {"params": model.decode_head.parameters(), "lr": LR},
], weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-7)
criterion = BCEDiceLoss()
scaler    = GradScaler("cuda")

# ── Train ─────────────────────────────────────────────────────
best_iou    = 0.8435
patience_ct = 0
history     = []

print(f"\n  Ep   TrainLoss   ValLoss   ValIoU         LR  Status")
print("  " + "-" * 60)

for epoch in range(1, EPOCHS+1):

    # resample tiles every epoch for diversity
    random.seed(epoch)
    train_ds.files = random.sample(
        sorted([f for f in os.listdir(train_ds.img_dir) if f.endswith(".png")]),
        TRAIN_SUBSET
    )

    model.train()
    tr_loss = 0.0; nb = 0
    for imgs, masks in train_dl:
        imgs = imgs.to(DEVICE); masks = masks.to(DEVICE)
        optimizer.zero_grad()
        with autocast("cuda"):
            out = model(pixel_values=imgs).logits
            out = F.interpolate(out,(IMG_SIZE,IMG_SIZE),
                                mode="bilinear",align_corners=False)
            loss = criterion(out, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        tr_loss += loss.item(); nb += 1
    tr_loss /= max(nb,1)

    model.eval()
    vl_loss = 0.0; vl_iou = 0.0; nv = 0
    with torch.no_grad():
        for imgs, masks in val_dl:
            imgs = imgs.to(DEVICE); masks = masks.to(DEVICE)
            with autocast("cuda"):
                out = model(pixel_values=imgs).logits
                out = F.interpolate(out,(IMG_SIZE,IMG_SIZE),
                                    mode="bilinear",align_corners=False)
                loss = criterion(out, masks)
            probs = torch.sigmoid(out[:,0])
            vl_loss += loss.item()
            vl_iou  += compute_iou(probs.cpu(), masks.cpu())
            nv += 1
    vl_loss /= max(nv,1); vl_iou /= max(nv,1)
    scheduler.step()
    cur_lr = scheduler.get_last_lr()[0]

    status = ""
    if vl_iou > best_iou:
        best_iou = vl_iou; patience_ct = 0
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(),
            "best_iou": best_iou, "config": config.to_dict(),
        }, os.path.join(SAVE_DIR, "segformer_finetuned.pth"))
        status = "BEST"
    else:
        patience_ct += 1

    print(f"  {epoch:>4}/{EPOCHS:<4}  {tr_loss:>10.4f}  "
          f"{vl_loss:>8.4f}  {vl_iou:>7.4f}  {cur_lr:>9.7f}  {status}")

    history.append({"epoch":epoch,"train_loss":round(tr_loss,4),
                    "val_loss":round(vl_loss,4),"val_iou":round(vl_iou,4)})
    with open(LOG_PATH,"w") as f: json.dump(history,f,indent=2)

    if vl_iou >= 0.86:
        print(f"\n  Target IoU 0.86 reached at epoch {epoch}!")
        break
    if patience_ct >= PATIENCE:
        print(f"\n  Early stopping at epoch {epoch}")
        break

print("\n" + "="*65)
print("  FINE-TUNE COMPLETE")
print("="*65)
bp = os.path.join(SAVE_DIR,"segformer_finetuned.pth")
if os.path.exists(bp):
    c2 = torch.load(bp,map_location="cpu",weights_only=False)
    print(f"\n  Best epoch : {c2['epoch']}")
    print(f"  Best IoU   : {c2['best_iou']:.4f}")
    print(f"  Status     : {'PASS' if c2['best_iou']>=0.86 else 'needs more epochs'}")
    print(f"  Saved at   : {bp}")
print(f"\n  Next step: python scripts\\07b_segformer_inference.py")
print("\n" + "="*65+"\n")
