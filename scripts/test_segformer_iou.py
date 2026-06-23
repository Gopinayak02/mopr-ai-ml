# D:\SVAM\scripts\test_segformer_iou.py
# Tests IoU of existing SegFormer checkpoint
# Auto-detects architecture from checkpoint shape

import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
from tqdm import tqdm
from transformers import SegformerConfig, SegformerForSemanticSegmentation

CKPT    = r"F:\hackathon\checkpoints\segformer_best_fixed.pth"
VAL_IMG = r"D:\SVAM\processed\dataset\val\images"
VAL_MSK = r"D:\SVAM\processed\dataset\val\masks"
DEVICE  = "cuda:0"

print("Loading checkpoint ...")
state = torch.load(CKPT, map_location="cpu", weights_only=False)

# auto-detect decoder hidden size from checkpoint
decoder_hidden = state["decode_head.linear_fuse.weight"].shape[0]
encoder_depths  = [3, 4, 18, 3]   # MiT-B5
print(f"  Detected decoder hidden size : {decoder_hidden}")
print(f"  Using MiT-B5 encoder depths  : {encoder_depths}")

config = SegformerConfig(
    num_channels        = 3,
    num_encoder_blocks  = 4,
    depths              = [3, 4, 18, 3],
    sr_ratios           = [8, 4, 2, 1],
    hidden_sizes        = [64, 128, 320, 512],
    downsampling_rates  = [4, 8, 16, 32],
    num_attention_heads = [1, 2, 5, 8],
    mlp_ratios          = [4, 4, 4, 4],
    decoder_hidden_size = decoder_hidden,
    num_labels          = 1,
    id2label            = {0: "building"},
    label2id            = {"building": 0},
)

model = SegformerForSemanticSegmentation(config)
model.load_state_dict(state, strict=True)
model = model.to(DEVICE).eval()
print("Model loaded OK")

files = sorted(os.listdir(VAL_IMG))[:500]
ious  = []

for f in tqdm(files, ncols=65, desc="Evaluating"):
    img = cv2.imread(os.path.join(VAL_IMG, f))
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (512,512)).astype(np.float32) / 255.0
    inp = torch.FloatTensor(
        img.transpose(2,0,1)
    ).unsqueeze(0).to(DEVICE)

    msk = cv2.imread(os.path.join(VAL_MSK, f), 0)
    if msk is None:
        continue
    msk = (cv2.resize(msk, (512,512)) > 127).astype(np.uint8)

    with torch.no_grad():
        out  = model(pixel_values=inp).logits
        out  = F.interpolate(out, (512,512),
                             mode="bilinear", align_corners=False)
        pred = (torch.sigmoid(out[0,0]) > 0.5).cpu().numpy().astype(np.uint8)

    inter = (pred * msk).sum()
    union = pred.sum() + msk.sum() - inter
    if union > 0:
        ious.append(inter / (union + 1e-6))

mean_iou = float(np.mean(ious)) if ious else 0.0
print(f"\n  Val IoU on {len(ious)} samples : {mean_iou:.4f}")

if mean_iou >= 0.86:
    print("  STATUS : PASS — ready for 3-stage pipeline")
elif mean_iou >= 0.75:
    print("  STATUS : GOOD — usable, fine-tune recommended")
elif mean_iou >= 0.60:
    print("  STATUS : FAIR — needs fine-tuning on SVAM data")
else:
    print("  STATUS : POOR — retrain needed")
