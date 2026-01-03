import os
import json
import argparse
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from tqdm import tqdm

from model.Encoder import ImageEncoderWithCrossAttentionFusion
from model.Decoder import UnifiedMaskDecoder
from loss.losses import DiceLoss
from data.load_qata_dataloader import QaTaCovid19DataLoader


def dice_score_from_logits(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5, eps: float = 1e-8) -> float:
    prob = torch.sigmoid(logits)
    pred = (prob > thr).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


@torch.no_grad()
def run_eval(
    image_encoder: nn.Module,
    mask_decoder: nn.Module,
    dataloader: DataLoader,
    bce_loss: nn.Module,
    dice_loss: nn.Module,
    device: torch.device,
    thr: float = 0.5,
) -> Tuple[float, float, Tuple[torch.Tensor, torch.Tensor]]:
    image_encoder.eval()
    mask_decoder.eval()

    total_loss = 0.0
    total_dice = 0.0
    n = 0

    last_pred_cpu, last_gt_cpu = None, None

    for images, masks, texts in tqdm(dataloader, desc="Testing"):
        images = images.to(device)
        masks = masks.to(device).float()

        img_feats = image_encoder(images, return_dict=True)
        pred_logits, _ = mask_decoder(img_feats, list(texts), return_dict=False)  # logits

        if pred_logits.shape != masks.shape:
            masks = F.interpolate(masks, size=pred_logits.shape[-2:], mode="nearest")

        loss = 0.5 * bce_loss(pred_logits, masks) + 0.5 * dice_loss(pred_logits, masks)

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_dice += float(dice_score_from_logits(pred_logits, masks, thr=thr)) * bs
        n += bs

        last_pred_cpu = pred_logits.detach().cpu()
        last_gt_cpu = masks.detach().cpu()

    avg_loss = total_loss / max(n, 1)
    avg_dice = total_dice / max(n, 1)
    return avg_loss, avg_dice, (last_pred_cpu, last_gt_cpu)


def build_splits(dataset, val_ratio: float, test_ratio: float, seed: int):
    if not (0.0 <= val_ratio < 1.0) or not (0.0 <= test_ratio < 1.0) or (val_ratio + test_ratio >= 1.0):
        raise ValueError("Require 0<=val_ratio<1, 0<=test_ratio<1 and val_ratio+test_ratio<1")

    n_total = len(dataset)
    n_test = max(1, int(round(n_total * test_ratio))) if test_ratio > 0 else 0
    n_val = max(1, int(round(n_total * val_ratio))) if val_ratio > 0 else 0
    n_train = n_total - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Split too small: n_total={n_total}, n_train={n_train}, n_val={n_val}, n_test={n_test}")

    g = torch.Generator().manual_seed(seed)
    if n_test > 0:
        train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test], generator=g)
    else:
        train_set, val_set = random_split(dataset, [n_train, n_val], generator=g)
        test_set = None
    return train_set, val_set, test_set


def parse_args():
    p = argparse.ArgumentParser(description="Test script matched to your current train.py (ImageEncoderWithCrossAttentionFusion + UnifiedMaskDecoder).")
    p.add_argument("--image_root", type=str, required=True)
    p.add_argument("--mask_root", type=str, required=True)
    p.add_argument("--csv_path", type=str, required=True)

    p.add_argument("--ckpt", type=str, required=True, help="Path to model_best.pt or model_last.pt")
    p.add_argument("--save_dir", type=str, required=True)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dice_thr", type=float, default=0.5)

    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--pin_memory", action="store_true")
    p.add_argument("--save_vis", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    base_loader = QaTaCovid19DataLoader(args.image_root, args.mask_root, args.csv_path, batch_size=args.batch_size)
    full_dataloader = base_loader.get_loader()
    dataset = full_dataloader.dataset

    _, _, test_set = build_splits(dataset, args.val_ratio, args.test_ratio, args.seed)
    if test_set is None:
        raise RuntimeError("test_ratio=0 leads to no test split. Set --test_ratio > 0.")

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )

    image_encoder = ImageEncoderWithCrossAttentionFusion().to(device)
    mask_decoder = UnifiedMaskDecoder(
        image_in_dim=getattr(image_encoder, "out_channels", 512),
        token_dim=256,
        output_resolution=(256, 256),
        num_upsamples=3,
        iou_predict=True,
        freeze_text=True,
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    image_encoder.load_state_dict(ckpt["image_encoder"], strict=True)
    mask_decoder.load_state_dict(ckpt["mask_decoder"], strict=True)

    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()

    test_loss, test_dice, (pred_cpu, gt_cpu) = run_eval(
        image_encoder, mask_decoder, test_loader, bce_loss, dice_loss, device, thr=args.dice_thr
    )

    metrics = {
        "ckpt": os.path.abspath(args.ckpt),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "batch_size": args.batch_size,
        "dice_thr": args.dice_thr,
        "test_loss": float(test_loss),
        "test_dice": float(test_dice),
        "n_test": len(test_set),
    }

    out_json = os.path.join(args.save_dir, "test_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Test] loss={test_loss:.4f} dice={test_dice:.4f} | saved {out_json}")

    if args.save_vis and pred_cpu is not None and gt_cpu is not None:
        pred_prob = torch.sigmoid(pred_cpu[:1])
        gt = gt_cpu[:1]
        save_image(pred_prob, os.path.join(args.save_dir, "test_pred.png"))
        save_image(gt, os.path.join(args.save_dir, "test_gt.png"))
        print(f"[Vis] saved test_pred.png / test_gt.png to {args.save_dir}")


if __name__ == "__main__":
    main()
