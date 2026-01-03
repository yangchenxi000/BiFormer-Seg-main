import os
import json
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image

from data.load_qata_dataloader import QaTaCovid19DataLoader

from train_modes import (
    SAMSegmenter,
    EfficientSAMSegmenter,
    SAM2Segmenter,
    resize_to_square,
    dice_score_from_binary,
    run_eval_biformer,
)



def eval_prompt_on_loader(dataloader, segmenter, device, prompt_resize: int = 1024):
    dice_total = 0.0
    n = 0
    last_batch = None

    for images, masks, _texts in dataloader:
        images = images.to(device)
        masks = masks.to(device).float()

        if prompt_resize is not None and prompt_resize > 0:
            imgs2, masks2 = [], []
            for i in range(images.size(0)):
                img_i, m_i = resize_to_square(images[i], masks[i], size=prompt_resize)
                imgs2.append(img_i.unsqueeze(0))
                masks2.append(m_i.unsqueeze(0))
            images = torch.cat(imgs2, dim=0)
            masks = torch.cat(masks2, dim=0)

        pred_masks = segmenter.predict(images, masks)

        if pred_masks.shape != masks.shape:
            masks = F.interpolate(masks, size=pred_masks.shape[-2:], mode="nearest")

        d = dice_score_from_binary(pred_masks, masks)
        bs = images.size(0)
        dice_total += float(d) * bs
        n += bs

        last_batch = (pred_masks.detach().cpu(), masks.detach().cpu())

    if n == 0:
        return 0.0, None
    return dice_total / n, last_batch


def build_test_loader(args):
    base_loader = QaTaCovid19DataLoader(args.image_root, args.mask_root, args.csv_path, batch_size=args.batch_size)
    full_loader = base_loader.get_loader()
    dataset = full_loader.dataset

    n_total = len(dataset)
    n_val = max(1, int(n_total * args.val_ratio))
    n_test = max(1, int(n_total * args.test_ratio))
    n_train = max(1, n_total - n_val - n_test)
    if n_train + n_val + n_test != n_total:
        n_train = n_total - n_val - n_test

    g = torch.Generator().manual_seed(args.seed)
    _train_set, _val_set, test_set = random_split(dataset, [n_train, n_val, n_test], generator=g)

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return test_loader


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["biformer", "sam", "efficient_sam", "sam2"])

    p.add_argument("--image_root", type=str, required=True)
    p.add_argument("--mask_root", type=str, required=True)
    p.add_argument("--csv_path", type=str, required=True)
    p.add_argument("--save_dir", type=str, required=True)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--cpu", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)

    p.add_argument("--save_vis", action="store_true")
    p.add_argument("--prompt_resize", type=int, default=1024)

    p.add_argument("--biformer_ckpt", type=str, default=None)

    p.add_argument("--sam_ckpt", type=str, default=None)
    p.add_argument("--sam_type", type=str, default="vit_b")

    p.add_argument("--efficient_sam_ckpt", type=str, default=None)
    p.add_argument("--efficient_sam_type", type=str, default="vitt")

    p.add_argument("--sam2_cfg", type=str, default=None)
    p.add_argument("--sam2_ckpt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) else "cpu")
    print(f"Using device: {device}")

    test_loader = build_test_loader(args)

    metrics = {"mode": args.mode}

    if args.mode == "biformer":
        from model.Encoder import ImageEncoderWithCrossAttentionFusion
        from model.Mask_Decoder import UnifiedMaskDecoder
        from loss.losses import DiceLoss

        image_encoder = ImageEncoderWithCrossAttentionFusion().to(device)
        mask_decoder = UnifiedMaskDecoder().to(device)

        ckpt_path = args.biformer_ckpt or os.path.join(args.save_dir, "model_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"BiFormer checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=device)
        if isinstance(checkpoint, dict) and "image_encoder" in checkpoint:
            image_encoder.load_state_dict(checkpoint["image_encoder"], strict=True)
        else:
            image_encoder.load_state_dict(checkpoint, strict=False)
        if isinstance(checkpoint, dict) and "mask_decoder" in checkpoint:
            mask_decoder.load_state_dict(checkpoint["mask_decoder"], strict=True)

        bce_loss = nn.BCEWithLogitsLoss()
        dice_loss = DiceLoss()

        test_loss, test_dice, last_batch = run_eval_biformer(
            image_encoder=image_encoder,
            mask_decoder=mask_decoder,
            dataloader=test_loader,
            bce_loss=bce_loss,
            dice_loss=dice_loss,
            device=device,
        )

        metrics["test_loss"] = float(test_loss)
        metrics["test_dice"] = float(test_dice)
        print(f"[biformer] Test Loss={test_loss:.4f} | Test Dice={test_dice:.4f}")

        if args.save_vis and last_batch is not None:
            logits, gt = last_batch
            save_image(torch.sigmoid(logits[:1]), os.path.join(args.save_dir, "test_biformer_pred.png"))
            save_image(gt[:1], os.path.join(args.save_dir, "test_biformer_gt.png"))

    else:
        if args.mode == "sam":
            if args.sam_ckpt is None:
                raise ValueError("--sam_ckpt is required for --mode sam")
            segmenter = SAMSegmenter(args.sam_ckpt, args.sam_type, device=device)
        elif args.mode == "efficient_sam":
            if args.efficient_sam_ckpt is None:
                raise ValueError("--efficient_sam_ckpt is required for --mode efficient_sam")
            segmenter = EfficientSAMSegmenter(args.efficient_sam_ckpt, args.efficient_sam_type, device=device)
        elif args.mode == "sam2":
            if args.sam2_cfg is None or args.sam2_ckpt is None:
                raise ValueError("--sam2_cfg and --sam2_ckpt are required for --mode sam2")
            segmenter = SAM2Segmenter(args.sam2_cfg, args.sam2_ckpt, device=device)
        else:
            raise ValueError(f"Unsupported mode: {args.mode}")

        test_dice, last_batch = eval_prompt_on_loader(test_loader, segmenter, device=device, prompt_resize=args.prompt_resize)
        metrics["test_dice"] = float(test_dice)
        print(f"[{args.mode}] Test Dice={test_dice:.4f}")

        if args.save_vis and last_batch is not None:
            pred, gt = last_batch
            save_image(pred[:1], os.path.join(args.save_dir, f"test_{args.mode}_pred.png"))
            save_image(gt[:1], os.path.join(args.save_dir, f"test_{args.mode}_gt.png"))

    out_path = os.path.join(args.save_dir, f"test_metrics_{args.mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics: {out_path}")


if __name__ == "__main__":
    main()
