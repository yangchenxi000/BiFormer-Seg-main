import os
import argparse
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from tqdm import tqdm
import torch.optim as optim

from loss.losses import DiceLoss
from data.load_qata_dataloader import QaTaCovid19DataLoader

from model.Encoder import ImageEncoderWithCrossAttentionFusion
from model.Decoder import UnifiedMaskDecoder



def dice_score_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-8, thr: float = 0.5) -> float:
    prob = torch.sigmoid(logits)
    pred = (prob > thr).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()



def dice_score_from_binary(pred01: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    pred = (pred01 > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


def mask_to_box_xyxy(mask01: torch.Tensor) -> torch.Tensor:
    if mask01.dim() == 3:
        mask01 = mask01[0]
    H, W = mask01.shape[-2], mask01.shape[-1]
    m = mask01 > 0.5
    if m.sum() == 0:
        return torch.tensor([0.0, 0.0, float(W - 1), float(H - 1)], dtype=torch.float32)
    ys, xs = torch.where(m)
    x0 = xs.min().item()
    y0 = ys.min().item()
    x1 = xs.max().item()
    y1 = ys.max().item()
    return torch.tensor([float(x0), float(y0), float(x1), float(y1)], dtype=torch.float32)


def chw_to_uint8_hwc_rgb(img: torch.Tensor) -> "numpy.ndarray":
    import numpy as np

    if img.dim() != 3:
        raise ValueError(f"img must be [C,H,W], got {tuple(img.shape)}")

    c, h, w = img.shape
    if c == 1:
        img = img.repeat(3, 1, 1)
    elif c != 3:
        img = img[:3]

    x = img.detach().float().cpu()
    x_min = float(x.min())
    x_max = float(x.max())
    if x_max - x_min < 1e-6:
        x = torch.zeros_like(x)
    else:
        x = (x - x_min) / (x_max - x_min)

    x = (x * 255.0).clamp(0, 255).byte()
    x = x.permute(1, 2, 0).contiguous().numpy()  
    return x


def resize_to_square(img: torch.Tensor, mask: torch.Tensor, size: int = 1024) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    img: [C,H,W], mask: [1,H,W] -> both resized to [C,size,size], [1,size,size]
    """
    img2 = F.interpolate(img.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)
    mask2 = F.interpolate(mask.unsqueeze(0), size=(size, size), mode="nearest").squeeze(0)
    return img2, mask2



class SAMSegmenter:
    def __init__(self, sam_ckpt: str, sam_type: str = "vit_b", device: str = "cuda"):
        self.device = torch.device(device)

        from segment_anything import sam_model_registry, SamPredictor  # type: ignore

        if not os.path.exists(sam_ckpt):
            raise FileNotFoundError(f"SAM checkpoint not found: {sam_ckpt}")

        sam = sam_model_registry[sam_type](checkpoint=sam_ckpt)
        sam.to(self.device)
        sam.eval()
        self.predictor = SamPredictor(sam)

    def predict(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        preds = []

        for i in range(B):
            img_i = images[i]
            m_i = masks[i]
            box = mask_to_box_xyxy(m_i)  
            img_np = chw_to_uint8_hwc_rgb(img_i)
            self.predictor.set_image(img_np)
            box_np = box.cpu().numpy()
            pred_mask, _, _ = self.predictor.predict(
                box=box_np[None, :],
                multimask_output=False,
            )
            pred = torch.from_numpy(pred_mask.astype("float32")).unsqueeze(1)  
            preds.append(pred)

        preds = torch.cat(preds, dim=0).to(images.device)  
        return preds


class EfficientSAMSegmenter:
    def __init__(self, efficient_sam_ckpt: str, efficient_sam_type: str = "vitt", device: str = "cuda"):
        self.device = torch.device(device)

        if not os.path.exists(efficient_sam_ckpt):
            raise FileNotFoundError(f"EfficientSAM checkpoint not found: {efficient_sam_ckpt}")

        from efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits  # type: ignore
        from efficient_sam.efficient_sam import EfficientSamPredictor  # type: ignore

        if efficient_sam_type.lower() == "vitt":
            model = build_efficient_sam_vitt(checkpoint=efficient_sam_ckpt)
        elif efficient_sam_type.lower() == "vits":
            model = build_efficient_sam_vits(checkpoint=efficient_sam_ckpt)
        else:
            raise ValueError(f"Unknown efficient_sam_type: {efficient_sam_type} (use vitt/vits)")

        model.to(self.device)
        model.eval()
        self.predictor = EfficientSamPredictor(model)

    def predict(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        preds = []

        for i in range(B):
            img_i = images[i]
            m_i = masks[i]
            box = mask_to_box_xyxy(m_i)

            img_np = chw_to_uint8_hwc_rgb(img_i)
            self.predictor.set_image(img_np)

            box_np = box.cpu().numpy()
            pred_mask, _, _ = self.predictor.predict(
                box=box_np[None, :],
                multimask_output=False,
            )
            pred = torch.from_numpy(pred_mask.astype("float32")).unsqueeze(1)
            preds.append(pred)

        return torch.cat(preds, dim=0).to(images.device)


class SAM2Segmenter:
    def __init__(self, sam2_cfg: str, sam2_ckpt: str, device: str = "cuda"):
        self.device = torch.device(device)

        if not os.path.exists(sam2_cfg):
            raise FileNotFoundError(f"SAM2 config not found: {sam2_cfg}")
        if not os.path.exists(sam2_ckpt):
            raise FileNotFoundError(f"SAM2 checkpoint not found: {sam2_ckpt}")

        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

        model = build_sam2(sam2_cfg, sam2_ckpt, device=str(self.device))
        model.eval()
        self.predictor = SAM2ImagePredictor(model)

    def predict(self, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        preds = []

        for i in range(B):
            img_i = images[i]
            m_i = masks[i]
            box = mask_to_box_xyxy(m_i)

            img_np = chw_to_uint8_hwc_rgb(img_i)
            self.predictor.set_image(img_np)

            box_np = box.cpu().numpy()
            pred_mask, _, _ = self.predictor.predict(
                box=box_np[None, :],
                multimask_output=False,
            )
            pred = torch.from_numpy(pred_mask.astype("float32")).unsqueeze(1)
            preds.append(pred)

        return torch.cat(preds, dim=0).to(images.device)


def run_eval_biformer(image_encoder, mask_decoder, dataloader, bce_loss, dice_loss, device):
    image_encoder.eval()
    mask_decoder.eval()

    total_loss = 0.0
    total_dice = 0.0
    n = 0
    last_batch = None

    for images, masks, texts in dataloader:
        images = images.to(device)
        masks = masks.to(device).float()

        img_feats = image_encoder(images)
        out = mask_decoder(img_feats, list(texts), return_dict=True)
        logits = out["mask"]

        if logits.shape != masks.shape:
            masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")

        loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

        total_loss += float(loss.item()) * images.size(0)
        total_dice += float(dice_score_from_logits(logits, masks)) * images.size(0)
        n += images.size(0)

        last_batch = (logits.detach().cpu(), masks.detach().cpu())

    if n == 0:
        return 0.0, 0.0, None
    return total_loss / n, total_dice / n, last_batch


def train_biformer(args):
    os.makedirs(args.save_dir, exist_ok=True)
    resume_model_path = os.path.join(args.save_dir, "model_last.pt")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    base_loader = QaTaCovid19DataLoader(args.image_root, args.mask_root, args.csv_path, batch_size=args.batch_size)
    full_dataloader = base_loader.get_loader()
    full_dataset = full_dataloader.dataset

    n_total = len(full_dataset)
    n_val = max(1, int(n_total * args.val_ratio))
    n_train = max(1, n_total - n_val)

    g = torch.Generator().manual_seed(args.seed)
    train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=g)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)

    image_encoder = ImageEncoderWithCrossAttentionFusion().to(device)
    mask_decoder = UnifiedMaskDecoder().to(device)

    optimizer = optim.AdamW(list(image_encoder.parameters()) + list(mask_decoder.parameters()), lr=args.lr, weight_decay=args.weight_decay)

    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()

    start_epoch = 0
    best_val_dice = -1.0
    epochs_no_improve = 0

    if args.resume and os.path.exists(resume_model_path):
        checkpoint = torch.load(resume_model_path, map_location=device)
        image_encoder.load_state_dict(checkpoint["image_encoder"])
        mask_decoder.load_state_dict(checkpoint["mask_decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_val_dice = float(checkpoint.get("best_val_dice", -1.0))
        epochs_no_improve = int(checkpoint.get("epochs_no_improve", 0))
        print(f"Resumed training from epoch {start_epoch} | best_val_dice={best_val_dice:.4f} | no_improve={epochs_no_improve}")

    for epoch in range(start_epoch, start_epoch + args.max_epochs):
        image_encoder.train()
        mask_decoder.train()

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{start_epoch + args.max_epochs}")
        epoch_loss = 0.0
        dice_total = 0.0
        n = 0

        for images, masks, texts in loop:
            images = images.to(device)
            masks = masks.to(device).float()

            img_feats = image_encoder(images)
            out = mask_decoder(img_feats, list(texts), return_dict=True)
            logits = out["mask"]

            if logits.shape != masks.shape:
                masks = F.interpolate(masks, size=logits.shape[-2:], mode="nearest")

            loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            epoch_loss += float(loss.item()) * bs
            dice_total += float(dice_score_from_logits(logits.detach(), masks)) * bs
            n += bs

            loop.set_postfix(loss=float(loss.item()), dice=(dice_total / max(n, 1)))

        train_avg_loss = epoch_loss / max(n, 1)
        train_avg_dice = dice_total / max(n, 1)

        val_avg_loss, val_avg_dice, val_last_batch = run_eval_biformer(image_encoder, mask_decoder, val_loader, bce_loss, dice_loss, device)

        print(f"Epoch {epoch + 1}: Train Loss={train_avg_loss:.4f}, Train Dice={train_avg_dice:.4f} | Val Loss={val_avg_loss:.4f}, Val Dice={val_avg_dice:.4f}")

        improved = (val_avg_dice > best_val_dice + args.min_delta)
        if improved:
            best_val_dice = val_avg_dice
            epochs_no_improve = 0
            torch.save(
                {
                    "image_encoder": image_encoder.state_dict(),
                    "mask_decoder": mask_decoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_dice": best_val_dice,
                    "epochs_no_improve": epochs_no_improve,
                },
                os.path.join(args.save_dir, "model_best.pt"),
            )
            if val_last_batch is not None:
                pred_cpu, gt_cpu = val_last_batch
                save_image(torch.sigmoid(pred_cpu[:1]), os.path.join(args.save_dir, "val_pred_best.png"))
                save_image(gt_cpu[:1], os.path.join(args.save_dir, "val_gt_best.png"))
        else:
            epochs_no_improve += 1

        torch.save(
            {
                "image_encoder": image_encoder.state_dict(),
                "mask_decoder": mask_decoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_val_dice": best_val_dice,
                "epochs_no_improve": epochs_no_improve,
            },
            resume_model_path,
        )

        if args.save_every > 0 and ((epoch + 1) % args.save_every == 0):
            torch.save(
                {
                    "image_encoder": image_encoder.state_dict(),
                    "mask_decoder": mask_decoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                },
                os.path.join(args.save_dir, f"model_epoch{epoch + 1}.pt"),
            )

        if val_last_batch is not None and args.save_train_vis:
            with torch.no_grad():
                pred_vis = torch.sigmoid(logits.detach().cpu()[:1])
                gt_vis = masks.detach().cpu()[:1]
                save_image(pred_vis, os.path.join(args.save_dir, f"train_pred_epoch{epoch + 1}.png"))
                save_image(gt_vis, os.path.join(args.save_dir, f"train_gt_epoch{epoch + 1}.png"))

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch + 1}. Best Val Dice = {best_val_dice:.4f}")
            break


def eval_prompt_segmenter(args, segmenter):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    base_loader = QaTaCovid19DataLoader(args.image_root, args.mask_root, args.csv_path, batch_size=args.batch_size)
    full_dataloader = base_loader.get_loader()
    full_dataset = full_dataloader.dataset

    n_total = len(full_dataset)
    n_val = max(1, int(n_total * args.val_ratio))
    n_train = max(1, n_total - n_val)

    g = torch.Generator().manual_seed(args.seed)
    _, val_set = random_split(full_dataset, [n_train, n_val], generator=g)

    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)

    dice_total = 0.0
    n = 0
    saved = False

    for images, masks, texts in tqdm(val_loader, desc=f"Eval {args.mode}"):
        images = images.to(device)
        masks = masks.to(device).float()
        if args.prompt_resize is not None and args.prompt_resize > 0:
            imgs2, masks2 = [], []
            for i in range(images.size(0)):
                img_i, m_i = resize_to_square(images[i], masks[i], size=args.prompt_resize)
                imgs2.append(img_i.unsqueeze(0))
                masks2.append(m_i.unsqueeze(0))
            images = torch.cat(imgs2, dim=0)
            masks = torch.cat(masks2, dim=0)

        pred_masks = segmenter.predict(images, masks)  

        d = dice_score_from_binary(pred_masks, masks)
        bs = images.size(0)
        dice_total += float(d) * bs
        n += bs

        if (not saved) and args.save_vis:
            save_image(pred_masks[:1].detach().cpu(), os.path.join(args.save_dir, f"{args.mode}_pred.png"))
            save_image(masks[:1].detach().cpu(), os.path.join(args.save_dir, f"{args.mode}_gt.png"))
            saved = True

    avg_dice = dice_total / max(n, 1)
    print(f"[{args.mode}] Val Dice = {avg_dice:.4f}")
    return avg_dice


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--mode", type=str, default="biformer", choices=["biformer", "sam", "efficient_sam", "sam2"])

    p.add_argument("--image_root", type=str, required=True)
    p.add_argument("--mask_root", type=str, required=True)
    p.add_argument("--csv_path", type=str, required=True)
    p.add_argument("--save_dir", type=str, required=True)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--cpu", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.1)


    p.add_argument("--resume", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--max_epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--save_train_vis", action="store_true")


    p.add_argument("--prompt_resize", type=int, default=1024, help="Resize image/mask to square size for prompt baselines; set 0 to disable.")
    p.add_argument("--save_vis", action="store_true")


    p.add_argument("--sam_ckpt", type=str, default="")
    p.add_argument("--sam_type", type=str, default="vit_b")


    p.add_argument("--efficient_sam_ckpt", type=str, default="")
    p.add_argument("--efficient_sam_type", type=str, default="vitt")

    p.add_argument("--sam2_cfg", type=str, default="")
    p.add_argument("--sam2_ckpt", type=str, default="")

    return p.parse_args()


def main():
    args = parse_args()

    if args.mode == "biformer":
        train_biformer(args)
        return
    device_str = "cpu" if args.cpu else "cuda"

    if args.mode == "sam":
        if not args.sam_ckpt:
            raise ValueError("--sam_ckpt is required for --mode sam")
        segmenter = SAMSegmenter(sam_ckpt=args.sam_ckpt, sam_type=args.sam_type, device=device_str)
        eval_prompt_segmenter(args, segmenter)
        return

    if args.mode == "efficient_sam":
        if not args.efficient_sam_ckpt:
            raise ValueError("--efficient_sam_ckpt is required for --mode efficient_sam")
        segmenter = EfficientSAMSegmenter(efficient_sam_ckpt=args.efficient_sam_ckpt, efficient_sam_type=args.efficient_sam_type, device=device_str)
        eval_prompt_segmenter(args, segmenter)
        return

    if args.mode == "sam2":
        if not args.sam2_cfg or not args.sam2_ckpt:
            raise ValueError("--sam2_cfg and --sam2_ckpt are required for --mode sam2")
        segmenter = SAM2Segmenter(sam2_cfg=args.sam2_cfg, sam2_ckpt=args.sam2_ckpt, device=device_str)
        eval_prompt_segmenter(args, segmenter)
        return

    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
