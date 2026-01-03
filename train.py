import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from tqdm import tqdm
import torch.optim as optim

from model.Encoder import ImageEncoderWithCrossAttentionFusion
from model.Decoder import UnifiedMaskDecoder
from loss.losses import DiceLoss
from data.load_qata_dataloader import QaTaCovid19DataLoader


def dice_score_from_logits(logits, target, eps=1e-8, thr=0.5):
    prob = torch.sigmoid(logits)
    pred = (prob > thr).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


@torch.no_grad()
def run_eval(image_encoder, mask_decoder, dataloader, bce_loss, dice_loss, device):
    image_encoder.eval()
    mask_decoder.eval()

    total_loss = 0.0
    total_dice = 0.0
    n = 0
    last_batch = None

    for images, masks, texts in dataloader:
        images = images.to(device)
        masks = masks.to(device).float()

        img_feats = image_encoder(images, return_dict=True)
        pred_masks, _ = mask_decoder(img_feats, list(texts), return_dict=False)

        if pred_masks.shape != masks.shape:
            masks = F.interpolate(masks, size=pred_masks.shape[-2:], mode="nearest")

        loss = 0.5 * bce_loss(pred_masks, masks) + 0.5 * dice_loss(pred_masks, masks)

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_dice += dice_score_from_logits(pred_masks, masks) * bs
        n += bs

        last_batch = (pred_masks.detach().cpu(), masks.detach().cpu())

    return total_loss / max(n, 1), total_dice / max(n, 1), last_batch


def train():
    image_root = r"your/image/root/directory"
    mask_root = r"your/mask/root/directory"
    csv_path = r"your/annotation/csv/path.csv"
    save_path = r"your/output/checkpoint/folder"
    os.makedirs(save_path, exist_ok=True)

    resume = True
    resume_model_path = os.path.join(save_path, "model_last.pt")

    batch_size = 4
    val_ratio = 0.1
    seed = 42

    max_epochs = 20
    patience = 7
    min_delta = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_loader = QaTaCovid19DataLoader(image_root, mask_root, csv_path, batch_size=batch_size)
    full_dataloader = base_loader.get_loader()

    full_dataset = full_dataloader.dataset
    n_total = len(full_dataset)
    n_val = max(1, int(n_total * val_ratio))
    n_train = max(1, n_total - n_val)

    g = torch.Generator()
    g.manual_seed(seed)
    train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=g)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=getattr(full_dataloader, "num_workers", 0),
        pin_memory=getattr(full_dataloader, "pin_memory", False),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=getattr(full_dataloader, "num_workers", 0),
        pin_memory=getattr(full_dataloader, "pin_memory", False),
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

    optimizer = optim.AdamW(
        list(image_encoder.parameters()) + list(mask_decoder.parameters()),
        lr=1e-4,
        weight_decay=1e-2,
    )

    bce_loss = torch.nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()

    start_epoch = 0
    best_val_dice = -1.0
    epochs_no_improve = 0

    if resume and os.path.exists(resume_model_path):
        checkpoint = torch.load(resume_model_path, map_location=device)
        image_encoder.load_state_dict(checkpoint["image_encoder"])
        mask_decoder.load_state_dict(checkpoint["mask_decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_val_dice = float(checkpoint.get("best_val_dice", -1.0))
        epochs_no_improve = int(checkpoint.get("epochs_no_improve", 0))
        print(f"Resumed training from epoch {start_epoch} | best_val_dice={best_val_dice:.4f} | no_improve={epochs_no_improve}")

    for epoch in range(start_epoch, start_epoch + max_epochs):
        image_encoder.train()
        mask_decoder.train()

        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{start_epoch + max_epochs}")
        epoch_loss = 0.0
        dice_total = 0.0
        n = 0

        for images, masks, texts in loop:
            images = images.to(device)
            masks = masks.to(device).float()

            img_feats = image_encoder(images, return_dict=True)
            pred_masks, _ = mask_decoder(img_feats, list(texts), return_dict=False)

            if pred_masks.shape != masks.shape:
                masks = F.interpolate(masks, size=pred_masks.shape[-2:], mode="nearest")

            loss = 0.5 * bce_loss(pred_masks, masks) + 0.5 * dice_loss(pred_masks, masks)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = images.size(0)
            epoch_loss += loss.item() * bs
            dice_total += dice_score_from_logits(pred_masks, masks) * bs
            n += bs
            loop.set_postfix(loss=epoch_loss / max(n, 1), dice=dice_total / max(n, 1))

        train_avg_loss = epoch_loss / max(n, 1)
        train_avg_dice = dice_total / max(n, 1)

        val_avg_loss, val_avg_dice, val_last_batch = run_eval(
            image_encoder, mask_decoder, val_loader, bce_loss, dice_loss, device
        )

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_avg_loss:.4f}, Train Dice={train_avg_dice:.4f} | "
            f"Val Loss={val_avg_loss:.4f}, Val Dice={val_avg_dice:.4f}"
        )

        improved = (val_avg_dice > best_val_dice + min_delta)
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
                os.path.join(save_path, "model_best.pt"),
            )
            if val_last_batch is not None:
                pred_cpu, gt_cpu = val_last_batch
                save_image(torch.sigmoid(pred_cpu[:1]), os.path.join(save_path, "val_pred_best.png"))
                save_image(gt_cpu[:1], os.path.join(save_path, "val_gt_best.png"))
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
            os.path.join(save_path, "model_last.pt"),
        )

        if (epoch + 1) % 5 == 0 or epoch == 0:
            torch.save(
                {
                    "image_encoder": image_encoder.state_dict(),
                    "mask_decoder": mask_decoder.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_dice": best_val_dice,
                    "epochs_no_improve": epochs_no_improve,
                },
                os.path.join(save_path, f"model_epoch{epoch + 1}.pt"),
            )
            with torch.no_grad():
                pred_vis = torch.sigmoid(pred_masks.detach().cpu()[:1])
                gt_vis = masks.detach().cpu()[:1]
                save_image(pred_vis, os.path.join(save_path, f"train_pred_epoch{epoch + 1}.png"))
                save_image(gt_vis, os.path.join(save_path, f"train_gt_epoch{epoch + 1}.png"))

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}. Best Val Dice = {best_val_dice:.4f}")
            break


if __name__ == "__main__":
    train()
