"""PyTorch Training & Fine-Tuning Pipeline for SatQuery SiameseUNetAttention.

Trains or fine-tunes ORBITRA's ResNet-34 CBAM Siamese change detection model
on real high-resolution datasets (e.g., CDD Real Subset, LEVIR-CD, SYSU-CD)
with small-object preservation (Hybrid Focal-BCE + Soft Dice loss) so even
small vehicle changes and fine structural updates are accurately captured.

Checkpoint format matches `SatQuery/satquery/models/checkpoint_loader.py`:
    - 'epoch': int
    - 'model_state_dict': OrderedDict
    - 'best_f1': float
    - 'history': {'train_loss', 'val_loss', 'val_iou', 'val_f1'}
"""

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
from PIL import Image

from .checkpoint_loader import find_checkpoint
from .siamese_unet import TORCH_AVAILABLE, SiameseUNetAttention

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def compute_binary_segmentation_stats(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> Tuple[int, int, int]:
    """Compute true positives, false positives, false negatives for binary segmentation."""
    pred_bin = pred_mask > 0
    gt_bin = gt_mask > 0
    tp = int(np.logical_and(pred_bin, gt_bin).sum())
    fp = int(np.logical_and(pred_bin, ~gt_bin).sum())
    fn = int(np.logical_and(~pred_bin, gt_bin).sum())
    return tp, fp, fn


def discover_split_triplets(split_dirs: Sequence[str]) -> List[Tuple[str, str, str]]:
    """Collect verified (path_A, path_B, path_label) triplets from one or more split directories."""
    valid_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    triplets: List[Tuple[str, str, str]] = []

    for split_dir in split_dirs:
        dir_a = os.path.join(split_dir, "A")
        dir_b = os.path.join(split_dir, "B")
        dir_l = os.path.join(split_dir, "label")
        if not (os.path.isdir(dir_a) and os.path.isdir(dir_b) and os.path.isdir(dir_l)):
            continue

        files_a = set(os.listdir(dir_a))
        files_b = set(os.listdir(dir_b))
        files_l = set(os.listdir(dir_l))
        common = sorted(files_a.intersection(files_b).intersection(files_l))

        for fname in common:
            if fname.lower().endswith(valid_exts):
                triplets.append((
                    os.path.join(dir_a, fname),
                    os.path.join(dir_b, fname),
                    os.path.join(dir_l, fname),
                ))

    return triplets


if TORCH_AVAILABLE:
    class HybridChangeLoss(nn.Module):
        """Combines Focal BCEWithLogits + Soft Dice Loss to handle extreme class imbalance.

        Essential for capturing small objects (like vehicles/cars) that occupy < 1% of pixels
        where standard unweighted BCE tends to collapse toward background-only predictions.
        """

        def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, gamma: float = 2.0):
            super().__init__()
            self.bce_weight = bce_weight
            self.dice_weight = dice_weight
            self.gamma = gamma

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            # Focal binary cross entropy on logits
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probs = torch.sigmoid(logits)
            pt = probs * targets + (1.0 - probs) * (1.0 - targets)
            focal_factor = (1.0 - pt).pow(self.gamma)
            focal_loss = (focal_factor * bce).mean()

            # Soft Dice loss across batch
            smooth = 1e-5
            probs_flat = probs.view(probs.size(0), -1)
            targets_flat = targets.view(targets.size(0), -1)
            intersection = (probs_flat * targets_flat).sum(dim=1)
            union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
            dice_score = (2.0 * intersection + smooth) / (union + smooth)
            dice_loss = 1.0 - dice_score.mean()

            return self.bce_weight * focal_loss + self.dice_weight * dice_loss


    class SiamesePairTorchDataset(Dataset):
        """PyTorch Dataset reading normalized (A, B, label) change detection triplets."""

        def __init__(
            self,
            split_dirs: Sequence[str],
            target_size: Tuple[int, int] = (256, 256),
            augment: bool = False,
            max_samples: Optional[int] = None,
        ):
            self.triplets = discover_split_triplets(split_dirs)
            if max_samples is not None and max_samples < len(self.triplets):
                self.triplets = self.triplets[:max_samples]
            self.target_size = target_size
            self.augment = augment

        def __len__(self) -> int:
            return len(self.triplets)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pa, pb, pl = self.triplets[idx]
            img_a = np.array(Image.open(pa).convert("RGB"))
            img_b = np.array(Image.open(pb).convert("RGB"))
            mask = np.array(Image.open(pl).convert("L"))

            tw, th = self.target_size
            if (img_a.shape[1], img_a.shape[0]) != (tw, th):
                img_a = cv2.resize(img_a, (tw, th), interpolation=cv2.INTER_LINEAR)
            if (img_b.shape[1], img_b.shape[0]) != (tw, th):
                img_b = cv2.resize(img_b, (tw, th), interpolation=cv2.INTER_LINEAR)
            if (mask.shape[1], mask.shape[0]) != (tw, th):
                mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)

            if self.augment:
                # Geometric flips / 90-degree rotations synchronized across A, B, mask
                if random.random() < 0.5:
                    img_a = np.ascontiguousarray(img_a[:, ::-1])
                    img_b = np.ascontiguousarray(img_b[:, ::-1])
                    mask = np.ascontiguousarray(mask[:, ::-1])
                if random.random() < 0.5:
                    img_a = np.ascontiguousarray(img_a[::-1, :])
                    img_b = np.ascontiguousarray(img_b[::-1, :])
                    mask = np.ascontiguousarray(mask[::-1, :])
                k = random.randint(0, 3)
                if k > 0:
                    img_a = np.ascontiguousarray(np.rot90(img_a, k))
                    img_b = np.ascontiguousarray(np.rot90(img_b, k))
                    mask = np.ascontiguousarray(np.rot90(mask, k))

                # Subtle illumination jitter to build invariance to sun-angle shifts
                if random.random() < 0.5:
                    alpha = random.uniform(0.90, 1.10)
                    beta = random.uniform(-10.0, 10.0)
                    img_b = np.clip(img_b.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            # Match DeepSiameseChangeDetector._infer_pytorch normalization exactly
            a_f = (img_a.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            b_f = (img_b.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            m_f = (mask > 128).astype(np.float32)[None, :, :]

            t_a = torch.from_numpy(a_f.transpose(2, 0, 1)).float()
            t_b = torch.from_numpy(b_f.transpose(2, 0, 1)).float()
            t_m = torch.from_numpy(m_f).float()
            return t_a, t_b, t_m


    class SiameseTrainer:
        """Trains / fine-tunes SiameseUNetAttention with AMP support and schema-compatible checkpoints."""

        def __init__(
            self,
            output_checkpoint_path: str,
            resume_checkpoint_path: Optional[str] = None,
            learning_rate: float = 2e-4,
            device: Optional[str] = None,
            pretrained_backbone: bool = True,
        ):
            self.output_checkpoint_path = output_checkpoint_path
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.learning_rate = learning_rate

            # Initialize network (use ImageNet weights if no checkpoint is resumed)
            resume_path = find_checkpoint(resume_checkpoint_path) if resume_checkpoint_path else None
            use_imagenet = pretrained_backbone and (resume_path is None)
            self.model = SiameseUNetAttention(pretrained=use_imagenet)

            self.start_epoch = 0
            self.best_f1 = 0.0
            self.history: Dict[str, List[float]] = {
                "train_loss": [],
                "val_loss": [],
                "val_iou": [],
                "val_f1": [],
            }

            if resume_path and os.path.isfile(resume_path):
                ckpt = torch.load(resume_path, map_location=self.device)
                state_dict = ckpt.get("model_state_dict", ckpt)
                self.model.load_state_dict(state_dict)
                print(f"Resumed weights from checkpoint: {resume_path}")
            else:
                print(f"Initialized SiameseUNetAttention (pretrained_backbone={use_imagenet})")

            self.model.to(self.device)
            self.criterion = HybridChangeLoss(bce_weight=0.5, dice_weight=0.5)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

        def train(
            self,
            train_dirs: Sequence[str],
            val_dirs: Sequence[str],
            epochs: int = 20,
            batch_size: int = 8,
            num_workers: int = 2,
            patch_size: Tuple[int, int] = (256, 256),
            max_train_samples: Optional[int] = None,
            max_val_samples: Optional[int] = None,
            eval_threshold: float = 0.45,
        ) -> Dict[str, Any]:
            """Execute training and validation loops, saving the best F1 checkpoint."""
            train_ds = SiamesePairTorchDataset(
                train_dirs, target_size=patch_size, augment=True, max_samples=max_train_samples
            )
            val_ds = SiamesePairTorchDataset(
                val_dirs, target_size=patch_size, augment=False, max_samples=max_val_samples
            )
            if len(train_ds) == 0 or len(val_ds) == 0:
                raise ValueError(
                    f"Empty dataset splits: train={len(train_ds)}, val={len(val_ds)}. "
                    "Ensure A/, B/, and label/ directories contain matching images."
                )

            pin = self.device.startswith("cuda")
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
            )
            val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
            )

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, epochs))
            use_amp = self.device.startswith("cuda")
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

            os.makedirs(os.path.dirname(os.path.abspath(self.output_checkpoint_path)), exist_ok=True)
            print(f"Training on device={self.device} (AMP={use_amp}) | train={len(train_ds)}, val={len(val_ds)}")

            for epoch in range(1, epochs + 1):
                t0 = time.time()
                self.model.train()
                running_loss = 0.0

                for img_a, img_b, mask in train_loader:
                    img_a = img_a.to(self.device, non_blocking=pin)
                    img_b = img_b.to(self.device, non_blocking=pin)
                    mask = mask.to(self.device, non_blocking=pin)

                    self.optimizer.zero_grad(set_to_none=True)
                    if scaler is not None:
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            logits = self.model(img_a, img_b)
                            loss = self.criterion(logits, mask)
                        scaler.scale(loss).backward()
                        scaler.step(self.optimizer)
                        scaler.update()
                    else:
                        logits = self.model(img_a, img_b)
                        loss = self.criterion(logits, mask)
                        loss.backward()
                        self.optimizer.step()

                    running_loss += float(loss.item())

                scheduler.step()
                avg_train_loss = running_loss / max(1, len(train_loader))

                # Validation phase
                val_metrics = self.evaluate(val_loader, threshold=eval_threshold, use_amp=use_amp)
                self.history["train_loss"].append(round(avg_train_loss, 5))
                self.history["val_loss"].append(round(val_metrics["val_loss"], 5))
                self.history["val_iou"].append(round(val_metrics["val_iou"], 5))
                self.history["val_f1"].append(round(val_metrics["val_f1"], 5))

                elapsed = time.time() - t0
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:5.1f}s) | "
                    f"TrainLoss={avg_train_loss:.4f} | ValLoss={val_metrics['val_loss']:.4f} | "
                    f"ValF1={val_metrics['val_f1']:.4f} | ValIoU={val_metrics['val_iou']:.4f} | "
                    f"P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f}"
                )

                if val_metrics["val_f1"] >= self.best_f1:
                    self.best_f1 = val_metrics["val_f1"]
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "best_f1": float(self.best_f1),
                            "history": self.history,
                        },
                        self.output_checkpoint_path,
                    )
                    print(f"   -> Saved improved checkpoint (Best Val F1 = {self.best_f1:.4f})")

            return {
                "best_f1": self.best_f1,
                "output_checkpoint": self.output_checkpoint_path,
                "history": self.history,
            }

        @torch.no_grad()
        def evaluate(
            self, val_loader: DataLoader, threshold: float = 0.45, use_amp: bool = False
        ) -> Dict[str, float]:
            """Evaluate loss, pixel Precision, Recall, F1, and IoU across validation batches."""
            self.model.eval()
            total_loss = 0.0
            total_tp = total_fp = total_fn = 0
            pin = self.device.startswith("cuda")

            for img_a, img_b, mask in val_loader:
                img_a = img_a.to(self.device, non_blocking=pin)
                img_b = img_b.to(self.device, non_blocking=pin)
                mask = mask.to(self.device, non_blocking=pin)

                if use_amp and hasattr(torch, "amp"):
                    with torch.amp.autocast("cuda", enabled=True):
                        logits = self.model(img_a, img_b)
                        loss = self.criterion(logits, mask)
                else:
                    logits = self.model(img_a, img_b)
                    loss = self.criterion(logits, mask)

                total_loss += float(loss.item())
                probs = torch.sigmoid(logits).cpu().numpy()
                gt_np = mask.cpu().numpy()

                pred_bin = (probs >= threshold).astype(np.uint8)
                gt_bin = (gt_np > 0.5).astype(np.uint8)
                tp, fp, fn = compute_binary_segmentation_stats(pred_bin, gt_bin)
                total_tp += tp
                total_fp += fp
                total_fn += fn

            eps = 1e-7
            precision = total_tp / (total_tp + total_fp + eps)
            recall = total_tp / (total_tp + total_fn + eps)
            f1 = (2.0 * precision * recall) / (precision + recall + eps)
            iou = total_tp / (total_tp + total_fp + total_fn + eps)

            return {
                "val_loss": total_loss / max(1, len(val_loader)),
                "precision": float(precision),
                "recall": float(recall),
                "val_f1": float(f1),
                "val_iou": float(iou),
            }
