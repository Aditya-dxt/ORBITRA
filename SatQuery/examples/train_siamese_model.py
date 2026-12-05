#!/usr/bin/env python3
"""Train / Fine-Tune SatQuery's Siamese ResNet-34 CBAM Change Detection Model.

Designed for training on genuine high-resolution datasets (such as CDD_Real at
3-100 cm/pixel for small vehicles, roads, and buildings, optionally combined
with LEVIR-CD). Uses Hybrid Focal-BCE + Soft Dice loss to ensure even tiny
vehicle changes are preserved and accurately segmented.

Usage:
    # Fine-tune existing SatQuery checkpoint on downloaded CDD_Real dataset:
    python SatQuery/examples/train_siamese_model.py --dataset-dir SatQuery/data/training_datasets/CDD_Real --resume SatQuery/models/checkpoints/best_siamese_model.pth

    # Train for 25 epochs on GPU with custom batch size:
    python SatQuery/examples/train_siamese_model.py --dataset-dir SatQuery/data/training_datasets/CDD_Real --epochs 25 --batch-size 16
"""

import argparse
import json
import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from SatQuery.satquery.models.siamese_unet import TORCH_AVAILABLE


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune SatQuery SiameseUNetAttention on real VHR change-detection datasets."
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        nargs="+",
        default=[os.path.join("SatQuery", "data", "training_datasets", "CDD_Real")],
        help="One or more dataset root directories containing train/ and val/ splits.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=os.path.join("SatQuery", "models", "checkpoints", "best_siamese_model.pth"),
        help="Optional checkpoint to fine-tune from (pass '' to train from ImageNet backbone).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("SatQuery", "models", "checkpoints", "best_siamese_finetuned_vhr.pth"),
        help="Output path to save best fine-tuned weights.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs (default: 20).")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size (default: 8 for 6GB GPU).")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="AdamW learning rate (default: 1.5e-4).")
    parser.add_argument(
        "--workers",
        type=int,
        default=0 if os.name == "nt" else 2,
        help="DataLoader worker processes (default: 0 on Windows, 2 on POSIX).",
    )
    parser.add_argument("--max-train", type=int, default=None, help="Optional cap on training pairs (quick test).")
    parser.add_argument("--max-val", type=int, default=None, help="Optional cap on validation pairs.")
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        print("=" * 80)
        print("PYTORCH IS NOT INSTALLED IN THIS ENVIRONMENT")
        print("=" * 80)
        print("To run GPU training on your NVIDIA RTX 3050, install PyTorch with CUDA first:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        print("\nOr for CPU-only:")
        print("  pip install torch torchvision")
        print("=" * 80)
        sys.exit(1)

    from SatQuery.satquery.models.trainer import SiameseTrainer
    import torch

    train_dirs = [os.path.join(d, "train") for d in args.dataset_dir if os.path.isdir(os.path.join(d, "train"))]
    val_dirs = [os.path.join(d, "val") for d in args.dataset_dir if os.path.isdir(os.path.join(d, "val"))]
    test_dirs = [os.path.join(d, "test") for d in args.dataset_dir if os.path.isdir(os.path.join(d, "test"))]

    if not train_dirs or not val_dirs:
        print(f"Could not find train/ and val/ subdirectories inside: {args.dataset_dir}")
        print("Run dataset download first:")
        print("  python SatQuery/examples/download_training_datasets.py --dataset cdd_real")
        sys.exit(1)

    resume_path = args.resume if args.resume and os.path.isfile(args.resume) else None
    trainer = SiameseTrainer(
        output_checkpoint_path=args.output,
        resume_checkpoint_path=resume_path,
        learning_rate=args.lr,
    )

    baseline_test_metrics = None
    if test_dirs:
        print("\nEvaluating pre-training baseline on held-out test split...")
        baseline_test_metrics = trainer.evaluate_split(
            test_dirs, batch_size=args.batch_size, num_workers=args.workers
        )
        print(
            f"Baseline Test (N={baseline_test_metrics['num_samples']}): "
            f"Acc={baseline_test_metrics['accuracy']:.4f} | P={baseline_test_metrics['precision']:.4f} | "
            f"R={baseline_test_metrics['recall']:.4f} | F1={baseline_test_metrics['val_f1']:.4f} | "
            f"IoU={baseline_test_metrics['val_iou']:.4f}"
        )

    summary = trainer.train(
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.workers,
        max_train_samples=args.max_train,
        max_val_samples=args.max_val,
    )

    finetuned_test_metrics = None
    if test_dirs and os.path.isfile(args.output):
        print("\nLoading best saved checkpoint for held-out test evaluation...")
        try:
            best_ckpt = torch.load(args.output, map_location=trainer.device, weights_only=False)
        except TypeError:
            best_ckpt = torch.load(args.output, map_location=trainer.device)
        trainer.model.load_state_dict(best_ckpt.get("model_state_dict", best_ckpt))
        finetuned_test_metrics = trainer.evaluate_split(
            test_dirs, batch_size=args.batch_size, num_workers=args.workers
        )
        print(
            f"Fine-Tuned Test (N={finetuned_test_metrics['num_samples']}): "
            f"Acc={finetuned_test_metrics['accuracy']:.4f} | P={finetuned_test_metrics['precision']:.4f} | "
            f"R={finetuned_test_metrics['recall']:.4f} | F1={finetuned_test_metrics['val_f1']:.4f} | "
            f"IoU={finetuned_test_metrics['val_iou']:.4f} | Spec={finetuned_test_metrics['specificity']:.4f}"
        )

    summary["baseline_test_metrics"] = baseline_test_metrics
    summary["finetuned_test_metrics"] = finetuned_test_metrics

    history_out = os.path.splitext(args.output)[0] + "_history.json"
    with open(history_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining finished!")
    print(f"Best Validation F1: {summary['best_f1']:.4f}")
    print(f"Saved checkpoint:   {summary['output_checkpoint']}")
    print(f"Training history:   {history_out}")


if __name__ == "__main__":
    main()
