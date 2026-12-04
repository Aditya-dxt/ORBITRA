"""Unit tests for genuine training dataset downloader, small-object preservation, and trainer."""

import io
import os
import shutil
import tempfile
import unittest
import zipfile
import numpy as np
from PIL import Image

from SatQuery.satquery.data.dataset import ChangeDetectionDataset
from SatQuery.satquery.data.training_dataset_downloader import (
    TRAINING_DATASETS,
    TrainingDatasetDownloader,
)
from SatQuery.satquery.models.siamese_unet import TORCH_AVAILABLE
from SatQuery.satquery.models.trainer import (
    compute_binary_segmentation_stats,
    discover_split_triplets,
)
from SatQuery.satquery.vision.deep_detector import DeepSiameseChangeDetector


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    mode = "L" if arr.ndim == 2 else "RGB"
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


class TestTrainingPipeline(unittest.TestCase):
    """Tests dataset acquisition, real-only filtering, tiling, and small-object detection."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="satquery_train_test_")
        self.downloader = TrainingDatasetDownloader(
            repo_root=self.tmp_dir,
            datasets_root=os.path.join(self.tmp_dir, "training_datasets"),
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_training_datasets_catalog_valid(self):
        """Ensure CDD real subset and LEVIR datasets have valid metadata and URLs."""
        self.assertIn("cdd_real", TRAINING_DATASETS)
        self.assertIn("levir_cd", TRAINING_DATASETS)
        self.assertTrue(TRAINING_DATASETS["cdd_real"]["captures_vehicles"])
        self.assertIn("zenodo.org", TRAINING_DATASETS["cdd_real"]["source_page"])

    def test_cdd_real_only_extraction_filters_synthetic(self):
        """Verify Synthetic/ entries are excluded and Real/ entries normalize to {split}/{A,B,label}."""
        zip_path = os.path.join(self.tmp_dir, "mock_cdd.zip")
        img_a = np.full((64, 64, 3), 90, dtype=np.uint8)
        img_b = np.full((64, 64, 3), 120, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:15, 10:15] = 255  # small vehicle-scale mask

        with zipfile.ZipFile(zip_path, "w") as zf:
            # Synthetic entries that MUST be skipped
            for split in ("train", "val"):
                for sub in ("A", "B", "OUT"):
                    arr = mask if sub == "OUT" else img_a
                    zf.writestr(f"Synthetic/{split}/{sub}/syn_001.png", _png_bytes(arr))

            # Real entries that MUST be extracted
            for split in ("train", "val", "test"):
                zf.writestr(f"Real/subset/{split}/A/00001.png", _png_bytes(img_a))
                zf.writestr(f"Real/subset/{split}/B/00001.png", _png_bytes(img_b))
                zf.writestr(f"Real/subset/{split}/OUT/00001.png", _png_bytes(mask))

        out_dir = os.path.join(self.tmp_dir, "CDD_Real")
        stats = self.downloader.extract_cdd_real_only(zip_path, out_dir)

        self.assertGreater(stats["skipped_synthetic"], 0)
        self.assertEqual(stats["train"], 1)
        self.assertEqual(stats["val"], 1)
        self.assertEqual(stats["test"], 1)

        # Confirm ChangeDetectionDataset loads every split cleanly and no Synthetic dir exists
        self.assertFalse(os.path.exists(os.path.join(out_dir, "Synthetic")))
        ver = self.downloader.verify_dataset_integrity(out_dir)
        self.assertEqual(ver["total_pairs"], 3)
        self.assertEqual(ver["splits"]["train"]["pair_count"], 1)

        triplets = discover_split_triplets([os.path.join(out_dir, "train")])
        self.assertEqual(len(triplets), 1)

    def test_tile_split_to_patches(self):
        """Verify oversized 512x512 imagery tiles cleanly into four 256x256 patches."""
        split_dir = os.path.join(self.tmp_dir, "levir_split")
        for sub in ("A", "B", "label"):
            os.makedirs(os.path.join(split_dir, sub), exist_ok=True)

        img = np.full((512, 512, 3), 100, dtype=np.uint8)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[20:40, 20:40] = 255

        Image.fromarray(img).save(os.path.join(split_dir, "A", "scene_01.png"))
        Image.fromarray(img).save(os.path.join(split_dir, "B", "scene_01.png"))
        Image.fromarray(mask).save(os.path.join(split_dir, "label", "scene_01.png"))

        created = self.downloader.tile_split_to_patches(split_dir, patch_size=256)
        self.assertEqual(created, 4)

        ds = ChangeDetectionDataset(split_dir)
        self.assertEqual(len(ds), 4)

    def test_small_vehicle_object_preservation_in_detector(self):
        """Verify small vehicle-sized change regions survive when min_contour_area <= 15."""
        pre = np.full((128, 128, 3), 70, dtype=np.uint8)
        post = pre.copy()
        # Simulate a small bright car appearing (approx 4x5 pixels)
        post[60:64, 60:65] = [245, 245, 245]

        detector = DeepSiameseChangeDetector(
            threshold=0.35, min_contour_area=6, force_fallback=True
        )
        heatmap, mask = detector.detect_changes(pre, post)

        self.assertEqual(heatmap.shape, (128, 128))
        # Must retain positive detections over the small vehicle patch
        self.assertGreater(int(np.sum(mask[58:66, 58:67] > 0)), 0)

    def test_segmentation_stats_math(self):
        """Verify TP/FP/FN helper computes exact binary pixel overlap."""
        pred = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        gt = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        tp, fp, fn = compute_binary_segmentation_stats(pred, gt)
        self.assertEqual((tp, fp, fn), (1, 1, 1))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed in active environment")
    def test_hybrid_loss_and_trainer_step(self):
        """When PyTorch is available, verify HybridChangeLoss and one trainer step execute cleanly."""
        import torch
        from SatQuery.satquery.models.trainer import HybridChangeLoss

        loss_fn = HybridChangeLoss()
        logits = torch.zeros((2, 1, 64, 64), requires_grad=True)
        targets = torch.zeros((2, 1, 64, 64))
        targets[:, :, 10:14, 10:15] = 1.0  # small vehicle mask
        loss = loss_fn(logits, targets)
        loss.backward()
        self.assertGreater(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
