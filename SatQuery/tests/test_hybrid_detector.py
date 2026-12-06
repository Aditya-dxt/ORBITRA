"""Unit tests for HybridEnhancedChangeDetector and vehicle/building/grass classification."""

from pathlib import Path
import sys
import unittest

import numpy as np

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))

from satquery.models.classifier import SemanticChangeClassifier
from satquery.vision.hybrid_detector import HybridEnhancedChangeDetector


class TestHybridDetectorAndClassifier(unittest.TestCase):
    """Validates illumination-robust hybrid detection and Yellow/Red/Blue class separation."""

    def test_hybrid_suppresses_identical_and_global_brightness_shift(self):
        rng = np.random.default_rng(123)
        pre = rng.integers(55, 95, size=(256, 256, 3), dtype=np.uint8)
        # Add realistic yellow vehicle and bright textured building in post
        post = pre.copy()
        post[40:54, 40:60, :] = [235, 200, 35]  # yellow bus/vehicle (~14x20 px)
        post[120:190, 120:190, :] = [215, 215, 220]  # concrete building roof
        post[130:180:6, 130:180, :] = [70, 90, 130]  # roof solar/rib edges

        det = HybridEnhancedChangeDetector(
            checkpoint_path=None,
            threshold=0.35,
            min_contour_area=12,
            device="cpu",
        )
        # Identical scene must produce zero changes
        hm0, m0 = det.detect_changes(pre, pre)
        self.assertEqual(float(hm0.max()), 0.0)
        self.assertEqual(int(np.count_nonzero(m0)), 0)

        # Global brightness shift + real objects must isolate objects without whole-frame flood
        pre_hazy = np.clip(pre.astype(np.int32) + 45, 0, 255).astype(np.uint8)
        hm, mask = det.detect_changes(pre_hazy, post)
        changed_pct = 100.0 * float(np.count_nonzero(mask > 0)) / float(256 * 256)
        self.assertGreater(changed_pct, 3.0)
        self.assertLess(changed_pct, 25.0)
        self.assertGreater(float(hm[40:54, 40:60].max()), 0.45)
        self.assertGreater(int(np.count_nonzero(mask[40:54, 40:60])), 0)
        self.assertGreater(float(hm[120:190, 120:190].max()), 0.45)

    def test_classifier_distinguishes_vehicle_building_and_grass(self):
        cls = SemanticChangeClassifier()
        rng = np.random.default_rng(7)

        # 1. Yellow vehicle at 0.5m/px (~14x20 px -> ~70 m^2)
        bg = rng.integers(80, 100, size=(20, 14, 3), dtype=np.uint8)
        veh = bg.copy()
        veh[3:17, 3:11, :] = [240, 205, 30]
        cat_v, _ = cls.classify_patch(bg, veh, gsd_meters=0.5)
        self.assertEqual(cat_v, "vehicle_change")

        # 2. Concrete/solar building structure (~80x80 px at 0.5m/px -> 1600 m^2)
        soil = rng.integers(110, 130, size=(80, 80, 3), dtype=np.uint8)
        bld = soil.copy()
        bld[10:70, 10:70, :] = [210, 210, 215]
        bld[15:65:5, 15:65, :] = [60, 80, 120]
        cat_b, _ = cls.classify_patch(soil, bld, gsd_meters=0.5)
        self.assertEqual(cat_b, "urban_building_construction")

        # 3. Seasonal grass / foliage variation
        dry = np.full((60, 60, 3), [135, 125, 100], dtype=np.uint8)
        grass = np.full((60, 60, 3), [55, 145, 45], dtype=np.uint8)
        cat_g, _ = cls.classify_patch(dry, grass, gsd_meters=0.5)
        self.assertIn(cat_g, ("natural_variation", "vegetation_clearing"))

        # 4. Bright building constructed on top of green grass must still classify as building
        roof = grass.copy()
        roof[8:52, 8:52, :] = [230, 232, 236]
        roof[12:48:6, 12:48, :] = [70, 90, 125]
        cat_r, _ = cls.classify_patch(grass, roof, gsd_meters=0.5)
        self.assertEqual(cat_r, "urban_building_construction")

        # 5. Large yellow school-bus fleet (> 2800 m^2) appearing over grass/dirt must classify as vehicle_change
        fleet_pre = np.full((120, 120, 3), [95, 130, 75], dtype=np.uint8)
        fleet_post = fleet_pre.copy()
        for r_off in range(18, 98, 12):
            fleet_post[r_off : r_off + 7, 25:95, :] = [235, 200, 40]
        cat_fleet, _ = cls.classify_patch(fleet_pre, fleet_post, gsd_meters=0.55)
        self.assertEqual(cat_fleet, "vehicle_change")

    def test_hybrid_suppresses_subpixel_jitter_and_nodata_strips(self):
        rng = np.random.default_rng(42)
        base = rng.integers(50, 140, size=(128, 128, 3), dtype=np.uint8)
        # Apply 1.2 px translation to simulate Esri/satellite co-registration jitter
        import cv2

        m = np.float32([[1.0, 0.0, 1.2], [0.0, 1.0, -0.8]])
        shifted = cv2.warpAffine(base, m, (128, 128), borderMode=cv2.BORDER_REFLECT_101)

        det = HybridEnhancedChangeDetector(checkpoint_path=None, threshold=0.45, min_contour_area=12, device="cpu")
        _, mask = det.detect_changes(base, shifted)
        # Almost nothing should fire after phase-correlation alignment
        self.assertLess(float(np.mean(mask > 0)), 0.02)

        # Flat grey missing-tile block should be suppressed by valid tile mask
        post_nodata = base.copy()
        post_nodata[:, 100:128, :] = 128
        _, mask_nd = det.detect_changes(base, post_nodata)
        self.assertEqual(int(np.count_nonzero(mask_nd[:, 100:128])), 0)

    def test_weight_calibration_updates_attention_and_head_tensors(self):
        from satquery.vision.deep_detector import DeepSiameseChangeDetector
        from satquery.models.siamese_unet import TORCH_AVAILABLE, SiameseUNetAttention

        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch not available")

        det = DeepSiameseChangeDetector(force_fallback=True, device="cpu")
        det.model = SiameseUNetAttention(pretrained=False)
        det.use_pytorch = True
        bias_before = float(det.model.final_conv[3].bias.detach().item())
        applied = det.apply_weight_calibration(attn_gain=1.05, head_scale=1.10, head_bias_shift=-0.08)
        self.assertTrue(applied)
        self.assertTrue(det.weight_calibrated)
        bias_after = float(det.model.final_conv[3].bias.detach().item())
        self.assertAlmostEqual(bias_after, bias_before * 1.10 - 0.08, places=5)
        # Re-calling is idempotent
        self.assertFalse(det.apply_weight_calibration())


if __name__ == "__main__":
    unittest.main()
