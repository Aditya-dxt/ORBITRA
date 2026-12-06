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


if __name__ == "__main__":
    unittest.main()
