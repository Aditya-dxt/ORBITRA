"""Enhanced Hybrid Change Detector combining fine-tuned VHR neural semantics with
illumination-normalized structural and vehicle-chromatic salience.

Designed to solve the two common failure modes on real aerial/satellite imagery:
1. Seasonal lighting/foliage shifts flooding classical detectors with false positives
   across bare grass and soil.
2. Pure deep building/CDD models under-detecting small vehicles (e.g. buses/cars at
   0.5 m/px) or roof-overlay changes (e.g. solar arrays added onto existing buildings).
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from .deep_detector import DeepSiameseChangeDetector
from .detector import BaselineChangeDetector


class HybridEnhancedChangeDetector:
    """Multi-scale neural + illumination-normalized structural change detector."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        threshold: float = 0.36,
        min_contour_area: int = 12,
        device: str = "cpu",
        deep_detector: Optional[DeepSiameseChangeDetector] = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.threshold = float(threshold)
        self.min_contour_area = int(min_contour_area)
        self.device = device

        if deep_detector is not None:
            self.deep_detector = deep_detector
            self.deep_detector.threshold = self.threshold
            self.deep_detector.min_contour_area = self.min_contour_area
        elif checkpoint_path:
            self.deep_detector = DeepSiameseChangeDetector(
                checkpoint_path=checkpoint_path,
                threshold=self.threshold,
                min_contour_area=self.min_contour_area,
                device=device,
            )
        else:
            self.deep_detector = None

        self.baseline_detector = BaselineChangeDetector(
            threshold=self.threshold,
            min_contour_area=self.min_contour_area,
        )
        self.mode = "hybrid_enhanced"

    def describe_execution_mode(self) -> str:
        if self.deep_detector is not None and self.deep_detector.use_pytorch:
            return (
                f"Hybrid Enhanced VHR ({self.deep_detector.describe_execution_mode()} "
                "+ Illumination-Normalized Structural/Vehicle Fusion)"
            )
        return "Hybrid Enhanced Structural + Chromatic Detector"

    @staticmethod
    def _align_illumination_lab(
        img_pre: np.ndarray, img_post: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Partially aligns global brightness/contrast using robust quantile stats."""
        pre_lab = cv2.cvtColor(img_pre, cv2.COLOR_RGB2LAB).astype(np.float32)
        post_lab = cv2.cvtColor(img_post, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Transfer L-channel global mean/std partially (65%) using 10-90 percentile robustness
        l_pre = pre_lab[:, :, 0]
        l_post = post_lab[:, :, 0]
        q_pre_lo, q_pre_hi = np.percentile(l_pre, [10, 90])
        q_post_lo, q_post_hi = np.percentile(l_post, [10, 90])

        span_pre = max(12.0, float(q_pre_hi - q_pre_lo))
        span_post = max(12.0, float(q_post_hi - q_post_lo))
        med_pre = float(np.median(l_pre))
        med_post = float(np.median(l_post))

        l_matched = ((l_pre - med_pre) * (span_post / span_pre)) + med_post
        pre_lab[:, :, 0] = np.clip(0.35 * l_pre + 0.65 * l_matched, 0.0, 255.0)
        pre_aligned = cv2.cvtColor(pre_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        return pre_aligned, img_post

    @staticmethod
    def _compute_structural_vehicle_salience(
        img_pre: np.ndarray, img_post: np.ndarray
    ) -> np.ndarray:
        """Computes illumination-robust structural, chroma, and man-made salience in [0, 1]."""
        pre_eq, post_eq = HybridEnhancedChangeDetector._align_illumination_lab(
            img_pre, img_post
        )

        # Quick identical guard
        if np.array_equal(img_pre, img_post):
            return np.zeros(img_pre.shape[:2], dtype=np.float32)

        pre_lab = cv2.cvtColor(pre_eq, cv2.COLOR_RGB2LAB).astype(np.float32)
        post_lab = cv2.cvtColor(post_eq, cv2.COLOR_RGB2LAB).astype(np.float32)

        # LAB chroma distance (ignores mild global L-shadow shifts, catches yellow buses / colored roofs)
        da = post_lab[:, :, 1] - pre_lab[:, :, 1]
        db = post_lab[:, :, 2] - pre_lab[:, :, 2]
        dl = post_lab[:, :, 0] - pre_lab[:, :, 0]
        chroma_dist = np.sqrt(da ** 2 + db ** 2)
        chroma_norm = np.clip(chroma_dist / 42.0, 0.0, 1.0)
        lum_norm = np.clip(np.abs(dl) / 72.0, 0.0, 1.0)

        # High-frequency structural gradient dissimilarity (buildings, roofs, vehicles)
        gray_pre = cv2.cvtColor(pre_eq, cv2.COLOR_RGB2GRAY)
        gray_post = cv2.cvtColor(post_eq, cv2.COLOR_RGB2GRAY)
        gx_pre = cv2.Sobel(gray_pre, cv2.CV_32F, 1, 0, ksize=3)
        gy_pre = cv2.Sobel(gray_pre, cv2.CV_32F, 0, 1, ksize=3)
        mag_pre = cv2.magnitude(gx_pre, gy_pre)

        gx_post = cv2.Sobel(gray_post, cv2.CV_32F, 1, 0, ksize=3)
        gy_post = cv2.Sobel(gray_post, cv2.CV_32F, 0, 1, ksize=3)
        mag_post = cv2.magnitude(gx_post, gy_post)

        # Local smoothed gradient difference suppresses single-pixel jitter
        mag_pre_s = cv2.GaussianBlur(mag_pre, (3, 3), 0.7)
        mag_post_s = cv2.GaussianBlur(mag_post, (3, 3), 0.7)
        grad_diff = np.abs(mag_post_s - mag_pre_s)
        grad_denom = max(float(np.percentile(grad_diff, 99)), 80.0)
        grad_norm = np.clip(grad_diff / grad_denom, 0.0, 1.0)

        # Suppression for diffuse seasonal grass/soil variation (high greenness, weak sharp edges)
        pre_f = pre_eq.astype(np.float32) / 255.0
        post_f = post_eq.astype(np.float32) / 255.0
        exg_pre = 2.0 * pre_f[:, :, 1] - pre_f[:, :, 0] - pre_f[:, :, 2]
        exg_post = 2.0 * post_f[:, :, 1] - post_f[:, :, 0] - post_f[:, :, 2]

        hsv_pre = cv2.cvtColor(pre_eq, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        hsv_post = cv2.cvtColor(post_eq, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        # High-saturation non-green objects (yellow/red/blue vehicles, bright roofs)
        non_green_sat = np.maximum(
            np.where(exg_post < 0.08, hsv_post[:, :, 1], 0.0),
            np.where(exg_pre < 0.08, hsv_pre[:, :, 1], 0.0),
        )

        diffuse_veg = (
            ((exg_post > 0.06) | (exg_pre > 0.06))
            & (grad_norm < 0.28)
            & (non_green_sat < 0.35)
        )
        damper = np.where(diffuse_veg, 0.35, 1.0).astype(np.float32)
        vehicle_boost = np.where((non_green_sat > 0.30) & (chroma_norm > 0.25), 1.25, 1.0).astype(np.float32)

        color_change = np.maximum(chroma_norm, lum_norm)
        manmade_signal = np.maximum(grad_norm, 0.85 * chroma_norm)
        raw_sal = (0.42 * grad_norm + 0.33 * color_change + 0.25 * manmade_signal) * damper * vehicle_boost
        smoothed = cv2.bilateralFilter(raw_sal.astype(np.float32), d=5, sigmaColor=0.12, sigmaSpace=2.5)
        return np.clip(smoothed, 0.0, 1.0)

    def detect_changes(
        self, img_pre: np.ndarray, img_post: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute hybrid multi-scale change heatmap and cleaned binary mask."""
        if img_pre.shape[:2] != img_post.shape[:2]:
            h, w = img_pre.shape[:2]
            img_post = cv2.resize(img_post, (w, h), interpolation=cv2.INTER_LINEAR)

        if np.array_equal(img_pre, img_post):
            h, w = img_pre.shape[:2]
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)

        h, w = img_pre.shape[:2]
        struct_map = self._compute_structural_vehicle_salience(img_pre, img_post)

        if self.deep_detector is not None:
            h_1x, _ = self.deep_detector.detect_changes(img_pre, img_post)

            # Multi-scale zoomed pass helps VHR model spot smaller vehicles (0.4-0.8 m/px -> 0.2-0.4 m/px)
            if self.deep_detector.use_pytorch and max(h, w) <= 850:
                scale = 2.0 if max(h, w) <= 680 else 1.5
                up_w = int(round(w * scale))
                up_h = int(round(h * scale))
                pre_up = cv2.resize(img_pre, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                post_up = cv2.resize(img_post, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                h_2x_up, _ = self.deep_detector.detect_changes(pre_up, post_up)
                h_2x = cv2.resize(h_2x_up, (w, h), interpolation=cv2.INTER_LINEAR)
                neural_map = np.maximum(h_1x, 0.92 * h_2x)
            else:
                neural_map = h_1x

            if neural_map.shape[:2] != (h, w):
                neural_map = cv2.resize(neural_map, (w, h), interpolation=cv2.INTER_LINEAR)

            # Fusion: strong neural precision + structural/chroma recall for vehicles & solar roofs
            fused = np.maximum(neural_map, 0.85 * struct_map)
            fused += 0.12 * np.minimum(neural_map, struct_map)
            heatmap = np.clip(fused, 0.0, 1.0).astype(np.float32)
        else:
            heatmap = struct_map

        binary_raw = (heatmap >= self.threshold).astype(np.uint8) * 255

        # Gentle noise cleanup without merging adjacent vehicles/buildings excessively
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        if self.min_contour_area <= 15:
            cleaned = cv2.morphologyEx(binary_raw, cv2.MORPH_CLOSE, k_close)
        else:
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            opened = cv2.morphologyEx(binary_raw, cv2.MORPH_OPEN, k_open)
            cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)

        # Remove connected pixel specks smaller than min_contour_area
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        if num_labels > 1:
            keep_mask = np.zeros_like(cleaned)
            for lbl in range(1, num_labels):
                if stats[lbl, cv2.CC_STAT_AREA] >= self.min_contour_area:
                    keep_mask[labels == lbl] = 255
            cleaned = keep_mask

        return heatmap, cleaned
