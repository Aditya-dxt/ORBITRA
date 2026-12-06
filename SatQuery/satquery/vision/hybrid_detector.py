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
    """Calibrated multi-scale neural + illumination-normalized structural/vehicle detector."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        threshold: float = 0.45,
        min_contour_area: int = 12,
        device: str = "cpu",
        deep_detector: Optional[DeepSiameseChangeDetector] = None,
        base_checkpoint_path: Optional[str] = None,
        base_detector: Optional[DeepSiameseChangeDetector] = None,
        calibrate_weights: bool = True,
        align_subpixel: bool = True,
    ):
        self.checkpoint_path = checkpoint_path
        self.base_checkpoint_path = base_checkpoint_path
        self.threshold = float(threshold)
        self.min_contour_area = int(min_contour_area)
        self.device = device
        self.calibrate_weights = bool(calibrate_weights)
        self.align_subpixel = bool(align_subpixel)

        if deep_detector is not None:
            self.deep_detector = deep_detector
            self.deep_detector.threshold = self.threshold
            self.deep_detector.min_contour_area = self.min_contour_area
            if self.calibrate_weights and self.deep_detector.use_pytorch:
                self.deep_detector.apply_weight_calibration()
        elif checkpoint_path:
            self.deep_detector = DeepSiameseChangeDetector(
                checkpoint_path=checkpoint_path,
                threshold=self.threshold,
                min_contour_area=self.min_contour_area,
                device=device,
                calibrate_weights=self.calibrate_weights,
            )
        else:
            self.deep_detector = None

        if base_detector is not None:
            self.base_detector = base_detector
        elif (
            base_checkpoint_path
            and self.deep_detector is not None
            and self.deep_detector.use_pytorch
            and base_checkpoint_path != checkpoint_path
        ):
            self.base_detector = DeepSiameseChangeDetector(
                checkpoint_path=base_checkpoint_path,
                threshold=self.threshold,
                min_contour_area=self.min_contour_area,
                device=device,
                calibrate_weights=False,
            )
        else:
            self.base_detector = None

        self.baseline_detector = BaselineChangeDetector(
            threshold=self.threshold,
            min_contour_area=self.min_contour_area,
        )
        self.mode = "hybrid_enhanced"

    def describe_execution_mode(self) -> str:
        if self.deep_detector is not None and self.deep_detector.use_pytorch:
            extras = ["Calibrated Weights + 4-TTA"]
            if self.base_detector is not None and self.base_detector.use_pytorch:
                extras.append("Dual-Ckpt Gated Consensus")
            return (
                f"Hybrid Enhanced VHR ({self.deep_detector.describe_execution_mode()} "
                f"+ {' + '.join(extras)})"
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
        chroma_norm = np.clip(chroma_dist / 56.0, 0.0, 1.0)
        lum_norm = np.clip(np.abs(dl) / 96.0, 0.0, 1.0)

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
        grad_denom = max(float(np.percentile(grad_diff, 99)), 95.0)
        grad_norm = np.clip(grad_diff / grad_denom, 0.0, 1.0)

        # Suppression for diffuse seasonal grass/soil variation (high greenness, weak sharp edges)
        pre_f = pre_eq.astype(np.float32) / 255.0
        post_f = post_eq.astype(np.float32) / 255.0
        exg_pre = 2.0 * pre_f[:, :, 1] - pre_f[:, :, 0] - pre_f[:, :, 2]
        exg_post = 2.0 * post_f[:, :, 1] - post_f[:, :, 0] - post_f[:, :, 2]

        hsv_post = cv2.cvtColor(post_eq, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
        # High-saturation bright non-green objects appearing in T2 (note: yellow buses have R ~= G, unlike foliage where G > R)
        not_foliage_post = (post_f[:, :, 1] - post_f[:, :, 0]) < 0.04
        post_vehicle_sat = np.where(
            not_foliage_post & (hsv_post[:, :, 1] > 0.38) & (hsv_post[:, :, 2] > 0.45),
            hsv_post[:, :, 1],
            0.0,
        )

        diffuse_veg = (
            ((exg_post > 0.04) | (exg_pre > 0.04))
            & (grad_norm < 0.34)
            & (post_vehicle_sat < 0.38)
        )
        damper = np.where(diffuse_veg, 0.15, 1.0).astype(np.float32)
        vehicle_boost = np.where(
            (post_vehicle_sat > 0.38) & (chroma_norm > 0.22), 1.30, 1.0
        ).astype(np.float32)

        color_change = np.maximum(chroma_norm, lum_norm)
        manmade_signal = np.maximum(grad_norm, 0.85 * chroma_norm)
        raw_sal = (0.44 * grad_norm + 0.30 * color_change + 0.26 * manmade_signal) * damper * vehicle_boost
        smoothed = cv2.bilateralFilter(raw_sal.astype(np.float32), d=5, sigmaColor=0.12, sigmaSpace=2.5)
        return np.clip(smoothed, 0.0, 1.0)

    @staticmethod
    def _align_spatial_subpixel(
        img_pre: np.ndarray, img_post: np.ndarray
    ) -> np.ndarray:
        """Corrects slight 0.15-4.5 px co-registration jitter via phase correlation."""
        h, w = img_pre.shape[:2]
        if h < 64 or w < 64:
            return img_post
        g1 = cv2.cvtColor(img_pre, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(img_post, cv2.COLOR_RGB2GRAY).astype(np.float32)
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(g2 * win, g1 * win)
        mag = float(np.hypot(dx, dy))
        if resp >= 0.14 and 0.15 <= mag <= 4.5:
            warp_mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            return cv2.warpAffine(
                img_post,
                warp_mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        return img_post

    @staticmethod
    def _compute_valid_tile_mask(
        img_pre: np.ndarray, img_post: np.ndarray
    ) -> np.ndarray:
        """Suppresses large uniform missing-tile grey/black/white blocks (>=250 px) plus border halo."""
        nodata_mask = np.zeros(img_pre.shape[:2], dtype=np.uint8)
        for img in (img_pre, img_post):
            arr = img.astype(np.float32)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            mean_g = cv2.blur(gray, (5, 5))
            sq_g = cv2.blur(gray ** 2, (5, 5))
            local_std = np.sqrt(np.clip(sq_g - mean_g ** 2, 0.0, None))
            chroma_span = np.max(arr, axis=2) - np.min(arr, axis=2)
            flat_neutral = ((local_std < 0.8) & (chroma_span <= 4.0)).astype(np.uint8)
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(flat_neutral, connectivity=8)
            for idx in range(1, n_lbl):
                if stats[idx, cv2.CC_STAT_AREA] >= 250:
                    nodata_mask[lbls == idx] = 1
        if np.any(nodata_mask):
            # Expand slightly so the Sobel gradient halo at the missing-tile border is also masked
            nodata_mask = cv2.dilate(nodata_mask, np.ones((7, 7), dtype=np.uint8))
        return (1 - nodata_mask).astype(np.float32)

    @staticmethod
    def _compute_vehicle_rescue_map(
        img_pre: np.ndarray, img_post: np.ndarray
    ) -> np.ndarray:
        """Targets compact vibrant bright vehicles (e.g. yellow buses) appearing in T2."""
        post_i = img_post.astype(np.int16)
        hsv_pre = cv2.cvtColor(img_pre, cv2.COLOR_RGB2HSV)
        hsv_post = cv2.cvtColor(img_post, cv2.COLOR_RGB2HSV)

        # True yellow/amber vehicles have R >= G - 18 (unlike green foliage where G >> R)
        not_green = (post_i[:, :, 0] + 18) >= post_i[:, :, 1]
        y_post = (
            (hsv_post[:, :, 0] >= 14)
            & (hsv_post[:, :, 0] <= 33)
            & (hsv_post[:, :, 1] >= 120)
            & (hsv_post[:, :, 2] >= 135)
            & not_green
        )
        y_pre = (
            (hsv_pre[:, :, 0] >= 14)
            & (hsv_pre[:, :, 0] <= 33)
            & (hsv_pre[:, :, 1] >= 115)
            & (hsv_pre[:, :, 2] >= 130)
        )
        y_new = (y_post & ~y_pre).astype(np.float32)
        return cv2.GaussianBlur(y_new, (3, 3), 0.6)

    def detect_changes(
        self, img_pre: np.ndarray, img_post: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute calibrated multi-scale neural + gated structural heatmap and cleaned binary mask."""
        if img_pre.shape[:2] != img_post.shape[:2]:
            h, w = img_pre.shape[:2]
            img_post = cv2.resize(img_post, (w, h), interpolation=cv2.INTER_LINEAR)

        if np.array_equal(img_pre, img_post):
            h, w = img_pre.shape[:2]
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.uint8)

        h, w = img_pre.shape[:2]
        img_post_proc = (
            self._align_spatial_subpixel(img_pre, img_post) if self.align_subpixel else img_post
        )
        valid_mask = self._compute_valid_tile_mask(img_pre, img_post_proc)
        struct_map = self._compute_structural_vehicle_salience(img_pre, img_post_proc)

        if self.deep_detector is not None:
            if self.deep_detector.use_pytorch:
                is_cuda = str(self.device).lower().startswith("cuda")
                tta_1x = 4 if (is_cuda or max(h, w) <= 512) else 2
                h_1x, _ = self.deep_detector.detect_changes(img_pre, img_post_proc, tta=tta_1x)

                # Multi-scale zoomed consensus (1.5x) tightens small vehicles and roof boundaries
                if max(h, w) <= 850:
                    scale = 1.5
                    up_w = int(round(w * scale))
                    up_h = int(round(h * scale))
                    pre_up = cv2.resize(img_pre, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                    post_up = cv2.resize(img_post_proc, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                    h_zoom_up, _ = self.deep_detector.detect_changes(
                        pre_up, post_up, tta=2 if is_cuda else 1
                    )
                    h_zoom = cv2.resize(h_zoom_up, (w, h), interpolation=cv2.INTER_LINEAR)
                    neural_map = 0.85 * h_1x + 0.15 * h_zoom
                else:
                    neural_map = h_1x

                if neural_map.shape[:2] != (h, w):
                    neural_map = cv2.resize(neural_map, (w, h), interpolation=cv2.INTER_LINEAR)

                # Optional LEVIR building checkpoint gated consensus
                if self.base_detector is not None and self.base_detector.use_pytorch:
                    h_base, _ = self.base_detector.detect_changes(
                        img_pre, img_post_proc, tta=2 if is_cuda else 1
                    )
                    if h_base.shape[:2] != (h, w):
                        h_base = cv2.resize(h_base, (w, h), interpolation=cv2.INTER_LINEAR)
                    neural_map = neural_map + 0.10 * h_base * (h_1x > 0.20)

                veh_rescue = self._compute_vehicle_rescue_map(img_pre, img_post_proc)
                # Gated structural fusion + dedicated new-vehicle appearance boost
                fused = (
                    neural_map
                    + 0.12 * struct_map * (h_1x > 0.22)
                    + np.where(veh_rescue >= 0.28, 0.58 * veh_rescue, 0.0)
                )
                heatmap = np.clip(fused * valid_mask, 0.0, 1.0).astype(np.float32)
            else:
                h_1x, _ = self.deep_detector.detect_changes(img_pre, img_post_proc)
                if h_1x.shape[:2] != (h, w):
                    h_1x = cv2.resize(h_1x, (w, h), interpolation=cv2.INTER_LINEAR)
                fused = 0.55 * h_1x + 0.45 * struct_map + 0.12 * np.minimum(h_1x, struct_map)
                heatmap = np.clip(fused * valid_mask, 0.0, 1.0).astype(np.float32)
        else:
            heatmap = np.clip(struct_map * valid_mask, 0.0, 1.0).astype(np.float32)

        binary_raw = (heatmap >= self.threshold).astype(np.uint8) * 255

        # Morphological filtering: preserve thin vehicles when min_contour_area <= 15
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
