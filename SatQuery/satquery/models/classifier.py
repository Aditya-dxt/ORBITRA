"""Semantic Change Classifier for SatQuery candidate regions.

Analyzes cropped change patches to classify detected changes into operational categories:
- urban_building_construction: New foundations, structures, roofing, or solar/built-up spread.
- vehicle_change: Parked or moved vehicles (cars, buses, trucks) and vehicle clusters.
- road_infrastructure: Linear grading, paving, asphalt, or transportation works.
- vegetation_clearing: Deforestation, crop clearing, tree felling, or ground/grass exposure.
- natural_variation: Seasonal grass growth, moisture variation, or subtle background shift.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class SemanticChangeClassifier:
    """Classifies candidate change patches using colorimetry, scale, and structural texture."""

    CLASSES = [
        "urban_building_construction",
        "vehicle_change",
        "road_infrastructure",
        "vegetation_clearing",
        "natural_variation",
    ]

    def __init__(self):
        pass

    def classify_patch(
        self,
        patch_pre: np.ndarray,
        patch_post: np.ndarray,
        gsd_meters: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Classify a bitemporal change patch and return (class_name, class_confidence)."""
        if patch_post.size == 0:
            return "natural_variation", 0.50

        orig_h, orig_w = patch_post.shape[:2]
        area_m2: Optional[float] = (
            float(orig_h * orig_w) * (float(gsd_meters) ** 2)
            if gsd_meters is not None and gsd_meters > 0
            else None
        )
        aspect_ratio = max(orig_w / max(orig_h, 1), orig_h / max(orig_w, 1))

        if orig_h < 16 or orig_w < 16:
            patch_post_proc = cv2.resize(patch_post, (32, 32), interpolation=cv2.INTER_LINEAR)
            patch_pre_proc = (
                cv2.resize(patch_pre, (32, 32), interpolation=cv2.INTER_LINEAR)
                if patch_pre.size > 0
                else patch_post_proc
            )
        else:
            patch_post_proc = patch_post
            patch_pre_proc = patch_pre if patch_pre.size > 0 else patch_post_proc

        if patch_pre_proc.shape[:2] != patch_post_proc.shape[:2]:
            patch_pre_proc = cv2.resize(
                patch_pre_proc,
                (patch_post_proc.shape[1], patch_post_proc.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        post_f = patch_post_proc.astype(np.float32) / 255.0
        pre_f = patch_pre_proc.astype(np.float32) / 255.0

        r_post, g_post, b_post = post_f[:, :, 0], post_f[:, :, 1], post_f[:, :, 2]
        r_pre, g_pre, b_pre = pre_f[:, :, 0], pre_f[:, :, 1], pre_f[:, :, 2]

        # 1. Excess Green vegetation index (2G - R - B)
        exg_pre = float(np.mean(2.0 * g_pre - r_pre - b_pre))
        exg_post = float(np.mean(2.0 * g_post - r_post - b_post))
        green_loss = exg_pre - exg_post
        green_gain = exg_post - exg_pre

        # 2. Structural edges and brightness shift
        gray_post = cv2.cvtColor(patch_post_proc, cv2.COLOR_RGB2GRAY)
        gray_pre = cv2.cvtColor(patch_pre_proc, cv2.COLOR_RGB2GRAY)
        edge_post = float(np.mean(cv2.Canny(gray_post, 50, 150) > 0))
        edge_pre = float(np.mean(cv2.Canny(gray_pre, 50, 150) > 0))
        edge_density = max(edge_post, abs(edge_post - edge_pre) * 1.3)

        brightness_delta = abs(float(np.mean(post_f)) - float(np.mean(pre_f)))

        # 3. Vehicle chromaticity cues (HSV yellow/orange buses, colorful/high-contrast cars)
        hsv_post = cv2.cvtColor(patch_post_proc, cv2.COLOR_RGB2HSV)
        hsv_pre = cv2.cvtColor(patch_pre_proc, cv2.COLOR_RGB2HSV)
        sat_post = hsv_post[:, :, 1].astype(np.float32) / 255.0
        sat_pre = hsv_pre[:, :, 1].astype(np.float32) / 255.0
        sat_delta = abs(float(np.mean(sat_post)) - float(np.mean(sat_pre)))

        # OpenCV Hue range is 0..179; yellow/amber buses sit roughly in 12..34
        hue_post = hsv_post[:, :, 0]
        val_post = hsv_post[:, :, 2]
        yellow_mask = (hue_post >= 10) & (hue_post <= 36) & (hsv_post[:, :, 1] >= 70) & (val_post >= 80)
        yellow_ratio = float(np.mean(yellow_mask))

        hue_pre = hsv_pre[:, :, 0]
        val_pre = hsv_pre[:, :, 2]
        yellow_pre_mask = (hue_pre >= 10) & (hue_pre <= 36) & (hsv_pre[:, :, 1] >= 70) & (val_pre >= 80)
        yellow_delta = abs(yellow_ratio - float(np.mean(yellow_pre_mask)))

        scores = {
            "urban_building_construction": 0.0,
            "vehicle_change": 0.0,
            "road_infrastructure": 0.0,
            "vegetation_clearing": 0.0,
            "natural_variation": 0.12,
        }

        # Vehicle evidence: small/compact object OR high-chroma bus/vehicle cluster
        is_vehicle_scale = (area_m2 is not None and 2.5 <= area_m2 <= 95.0) or (
            area_m2 is None and max(orig_h, orig_w) <= 28
        )
        if yellow_delta >= 0.10 or yellow_ratio >= 0.18:
            scores["vehicle_change"] += 0.85 + min(yellow_delta, 0.35)
        elif is_vehicle_scale and aspect_ratio < 3.2 and (edge_density >= 0.08 or sat_delta >= 0.08 or brightness_delta >= 0.12):
            if exg_post < 0.09 and exg_pre < 0.09:
                scores["vehicle_change"] += 0.72 + min(edge_density, 0.25)

        # Building / roof structure evidence: larger compact high-edge geometry or roof modification
        is_building_scale = (area_m2 is None) or (area_m2 >= 55.0)
        if is_building_scale and aspect_ratio < 3.0 and edge_density >= 0.11:
            if exg_post < 0.10:
                scores["urban_building_construction"] += 0.68 + min(edge_density, 0.35)
        elif is_building_scale and brightness_delta >= 0.15 and edge_density >= 0.07 and exg_post < 0.08:
            scores["urban_building_construction"] += 0.52

        # Road infrastructure evidence: elongated linear corridor
        if aspect_ratio >= 3.0 and edge_density >= 0.08 and yellow_delta < 0.10:
            scores["road_infrastructure"] += 0.62 + min(aspect_ratio * 0.06, 0.30)

        # Vegetation / grass / seasonal ground shifts
        if green_loss > 0.10:
            scores["vegetation_clearing"] += 0.68 + min(green_loss * 1.4, 0.30)
        elif green_gain > 0.09 and edge_density < 0.15:
            scores["natural_variation"] += 0.68 + min(green_gain * 1.2, 0.25)
        elif green_loss > 0.05 or green_gain > 0.05:
            scores["vegetation_clearing"] += 0.32

        best_class = max(scores, key=scores.get)
        max_score = scores[best_class]
        if max_score <= 0.15:
            return "natural_variation", 0.60

        total_score = sum(scores.values()) + 1e-6
        confidence = float(np.clip(max_score / total_score, 0.55, 0.95))
        return best_class, round(confidence, 3)
