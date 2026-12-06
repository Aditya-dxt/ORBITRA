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

        # OpenCV Hue range is 0..179; yellow/amber buses satisfy R + 18 >= G (unlike foliage)
        post_i = patch_post_proc.astype(np.int16)
        pre_i = patch_pre_proc.astype(np.int16)
        hue_post = hsv_post[:, :, 0]
        val_post = hsv_post[:, :, 2]
        yellow_mask = (
            (hue_post >= 14)
            & (hue_post <= 33)
            & (hsv_post[:, :, 1] >= 105)
            & (val_post >= 125)
            & ((post_i[:, :, 0] + 18) >= post_i[:, :, 1])
        )
        yellow_ratio = float(np.mean(yellow_mask))

        hue_pre = hsv_pre[:, :, 0]
        val_pre = hsv_pre[:, :, 2]
        yellow_pre_mask = (
            (hue_pre >= 14)
            & (hue_pre <= 33)
            & (hsv_pre[:, :, 1] >= 105)
            & (val_pre >= 125)
            & ((pre_i[:, :, 0] + 18) >= pre_i[:, :, 1])
        )
        yellow_pre_ratio = float(np.mean(yellow_pre_mask))
        yellow_gain = max(0.0, yellow_ratio - yellow_pre_ratio)

        # True green foliage ratio vs built-up / structural surface in T2
        green_foliage_mask = (
            (hue_post >= 34)
            & (hue_post <= 88)
            & (hsv_post[:, :, 1] >= 45)
            & (post_i[:, :, 1] > (post_i[:, :, 0] + 6))
        )
        green_foliage_ratio = float(np.mean(green_foliage_mask))

        mean_bright_post = float(np.mean(post_f))
        ch, cw = post_f.shape[:2]
        y0, y1 = max(0, ch // 4), min(ch, max(ch // 4 + 1, (3 * ch) // 4))
        x0, x1 = max(0, cw // 4), min(cw, max(cw // 4 + 1, (3 * cw) // 4))
        core_post = post_f[y0:y1, x0:x1]
        exg_post_core = float(np.mean(2.0 * core_post[:, :, 1] - core_post[:, :, 0] - core_post[:, :, 2]))
        core_bright_post = float(np.mean(core_post))
        is_bright_roof = (mean_bright_post >= 0.54 and exg_post < 0.04) or (
            core_bright_post >= 0.58 and exg_post_core < 0.04
        )
        is_predominantly_foliage_t2 = green_foliage_ratio > 0.55

        scores = {
            "urban_building_construction": 0.0,
            "vehicle_change": 0.0,
            "road_infrastructure": 0.0,
            "vegetation_clearing": 0.0,
            "natural_variation": 0.12,
        }

        # Vehicle evidence: compact footprint OR new vibrant yellow/amber bus(es) of any fleet size appearing in T2
        is_vehicle_scale = (area_m2 is not None and 2.5 <= area_m2 <= 85.0) or (
            area_m2 is None and max(orig_h, orig_w) <= 24
        )
        has_grass_shift = (exg_post > 0.06) or (exg_pre > 0.06) or (abs(green_gain) > 0.07) or (abs(green_loss) > 0.09)

        if yellow_gain >= 0.045 or (yellow_ratio >= 0.10 and yellow_ratio > yellow_pre_ratio * 1.35):
            scores["vehicle_change"] += 0.96 + min(yellow_gain * 1.4, 0.40)
        elif is_vehicle_scale and aspect_ratio < 3.0 and not has_grass_shift and edge_density >= 0.10 and (sat_delta >= 0.07 or brightness_delta >= 0.12):
            scores["vehicle_change"] += 0.74 + min(edge_density, 0.25)

        # Building / roof structure evidence in Present T2 (diagonal wings may include corner grass, so check edge_post & foliage ratio)
        is_building_scale = (area_m2 is None) or (area_m2 >= 55.0)
        has_t2_structure = edge_post >= 0.085 or (is_bright_roof and edge_density >= 0.05)
        if is_building_scale and aspect_ratio < 3.4 and has_t2_structure and (not is_predominantly_foliage_t2 or is_bright_roof):
            roof_bonus = 0.20 if is_bright_roof else 0.0
            edge_gain_bonus = 0.12 if edge_post >= edge_pre else 0.0
            scores["urban_building_construction"] += 0.80 + min(edge_post, 0.30) + roof_bonus + edge_gain_bonus
        elif is_building_scale and is_bright_roof and brightness_delta >= 0.10 and aspect_ratio < 3.2:
            scores["urban_building_construction"] += 0.85
        elif is_building_scale and brightness_delta >= 0.16 and edge_post >= 0.065 and not is_predominantly_foliage_t2 and abs(green_gain) < 0.08:
            scores["urban_building_construction"] += 0.58

        # Road infrastructure evidence: elongated linear corridor
        if aspect_ratio >= 3.2 and edge_density >= 0.08 and yellow_gain < 0.06:
            scores["road_infrastructure"] += 0.62 + min(aspect_ratio * 0.06, 0.30)

        # Vegetation / natural ground shift when genuine green foliage dominates or site cleared without new structure
        if green_loss > 0.09 and scores["urban_building_construction"] < 0.70 and scores["vehicle_change"] < 0.70:
            scores["vegetation_clearing"] += 0.72 + min(green_loss * 1.4, 0.30)
        elif green_gain > 0.07 and scores["vehicle_change"] < 0.70:
            scores["natural_variation"] += 0.72 + min(green_gain * 1.3, 0.28)
        elif is_predominantly_foliage_t2 and scores["urban_building_construction"] < 0.75 and scores["vehicle_change"] < 0.70:
            scores["natural_variation"] += 0.55

        best_class = max(scores, key=scores.get)
        max_score = scores[best_class]
        if max_score <= 0.15:
            return "natural_variation", 0.60

        total_score = sum(scores.values()) + 1e-6
        confidence = float(np.clip(max_score / total_score, 0.55, 0.95))
        return best_class, round(confidence, 3)
