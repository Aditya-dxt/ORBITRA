"""Local HTTP server and live SatQuery + ARES analysis API for ORBITRA Mission Control.

Enables interactive browser-based upload of custom bi-temporal images (Past T1 /
Present T2), executes real SatQuery change detection (Fine-tuned VHR Siamese,
Building Siamese, or Differential Baseline), computes calibrated confidence &
Shannon uncertainty, maps pixel detections to ENU/WGS84 coordinates, and runs
ARES autonomous triage simulation (Policies B0-B4).
"""

import base64
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
import webbrowser

import cv2
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SATQUERY_ROOT.parent
ARES_ROOT = REPO_ROOT / "ARES"

if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))
if ARES_ROOT.exists() and str(ARES_ROOT) not in sys.path:
    sys.path.insert(0, str(ARES_ROOT))

from satquery.data.dataset import ChangeDetectionDataset
from satquery.data.live_map_fetcher import LiveMapImageryFetcher
from satquery.pipeline import SatQueryPipeline
from satquery.vision.deep_detector import DeepSiameseChangeDetector
from satquery.vision.georeferencing import MissionGeoreferencer
from satquery.vision.hybrid_detector import HybridEnhancedChangeDetector
from satquery.vision.sensitivity_zones import SensitivityZoneMatcher


MAX_UPLOAD_IMAGE_DIM = 1024
MAX_JSON_BODY_BYTES = 64 * 1024 * 1024  # 64 MB


def _encode_png_data_url(img_rgb: np.ndarray) -> str:
    """Encodes an RGB uint8 NumPy array into a base64 PNG data URL."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Failed to PNG-encode output image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_jpeg_data_url(img_rgb: np.ndarray, quality: int = 92) -> str:
    """Encodes an RGB uint8 NumPy array into a compact high-quality base64 JPEG data URL."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode output image")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_image_b64(data_str: str, label: str = "image") -> np.ndarray:
    """Decodes a base64 string (or data URL) into an RGB uint8 NumPy array."""
    if not isinstance(data_str, str) or not data_str.strip():
        raise ValueError(f"Missing or empty base64 payload for {label}")

    payload = data_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 encoding for {label}: {exc}") from exc

    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise ValueError(f"Could not decode {label} (unsupported or corrupt image file)")

    if decoded.ndim == 2:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    elif decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    elif decoded.shape[2] == 3:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    else:
        rgb = decoded[:, :, :3]

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _format_ares_cost(energy_joules: float, energy_wh: Optional[float] = None) -> str:
    """Formats energy expenditure consistently for dashboard badges."""
    wh = energy_wh if energy_wh is not None else (energy_joules / 3600.0)
    return f"{energy_joules:,.0f} J ({wh:.2f} Wh)"


class SatQueryUploadAnalyzer:
    """Stateful, thread-safe SatQuery + ARES analyzer for custom T1/T2 image pairs."""

    CHECKPOINT_PATHS = {
        "finetuned_vhr": SATQUERY_ROOT / "models" / "checkpoints" / "best_siamese_finetuned_vhr.pth",
        "deep_siamese": SATQUERY_ROOT / "models" / "checkpoints" / "best_siamese_model.pth",
    }

    def __init__(self, device: Optional[str] = None):
        if device is None:
            if HAS_TORCH and torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self._lock = threading.Lock()
        self._detector_cache: Dict[str, DeepSiameseChangeDetector] = {}
        self.map_fetcher = LiveMapImageryFetcher()
        self.zone_matcher = SensitivityZoneMatcher.from_default_kanpur()

    @staticmethod
    def _attach_geodetic_bounds(
        candidate_dicts: List[Dict[str, Any]],
        proc_w: int,
        proc_h: int,
        aoi_bbox: Optional[List[float]] = None,
    ) -> Dict[str, List[List[float]]]:
        """Interpolate exact WGS-84 bounds/centers for AOI detections without mutating v1 schema keys."""
        geo_bounds_by_cid: Dict[str, List[List[float]]] = {}
        if aoi_bbox is None or len(aoi_bbox) != 4 or proc_w <= 0 or proc_h <= 0:
            return geo_bounds_by_cid
        west, south, east, north = [float(v) for v in aoi_bbox]
        for c in candidate_dicts:
            cid = c["candidate_id"]
            region = c.get("region") or {}
            bbox = list(region.get("bbox_pixels") or [0, 0, 1, 1])
            xmin_c = max(0, min(proc_w - 1, int(bbox[0])))
            xmax_c = max(xmin_c + 1, min(proc_w, int(bbox[2])))
            ymin_c = max(0, min(proc_h - 1, int(bbox[1])))
            ymax_c = max(ymin_c + 1, min(proc_h, int(bbox[3])))
            lon_min = west + (xmin_c / float(proc_w)) * (east - west)
            lon_max = west + (xmax_c / float(proc_w)) * (east - west)
            lat_max = north - (ymin_c / float(proc_h)) * (north - south)
            lat_min = north - (ymax_c / float(proc_h)) * (north - south)
            geo_bounds_by_cid[cid] = [
                [round(lat_min, 6), round(lon_min, 6)],
                [round(lat_max, 6), round(lon_max, 6)],
            ]
            coords = region.get("coordinates")
            if isinstance(coords, dict):
                coords["center_lat"] = round((lat_min + lat_max) / 2.0, 6)
                coords["center_lon"] = round((lon_min + lon_max) / 2.0, 6)
        return geo_bounds_by_cid

    def get_available_models(self) -> Dict[str, Any]:
        """Returns discovered model checkpoints and preferred default selection."""
        vhr_exists = self.CHECKPOINT_PATHS["finetuned_vhr"].exists()
        base_deep_exists = self.CHECKPOINT_PATHS["deep_siamese"].exists()

        default_model = "hybrid_enhanced"

        return {
            "cuda_available": bool(HAS_TORCH and torch.cuda.is_available()),
            "device": self.device,
            "default_model": default_model,
            "sensitivity_zones": self.zone_matcher.get_stats(),
            "models": {
                "hybrid_enhanced": {
                    "available": True,
                    "path": str(self.CHECKPOINT_PATHS["finetuned_vhr"]) if vhr_exists else None,
                    "label": "Enhanced Hybrid (VHR Neural + Building & Vehicle Detector)",
                },
                "two_stage_routing": {
                    "available": True,
                    "path": str(self.CHECKPOINT_PATHS["finetuned_vhr"]) if vhr_exists else None,
                    "label": "Two-Stage Live Compute Routing (Fast Scan -> Selective Hybrid VHR)",
                },
                "finetuned_vhr": {
                    "available": vhr_exists,
                    "path": str(self.CHECKPOINT_PATHS["finetuned_vhr"]),
                    "label": "Siamese UNet-Attention (Fine-Tuned VHR CDD_Real)",
                },
                "deep_siamese": {
                    "available": base_deep_exists,
                    "path": str(self.CHECKPOINT_PATHS["deep_siamese"]),
                    "label": "Siamese ResNet34-UNet (Building Checkpoint)",
                },
                "baseline": {
                    "available": True,
                    "path": None,
                    "label": "Differential Baseline (Spectral + Sobel Gradient)",
                },
            },
        }

    def _resolve_model(self, model_choice: str) -> Tuple[str, Optional[str], str]:
        """Resolves requested model_choice into (model_type, checkpoint_path, resolved_key)."""
        choice = (model_choice or "auto").strip().lower()
        vhr_path = self.CHECKPOINT_PATHS["finetuned_vhr"]
        deep_path = self.CHECKPOINT_PATHS["deep_siamese"]

        if choice in ("two_stage_routing", "two_stage", "adaptive_two_stage"):
            ckpt = str(vhr_path) if vhr_path.exists() else (str(deep_path) if deep_path.exists() else None)
            return "two_stage_routing", ckpt, "two_stage_routing"

        if choice in ("auto", "hybrid_enhanced", "hybrid"):
            if vhr_path.exists():
                return "hybrid_enhanced", str(vhr_path), "hybrid_enhanced"
            if deep_path.exists():
                return "hybrid_enhanced", str(deep_path), "hybrid_enhanced"
            return "hybrid_enhanced", None, "hybrid_enhanced"

        if choice == "finetuned_vhr":
            if vhr_path.exists():
                return "deep_siamese", str(vhr_path), "finetuned_vhr"
            if deep_path.exists():
                return "deep_siamese", str(deep_path), "deep_siamese"
            return "baseline", None, "baseline"

        if choice == "deep_siamese":
            if deep_path.exists():
                return "deep_siamese", str(deep_path), "deep_siamese"
            if vhr_path.exists():
                return "deep_siamese", str(vhr_path), "finetuned_vhr"
            return "baseline", None, "baseline"

        return "baseline", None, "baseline"

    def _get_cached_detector(
        self, checkpoint_path: str, threshold: float, min_pixel_area: int
    ) -> DeepSiameseChangeDetector:
        """Caches loaded neural weights while updating per-call detection thresholds."""
        detector = self._detector_cache.get(checkpoint_path)
        if detector is None:
            detector = DeepSiameseChangeDetector(
                checkpoint_path=checkpoint_path,
                threshold=threshold,
                min_contour_area=min_pixel_area,
                device=self.device,
            )
            self._detector_cache[checkpoint_path] = detector
        else:
            detector.threshold = float(threshold)
            detector.min_contour_area = int(min_pixel_area)
        return detector

    def _build_hybrid_detector(
        self,
        checkpoint_path: Optional[str],
        threshold: float,
        min_pixel_area: int,
    ) -> HybridEnhancedChangeDetector:
        """Constructs the calibrated dual-checkpoint HybridEnhancedChangeDetector."""
        deep_det = (
            self._get_cached_detector(
                checkpoint_path=checkpoint_path,
                threshold=threshold,
                min_pixel_area=min_pixel_area,
            )
            if checkpoint_path is not None
            else None
        )
        base_ckpt = self.CHECKPOINT_PATHS.get("deep_siamese")
        base_ckpt_str = (
            str(base_ckpt)
            if base_ckpt is not None and base_ckpt.exists() and str(base_ckpt) != checkpoint_path
            else None
        )
        base_det = (
            self._get_cached_detector(
                checkpoint_path=base_ckpt_str,
                threshold=threshold,
                min_pixel_area=min_pixel_area,
            )
            if base_ckpt_str is not None
            else None
        )
        return HybridEnhancedChangeDetector(
            checkpoint_path=checkpoint_path,
            threshold=threshold,
            min_contour_area=min_pixel_area,
            device=self.device,
            deep_detector=deep_det,
            base_checkpoint_path=base_ckpt_str,
            base_detector=base_det,
            calibrate_weights=True,
        )

    def _run_two_stage_live_routing(
        self,
        img_pre: np.ndarray,
        img_post: np.ndarray,
        geo: MissionGeoreferencer,
        pair_id: str,
        checkpoint_path: Optional[str],
        threshold: float,
        min_pixel_area: int,
        effective_gsd: float,
        policy_id: str,
        battery_wh: float,
        allow_human_review: bool,
        aoi_bbox: Optional[List[float]] = None,
    ) -> Tuple[
        List[Dict[str, Any]],
        np.ndarray,
        np.ndarray,
        Dict[str, Dict[str, Any]],
        Dict[str, Any],
        List[Dict[str, Any]],
        Dict[str, Any],
    ]:
        """Stage 1 cheap scan -> ARES routing -> Stage 2 Hybrid VHR on escalated crops."""
        proc_h, proc_w = img_pre.shape[:2]
        stage1_thresh = max(0.20, min(0.35, float(threshold) * 0.72))

        with self._lock:
            stage1_pipeline = SatQueryPipeline(
                threshold=stage1_thresh,
                min_pixel_area=min_pixel_area,
                georeferencer=geo,
                model_type="baseline",
            )
            s1_res = stage1_pipeline.process_pair(img_pre, img_post, image_pair_id=pair_id)

        s1_cands: List[Dict[str, Any]] = s1_res["candidate_dicts"]
        heatmap = np.clip(s1_res["heatmap"].astype(np.float32), 0.0, 1.0)
        binary_mask = s1_res["binary_mask"].astype(np.uint8)
        if heatmap.shape[:2] != (proc_h, proc_w):
            heatmap = cv2.resize(heatmap, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        if binary_mask.shape[:2] != (proc_h, proc_w):
            binary_mask = cv2.resize(binary_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)

        # Stage-1 ARES policy planning determines which targets escalate to STRONGER_MODEL
        ares_map_s1, _, _ = self._run_ares_simulation(
            candidate_dicts=s1_cands,
            policy_id=policy_id,
            battery_wh=float(battery_wh),
            allow_human_review=bool(allow_human_review),
            apply_sensitivity_triage=False,
        )

        with self._lock:
            stage2_detector = self._build_hybrid_detector(
                checkpoint_path=checkpoint_path,
                threshold=threshold,
                min_pixel_area=min_pixel_area,
            )

        escalated_mask = np.zeros((proc_h, proc_w), dtype=bool)
        escalated_count = 0
        confirmed_count = 0
        rejected_count = 0
        kept_candidates: List[Dict[str, Any]] = []
        stage2_notes_by_cid: Dict[str, str] = {}

        for cand in s1_cands:
            cid = cand["candidate_id"]
            ares_info = ares_map_s1.get(cid, {})
            if ares_info.get("ares_recommendation") != "STRONGER_MODEL":
                kept_candidates.append(cand)
                continue

            escalated_count += 1
            bx0, by0, bx1, by1 = [int(v) for v in cand["region"]["bbox_pixels"]]
            bx0 = max(0, min(proc_w - 1, bx0))
            bx1 = max(bx0 + 1, min(proc_w, bx1))
            by0 = max(0, min(proc_h - 1, by0))
            by1 = max(by0 + 1, min(proc_h, by1))

            # Provide spatial context (>= 96x96 px) around escalated bbox for U-Net receptive field
            bw, bh = bx1 - bx0, by1 - by0
            pad_x = max(48, (96 - bw) // 2 + 16, bw // 2)
            pad_y = max(48, (96 - bh) // 2 + 16, bh // 2)
            cx0 = max(0, bx0 - pad_x)
            cx1 = min(proc_w, bx1 + pad_x)
            cy0 = max(0, by0 - pad_y)
            cy1 = min(proc_h, by1 + pad_y)

            pre_crop = img_pre[cy0:cy1, cx0:cx1]
            post_crop = img_post[cy0:cy1, cx0:cx1]
            with self._lock:
                crop_hm, crop_bm = stage2_detector.detect_changes(pre_crop, post_crop)

            escalated_mask[cy0:cy1, cx0:cx1] = True
            rx0, ry0 = bx0 - cx0, by0 - cy0
            rx1, ry1 = bx1 - cx0, by1 - cy0
            sub_hm = crop_hm[ry0:ry1, rx0:rx1]
            sub_bm = crop_bm[ry0:ry1, rx0:rx1]

            heatmap[by0:by1, bx0:bx1] = sub_hm
            binary_mask[by0:by1, bx0:bx1] = sub_bm

            active_px = int(np.count_nonzero(sub_bm))
            max_prob = float(sub_hm.max()) if sub_hm.size > 0 else 0.0
            if active_px == 0 and max_prob < threshold:
                rejected_count += 1
                binary_mask[by0:by1, bx0:bx1] = 0
                continue

            confirmed_count += 1
            raw_score = float(np.mean(sub_hm[sub_bm > 0])) if active_px > 0 else max_prob
            new_conf, new_unc = stage1_pipeline.calibrator.calibrate_candidate(raw_score)
            new_cls, _ = stage1_pipeline.classifier.classify_patch(
                img_pre[by0:by1, bx0:bx1],
                img_post[by0:by1, bx0:bx1],
                gsd_meters=effective_gsd,
            )
            prev_conf = float(cand["confidence"])
            prev_unc = float(cand["uncertainty"])
            cand["confidence"] = new_conf
            cand["uncertainty"] = new_unc
            cand["predicted_change"] = new_cls
            stage2_notes_by_cid[cid] = (
                f"[Stage-2 Hybrid VHR Confirmed: p {prev_conf:.2f}->{new_conf:.2f}, "
                f"u {prev_unc:.2f}->{new_unc:.2f}]"
            )
            kept_candidates.append(cand)

        geo_bounds_by_cid = self._attach_geodetic_bounds(
            kept_candidates, proc_w=proc_w, proc_h=proc_h, aoi_bbox=aoi_bbox
        )
        ares_map, ares_report, ledger_records = self._run_ares_simulation(
            candidate_dicts=kept_candidates,
            policy_id=policy_id,
            battery_wh=float(battery_wh),
            allow_human_review=bool(allow_human_review),
            georeferencer=geo,
            geo_bounds_by_cid=geo_bounds_by_cid,
            apply_sensitivity_triage=True,
        )
        for cid_note, prefix in stage2_notes_by_cid.items():
            if cid_note in ares_map:
                ares_map[cid_note]["ares_reason"] = (
                    f"{prefix} {ares_map[cid_note].get('ares_reason', '')}"
                ).strip()
        for rec in ledger_records:
            cid_rec = rec.get("candidate_id")
            if cid_rec in stage2_notes_by_cid:
                rec["reason"] = f"{stage2_notes_by_cid[cid_rec]} {rec.get('reason', '')}".strip()

        compute_pct = round(
            100.0 * float(np.count_nonzero(escalated_mask)) / float(max(1, proc_h * proc_w)),
            1,
        )
        routing_meta = {
            "model_mode": "two_stage_routing",
            "execution_description": (
                f"Two-Stage Live Compute Routing (Stage-1 Baseline: {len(s1_cands)} boxes -> "
                f"Stage-2 Hybrid VHR on {escalated_count} ARES-escalated crops, "
                f"{confirmed_count} confirmed, {rejected_count} rejected · {compute_pct}% pixels)"
            ),
            "two_stage_routing": True,
            "stage1_candidate_count": len(s1_cands),
            "stage2_escalated_count": escalated_count,
            "stage2_confirmed_count": confirmed_count,
            "stage2_rejected_count": rejected_count,
            "compute_pixel_pct": compute_pct,
        }
        return (
            kept_candidates,
            heatmap,
            binary_mask,
            ares_map,
            ares_report,
            ledger_records,
            routing_meta,
        )

    def _run_ares_simulation(
        self,
        candidate_dicts: List[Dict[str, Any]],
        policy_id: str,
        battery_wh: float,
        allow_human_review: bool,
        georeferencer: Optional[MissionGeoreferencer] = None,
        geo_bounds_by_cid: Optional[Dict[str, List[List[float]]]] = None,
        apply_sensitivity_triage: bool = True,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        """Executes ARES autonomous mission simulation on SatQuery candidate records."""
        if not ARES_ROOT.exists():
            return {}, {"error": "ARES directory not found", "provenance": "UNAVAILABLE"}, []

        from ares.policies.b0_fixed_pass import B0FixedPassPolicy
        from ares.policies.b1_uncertainty_first import B1UncertaintyFirstPolicy
        from ares.policies.b2_adaptive_computation import (
            B2AdaptiveComputationConfig,
            B2AdaptiveComputationPolicy,
        )
        from ares.policies.b3_joint_policy import B3JointPolicy, B3JointPolicyConfig
        from ares.policies.b4_greedy_benefit_per_energy import B4GreedyBenefitPerEnergyPolicy
        from ares.schemas.candidate_state import ActionType, AresCandidateState, ImportanceTier
        from ares.schemas.provenance import DataProvenance, ProvenanceValue
        from ares.schemas.satquery_record import SatQueryCandidateRecord as AresCandidateRecord
        from ares.scoring.importance import ImportanceScorer
        from ares.simulation.simulator import MissionSimulationConfig, MissionSimulator

        scorer = ImportanceScorer()
        bounds_map = geo_bounds_by_cid or {}

        sim_states: List[AresCandidateState] = []
        state_by_id: Dict[str, AresCandidateState] = {}
        zone_match_by_cid: Dict[str, Dict[str, Any]] = {}
        pre_triaged_cids: Dict[str, Tuple[str, str, str, str]] = {}

        for item in candidate_dicts:
            cid = item["candidate_id"]
            ares_rec = AresCandidateRecord(**item)
            state = AresCandidateState(detection=ares_rec)

            probe = dict(item)
            if cid in bounds_map:
                probe["geo_bounds"] = bounds_map[cid]
            zmatch = self.zone_matcher.match_candidate(probe, georeferencer=georeferencer)
            zone_match_by_cid[cid] = zmatch

            if apply_sensitivity_triage:
                legal_status = zmatch["legal_status"]
                if legal_status == "MAP_ONLY_NON_STRUCTURAL":
                    scorer.apply_to_candidate_state(state, zone_id="map_only_non_structural")
                    view_grp = zmatch["change_view_group"]
                    in_zone_note = (
                        f" Inside {zmatch['primary_zone_name']} but ignored for sensitivity alert."
                        if zmatch["spatial_in_zone"]
                        else ""
                    )
                    reason_msg = (
                        f"Map-only {view_grp} change — shown & filterable on map; does not trigger "
                        f"sensitivity-zone alerts or UAV dispatch.{in_zone_note}"
                    )
                    pre_triaged_cids[cid] = ("NONE (MAP VIEW ONLY)", "badge-info", "MAP_ONLY", reason_msg)
                    state_by_id[cid] = state
                    continue

                if legal_status == "CLEAR_SUITABLE_CONSTRUCTION":
                    scorer.apply_to_candidate_state(state, zone_id="clear_unrestricted")
                    reason_msg = (
                        "Outside Kanpur sensitivity zones — cleared as suitable/permissible "
                        "construction area; UAV flight skipped (0.00 Wh saved)."
                    )
                    pre_triaged_cids[cid] = ("CLEAR (SUITABLE / NO FLIGHT)", "badge-success", "CLEARED", reason_msg)
                    state_by_id[cid] = state
                    continue

                # Restricted/illegal zone alert OR outside loaded dataset coverage
                scorer.apply_to_candidate_state(
                    state,
                    zone_id=(
                        zmatch["primary_zone_type"]
                        if zmatch["zone_alert"]
                        else "standard_zone"
                    ),
                )
            else:
                change_type = str(item.get("predicted_change", "unknown")).lower()
                if any(k in change_type for k in ("construction", "building", "road", "infra", "urban")):
                    state.set_importance(ImportanceTier.HIGH)
                elif any(k in change_type for k in ("clear", "deforest", "vehicle", "car", "excavat")):
                    state.set_importance(ImportanceTier.MEDIUM)
                else:
                    state.set_importance(ImportanceTier.LOW)

            sim_states.append(state)
            state_by_id[cid] = state

        pid = (policy_id or "B2").strip().upper()
        if pid == "B0":
            policy = B0FixedPassPolicy()
        elif pid == "B1":
            policy = B1UncertaintyFirstPolicy()
        elif pid == "B3":
            cfg = B3JointPolicyConfig(
                allow_human_review=ProvenanceValue(
                    value=bool(allow_human_review),
                    provenance=DataProvenance.ASSUMED,
                    notes="User-configured human review option in live dashboard",
                )
            )
            policy = B3JointPolicy(config=cfg)
        elif pid == "B4":
            policy = B4GreedyBenefitPerEnergyPolicy()
        else:
            pid = "B2"
            cfg = B2AdaptiveComputationConfig(
                allow_human_review_fallback=ProvenanceValue(
                    value=bool(allow_human_review),
                    provenance=DataProvenance.ASSUMED,
                    notes="User-configured human review fallback in live dashboard",
                )
            )
            policy = B2AdaptiveComputationPolicy(config=cfg)

        sim_config = MissionSimulationConfig(
            initial_battery_joules=max(1.0, float(battery_wh)) * 3600.0
        )
        simulator = MissionSimulator(config=sim_config)
        report = simulator.run_mission(policy=policy, candidates=sim_states)

        ledger_by_cid = {}
        for rec in simulator.ledger.records:
            if rec.candidate_id in state_by_id:
                ledger_by_cid[rec.candidate_id] = rec

        per_candidate: Dict[str, Dict[str, Any]] = {}
        init_batt_j = float(report.initial_battery_joules)
        ledger = [rec.model_dump(mode="json") for rec in simulator.ledger.records]

        for cid, st in state_by_id.items():
            zmatch = zone_match_by_cid.get(cid, {})
            if cid in pre_triaged_cids:
                disp_label, badge_cls, st_status, reason_msg = pre_triaged_cids[cid]
                per_candidate[cid] = {
                    "ares_recommendation": "NONE",
                    "ares_recommendation_label": disp_label,
                    "ares_badge_override": badge_cls,
                    "ares_status": st_status,
                    "ares_energy_j": 0.0,
                    "ares_energy_wh": 0.0,
                    "ares_cost": _format_ares_cost(0.0),
                    "ares_benefit": 0.0,
                    "ares_reason": reason_msg,
                    "importance_weight": float(st.importance_weight.value),
                    "sensitivity_zone": zmatch,
                }
                ledger.append({
                    "candidate_id": cid,
                    "policy_id": pid,
                    "selected_action": ActionType.NONE.value,
                    "reserve_feasible": True,
                    "action_energy_joules": 0.0,
                    "remaining_battery_joules": float(report.final_battery_joules),
                    "estimated_benefit": 0.0,
                    "reason": reason_msg,
                    "sensitivity_zone_status": zmatch.get("legal_status"),
                })
                continue

            rec = ledger_by_cid.get(cid)
            if rec is not None:
                action_val = rec.selected_action.value
                energy_j = float(rec.action_energy_joules or 0.0)
                status_val = "SKIPPED" if action_val == "NONE" else ("DEFERRED" if not rec.reserve_feasible else "INSPECTED")
                benefit_val = float(rec.estimated_benefit or 0.0)
                reason_val = rec.reason
            else:
                action_val = "DEFERRED"
                energy_j = 0.0
                status_val = "DEFERRED"
                benefit_val = 0.0
                reason_val = "Deferred due to return-reserve energy budget after higher-priority sensitivity targets."

            if zmatch.get("zone_alert") and zmatch.get("primary_zone_name"):
                reason_val = f"[{zmatch['restriction_level']}: {zmatch['primary_zone_name']} · w={st.importance_weight.value:.1f}] {reason_val}"

            per_candidate[cid] = {
                "ares_recommendation": action_val,
                "ares_status": status_val,
                "ares_energy_j": round(energy_j, 2),
                "ares_energy_wh": round(energy_j / 3600.0, 4),
                "ares_cost": _format_ares_cost(energy_j),
                "ares_benefit": round(benefit_val, 4),
                "ares_reason": reason_val,
                "importance_weight": float(st.importance_weight.value),
                "sensitivity_zone": zmatch,
            }

        report_dict = report.model_dump(mode="json")
        # Include accurate candidate separation counts for dashboard summary
        alerts_cnt = sum(1 for z in zone_match_by_cid.values() if z.get("zone_alert"))
        clear_cnt = sum(1 for z in zone_match_by_cid.values() if z.get("legal_status") == "CLEAR_SUITABLE_CONSTRUCTION")
        map_only_cnt = sum(1 for z in zone_match_by_cid.values() if z.get("legal_status") == "MAP_ONLY_NON_STRUCTURAL")
        outside_cnt = sum(1 for z in zone_match_by_cid.values() if z.get("legal_status") == "OUTSIDE_DATASET_COVERAGE")
        report_dict["candidates_total"] = len(candidate_dicts)
        report_dict["sensitivity_summary"] = {
            "zone_alerts_count": alerts_cnt,
            "clear_suitable_count": clear_cnt,
            "map_only_count": map_only_cnt,
            "outside_coverage_count": outside_cnt,
            "building_count": sum(1 for z in zone_match_by_cid.values() if z.get("change_view_group") == "building"),
            "vehicle_count": sum(1 for z in zone_match_by_cid.values() if z.get("change_view_group") == "vehicle"),
            "grass_count": sum(1 for z in zone_match_by_cid.values() if z.get("change_view_group") == "grass"),
            "initial_battery_wh": round(init_batt_j / 3600.0, 2),
            "dataset": self.zone_matcher.get_stats(),
        }
        return per_candidate, report_dict, ledger

    def analyze_pair(
        self,
        pre_image_b64: str,
        post_image_b64: str,
        zone_name: str = "Custom Upload Analysis",
        model_choice: str = "auto",
        threshold: float = 0.42,
        min_pixel_area: int = 12,
        gsd_meters: float = 0.5,
        home_lat: float = 26.4470,
        home_lon: float = 80.1980,
        tile_anchor_m: float = 500.0,
        policy_id: str = "B2",
        battery_wh: float = 18.0,
        allow_human_review: bool = True,
        t1_label: str = "Past (T1)",
        t2_label: str = "Present (T2)",
    ) -> Dict[str, Any]:
        """Runs full SatQuery + ARES pipeline on uploaded T1 and T2 base64 images."""
        img_pre = _decode_image_b64(pre_image_b64, label="Past image (T1)")
        img_post = _decode_image_b64(post_image_b64, label="Present image (T2)")
        return self._analyze_arrays(
            img_pre=img_pre,
            img_post=img_post,
            zone_key="custom_upload",
            zone_name=zone_name,
            model_choice=model_choice,
            threshold=threshold,
            min_pixel_area=min_pixel_area,
            gsd_meters=gsd_meters,
            home_lat=home_lat,
            home_lon=home_lon,
            tile_anchor_m=tile_anchor_m,
            policy_id=policy_id,
            battery_wh=battery_wh,
            allow_human_review=allow_human_review,
            t1_label=t1_label,
            t2_label=t2_label,
        )

    def analyze_aoi(
        self,
        bbox: List[float],
        t1_date: str,
        t2_date: str,
        imagery_source: str = "auto",
        max_cloud: float = 20.0,
        zone_name: str = "Live Map AOI Analysis",
        model_choice: str = "auto",
        threshold: float = 0.42,
        min_pixel_area: int = 12,
        tile_anchor_m: float = 500.0,
        policy_id: str = "B2",
        battery_wh: float = 18.0,
        allow_human_review: bool = True,
    ) -> Dict[str, Any]:
        """Fetches real imagery for a map AOI bounding box and dates, then runs SatQuery + ARES."""
        fetched = self.map_fetcher.fetch_aoi_pair(
            bbox=bbox,
            t1_str=t1_date,
            t2_str=t2_date,
            source=imagery_source,
            max_cloud=max_cloud,
        )
        metrics = fetched["aoi_metrics"]
        out = self._analyze_arrays(
            img_pre=fetched["img_pre"],
            img_post=fetched["img_post"],
            zone_key="live_map_aoi",
            zone_name=zone_name,
            model_choice=model_choice,
            threshold=threshold,
            min_pixel_area=min_pixel_area,
            gsd_meters=fetched["gsd_meters"],
            home_lat=metrics["center_lat"],
            home_lon=metrics["center_lon"],
            tile_anchor_m=tile_anchor_m,
            policy_id=policy_id,
            battery_wh=battery_wh,
            allow_human_review=allow_human_review,
            t1_label=fetched["t1_actual_date"],
            t2_label=fetched["t2_actual_date"],
            aoi_bbox=[float(x) for x in bbox],
            sensor_override=f"{fetched['source_label']}",
            extra_meta={
                "source_used": fetched["source_used"],
                "t1_scene_id": fetched["t1_scene_id"],
                "t2_scene_id": fetched["t2_scene_id"],
                "aoi_area_km2": round(metrics["area_km2"], 4),
                "warning": fetched.get("warning"),
            },
        )
        return out

    def _analyze_arrays(
        self,
        img_pre: np.ndarray,
        img_post: np.ndarray,
        zone_key: str = "custom_upload",
        zone_name: str = "Custom Upload Analysis",
        model_choice: str = "auto",
        threshold: float = 0.42,
        min_pixel_area: int = 12,
        gsd_meters: float = 0.5,
        home_lat: float = 26.4470,
        home_lon: float = 80.1980,
        tile_anchor_m: float = 500.0,
        policy_id: str = "B2",
        battery_wh: float = 18.0,
        allow_human_review: bool = True,
        t1_label: str = "Past (T1)",
        t2_label: str = "Present (T2)",
        aoi_bbox: Optional[List[float]] = None,
        sensor_override: Optional[str] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Core SatQuery + ARES pipeline operating on in-memory RGB arrays."""
        orig_h, orig_w = img_pre.shape[:2]
        post_h, post_w = img_post.shape[:2]
        resized_post = False
        if (post_h, post_w) != (orig_h, orig_w):
            interp = cv2.INTER_AREA if (post_h * post_w > orig_h * orig_w) else cv2.INTER_LINEAR
            img_post = cv2.resize(img_post, (orig_w, orig_h), interpolation=interp)
            resized_post = True

        scale_factor = 1.0
        max_dim = max(orig_h, orig_w)
        if max_dim > MAX_UPLOAD_IMAGE_DIM:
            scale_factor = float(max_dim) / float(MAX_UPLOAD_IMAGE_DIM)
            new_w = max(32, int(round(orig_w / scale_factor)))
            new_h = max(32, int(round(orig_h / scale_factor)))
            img_pre = cv2.resize(img_pre, (new_w, new_h), interpolation=cv2.INTER_AREA)
            img_post = cv2.resize(img_post, (new_w, new_h), interpolation=cv2.INTER_AREA)

        proc_h, proc_w = img_pre.shape[:2]
        effective_gsd = max(0.01, float(gsd_meters)) * scale_factor

        # Sub-pixel co-registration diagnostic
        shift_dx, shift_dy = 0.0, 0.0
        if proc_h >= 16 and proc_w >= 16:
            try:
                shift_dx, shift_dy = ChangeDetectionDataset.check_spatial_alignment(
                    img_pre, img_post
                )
                if math.isnan(shift_dx) or math.isnan(shift_dy):
                    shift_dx, shift_dy = 0.0, 0.0
            except Exception:
                shift_dx, shift_dy = 0.0, 0.0

        threshold = float(np.clip(threshold, 0.05, 0.95))
        min_pixel_area = max(4, int(min_pixel_area))

        model_type, checkpoint_path, resolved_model_key = self._resolve_model(model_choice)

        geo = MissionGeoreferencer(
            home_lat=float(home_lat),
            home_lon=float(home_lon),
            home_alt=100.0,
            tile_anchor_x=float(tile_anchor_m),
            tile_anchor_y=float(tile_anchor_m),
            gsd_x=effective_gsd,
            gsd_y=effective_gsd,
            default_flight_alt=60.0,
        )

        pair_id = f"sq_custom_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        routing_meta: Optional[Dict[str, Any]] = None

        if model_type == "two_stage_routing":
            (
                candidate_dicts,
                heatmap,
                binary_mask,
                ares_map,
                ares_report,
                ledger_records,
                routing_meta,
            ) = self._run_two_stage_live_routing(
                img_pre=img_pre,
                img_post=img_post,
                geo=geo,
                pair_id=pair_id,
                checkpoint_path=checkpoint_path,
                threshold=threshold,
                min_pixel_area=min_pixel_area,
                effective_gsd=effective_gsd,
                policy_id=policy_id,
                battery_wh=battery_wh,
                allow_human_review=allow_human_review,
                aoi_bbox=aoi_bbox,
            )
            geo_bounds_by_cid = self._attach_geodetic_bounds(
                candidate_dicts, proc_w=proc_w, proc_h=proc_h, aoi_bbox=aoi_bbox
            )
            result = {
                "model_mode": routing_meta["model_mode"],
                "execution_description": routing_meta["execution_description"],
            }
        else:
            with self._lock:
                detector = None
                if model_type == "hybrid_enhanced":
                    detector = self._build_hybrid_detector(
                        checkpoint_path=checkpoint_path,
                        threshold=threshold,
                        min_pixel_area=min_pixel_area,
                    )
                elif model_type == "deep_siamese" and checkpoint_path is not None:
                    detector = self._get_cached_detector(
                        checkpoint_path=checkpoint_path,
                        threshold=threshold,
                        min_pixel_area=min_pixel_area,
                    )

                pipeline = SatQueryPipeline(
                    threshold=threshold,
                    min_pixel_area=min_pixel_area,
                    georeferencer=geo,
                    model_type=model_type,
                    checkpoint_path=checkpoint_path,
                    detector=detector,
                )
                result = pipeline.process_pair(img_pre, img_post, image_pair_id=pair_id)

            candidate_dicts = result["candidate_dicts"]
            heatmap = np.clip(result["heatmap"].astype(np.float32), 0.0, 1.0)
            binary_mask = result["binary_mask"].astype(np.uint8)
            if heatmap.shape[:2] != (proc_h, proc_w):
                heatmap = cv2.resize(heatmap, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
            if binary_mask.shape[:2] != (proc_h, proc_w):
                binary_mask = cv2.resize(binary_mask, (proc_w, proc_h), interpolation=cv2.INTER_NEAREST)

            geo_bounds_by_cid = self._attach_geodetic_bounds(
                candidate_dicts, proc_w=proc_w, proc_h=proc_h, aoi_bbox=aoi_bbox
            )

            # Run ARES autonomous verification planning + spatial sensitivity zone triage
            ares_map, ares_report, ledger_records = self._run_ares_simulation(
                candidate_dicts=candidate_dicts,
                policy_id=policy_id,
                battery_wh=float(battery_wh),
                allow_human_review=bool(allow_human_review),
                georeferencer=geo,
                geo_bounds_by_cid=geo_bounds_by_cid,
                apply_sensitivity_triage=True,
            )

        # Render Magma heatmap RGB
        heatmap_u8 = (heatmap * 255.0).astype(np.uint8)
        magma_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_MAGMA)
        heatmap_rgb = cv2.cvtColor(magma_bgr, cv2.COLOR_BGR2RGB)

        # Render crisp visual mask overlay on darkened post image
        mask_bool = binary_mask > 0
        mask_rgb = (img_post.astype(np.float32) * 0.28).astype(np.uint8)
        mask_rgb[mask_bool] = np.array([56, 189, 248], dtype=np.uint8)

        dashboard_candidates: List[Dict[str, Any]] = []
        for c in candidate_dicts:
            cid = c["candidate_id"]
            ares_info = ares_map.get(cid, {})
            region = c.get("region", {})
            local_grid = region.get("local_grid", {})
            coords = region.get("coordinates") or {}
            bbox = list(region.get("bbox_pixels") or [0, 0, 1, 1])

            gx = float(local_grid.get("x_meters", 0.0))
            gy = float(local_grid.get("y_meters", 0.0))
            transit_m = math.hypot(gx, gy)

            xmin, ymin, xmax, ymax = [int(v) for v in bbox]
            xmin_c = max(0, min(proc_w - 1, xmin))
            xmax_c = max(xmin_c + 1, min(proc_w, xmax))
            ymin_c = max(0, min(proc_h - 1, ymin))
            ymax_c = max(ymin_c + 1, min(proc_h, ymax))
            mask_px = int(np.count_nonzero(mask_bool[ymin_c:ymax_c, xmin_c:xmax_c]))
            if mask_px <= 0:
                mask_px = (xmax_c - xmin_c) * (ymax_c - ymin_c)
            area_m2 = round(float(mask_px) * effective_gsd * effective_gsd, 2)

            rec_action = ares_info.get("ares_recommendation")
            if not rec_action:
                if c["uncertainty"] >= 0.65:
                    rec_action = "RECAPTURE"
                elif c["uncertainty"] >= 0.35:
                    rec_action = "STRONGER_MODEL"
                else:
                    rec_action = "NONE"

            badge_map = {
                "RECAPTURE": ("RECAPTURE (UAV FLIGHT)", "badge-danger"),
                "STRONGER_MODEL": ("STRONGER_MODEL (DEEP SIAMESE)", "badge-warning"),
                "HUMAN_REVIEW": ("HUMAN_REVIEW (ANALYST)", "badge-info"),
                "NONE": ("NONE (CONFIRMED)", "badge-success"),
                "DEFERRED": ("DEFERRED (RESERVE LIMIT)", "badge-warning"),
            }
            rec_label, ares_badge = badge_map.get(
                rec_action, (str(rec_action), "badge-info")
            )
            if ares_info.get("ares_recommendation_label"):
                rec_label = str(ares_info["ares_recommendation_label"])
            if ares_info.get("ares_badge_override"):
                ares_badge = str(ares_info["ares_badge_override"])
            cost_str = ares_info.get("ares_cost", _format_ares_cost(0.0))
            lat_val = round(float(coords.get("center_lat", home_lat)), 6)
            lon_val = round(float(coords.get("center_lon", home_lon)), 6)
            geo_bounds = geo_bounds_by_cid.get(cid)
            if geo_bounds is None and aoi_bbox is not None and len(aoi_bbox) == 4:
                west, south, east, north = [float(v) for v in aoi_bbox]
                lon_min = west + (xmin_c / float(proc_w)) * (east - west)
                lon_max = west + (xmax_c / float(proc_w)) * (east - west)
                lat_max = north - (ymin_c / float(proc_h)) * (north - south)
                lat_min = north - (ymax_c / float(proc_h)) * (north - south)
                geo_bounds = [
                    [round(lat_min, 6), round(lon_min, 6)],
                    [round(lat_max, 6), round(lon_max, 6)],
                ]
                lat_val = round((lat_min + lat_max) / 2.0, 6)
                lon_val = round((lon_min + lon_max) / 2.0, 6)

            zmatch = ares_info.get("sensitivity_zone") or {}
            cand_entry = {
                "candidate_id": cid,
                "confidence": round(float(c["confidence"]), 4),
                "uncertainty": round(float(c["uncertainty"]), 4),
                "shannon_entropy": round(float(c["uncertainty"]), 4),
                "bbox_pixels": bbox,
                "pixel_area": mask_px,
                "area_m2": area_m2,
                "area_ha": round(area_m2 / 10000.0, 4),
                "local_grid": {
                    "x_meters": round(gx, 1),
                    "y_meters": round(gy, 1),
                    "z_meters": 60.0,
                },
                "transit_distance_m": round(transit_m, 1),
                "coordinates": {
                    "center_lat": lat_val,
                    "center_lon": lon_val,
                },
                "predicted_change": str(c.get("predicted_change", "unknown")),
                "change_view_group": zmatch.get("change_view_group", "building"),
                "spatial_in_zone": bool(zmatch.get("spatial_in_zone", False)),
                "zone_alert": bool(zmatch.get("zone_alert", False)),
                "legal_status": zmatch.get("legal_status", "OUTSIDE_DATASET_COVERAGE"),
                "primary_zone_type": zmatch.get("primary_zone_type", "clear_unrestricted"),
                "primary_zone_name": zmatch.get("primary_zone_name"),
                "restriction_level": zmatch.get("restriction_level", "NONE"),
                "zone_multiplier": zmatch.get("zone_multiplier", 1.0),
                "matched_zones": zmatch.get("matched_zones", []),
                "ares_recommendation": rec_label,
                "ares_cost": cost_str,
                "ares_badge": ares_badge,
                "ares_status": ares_info.get("ares_status", "PENDING"),
                "ares_benefit": ares_info.get("ares_benefit", 0.0),
                "ares_reason": ares_info.get(
                    "ares_reason",
                    "Calibrated change candidate awaiting verification.",
                ),
                "importance_weight": ares_info.get("importance_weight", 2.0),
            }
            if geo_bounds is not None:
                cand_entry["geo_bounds"] = geo_bounds
            dashboard_candidates.append(cand_entry)

        # Put sensitivity-zone alerts & ARES sorties first (RECAPTURE/STRONGER_MODEL/HUMAN_REVIEW -> DEFERRED -> CLEAR -> MAP_ONLY)
        action_rank = {
            "RECAPTURE (UAV FLIGHT)": 0,
            "STRONGER_MODEL (DEEP SIAMESE)": 1,
            "HUMAN_REVIEW (ANALYST)": 2,
            "DEFERRED (RESERVE LIMIT)": 3,
            "CLEAR (SUITABLE / NO FLIGHT)": 4,
            "NONE (CONFIRMED)": 4,
            "NONE (MAP VIEW ONLY)": 5,
        }
        dashboard_candidates.sort(
            key=lambda item: (
                0 if item.get("zone_alert") else 1,
                action_rank.get(item["ares_recommendation"], 6),
                -float(item["area_m2"]),
            )
        )

        pre_url = _encode_jpeg_data_url(img_pre, quality=92)
        post_url = _encode_jpeg_data_url(img_post, quality=92)
        heatmap_url = _encode_jpeg_data_url(heatmap_rgb, quality=90)
        mask_url = _encode_png_data_url(mask_rgb)
        clean_zone_name = zone_name.strip() or "Custom Upload Analysis"
        sensor_text = sensor_override or "Custom Upload"

        zone_obj = {
            "key": zone_key,
            "name": clean_zone_name,
            "description": f"{sensor_text} analyzed via {resolved_model_key} + ARES {ares_report.get('policy_id', policy_id)}",
            "home_coordinates": {
                "lat": round(float(home_lat), 4),
                "lon": round(float(home_lon), 4),
            },
            "pre_date": t1_label,
            "post_date": t2_label,
            "pre_img_url": pre_url,
            "post_img_url": post_url,
            "heatmap_url": heatmap_url,
            "mask_url": mask_url,
            "gsd_meters": round(effective_gsd, 3),
            "image_width": int(proc_w),
            "image_height": int(proc_h),
            "aoi_bbox": aoi_bbox,
            "sensor": (
                f"{sensor_text} | {result.get('execution_description', resolved_model_key)}"
            ),
            "total_candidates": len(dashboard_candidates),
            "candidates": dashboard_candidates,
            "mission_summary": ares_report,
            "ares_report": ares_report,
            "ares_ledger": ledger_records,
        }

        meta_obj = {
            "image_pair_id": pair_id,
            "original_pre_shape": [int(orig_w), int(orig_h)],
            "original_post_shape": [int(post_w), int(post_h)],
            "processed_shape": [int(proc_w), int(proc_h)],
            "resized_post_to_match_pre": resized_post,
            "effective_gsd_meters": round(effective_gsd, 4),
            "alignment_shift_px": [round(float(shift_dx), 3), round(float(shift_dy), 3)],
            "model_requested": model_choice,
            "model_resolved": resolved_model_key,
            "model_mode": result.get("model_mode", model_type),
            "execution_description": result.get("execution_description", ""),
            "candidate_count": len(dashboard_candidates),
            "changed_area_pct": round(
                100.0 * float(np.count_nonzero(mask_bool)) / float(proc_h * proc_w), 2
            ),
        }
        if routing_meta:
            meta_obj.update(routing_meta)
        if extra_meta:
            meta_obj.update(extra_meta)

        return {
            "status": "ok",
            "zone_key": zone_key,
            "zone": zone_obj,
            "candidates_raw": candidate_dicts,
            "ares_report": ares_report,
            "ledger": ledger_records,
            "meta": meta_obj,
        }


class OrbitraRequestHandler(SimpleHTTPRequestHandler):
    """Serves ORBITRA static workspace assets plus /api/health and /api/analyze."""

    # Buffered writes ensure large PNG/JSON payloads never truncate on Windows SocketIO
    wbufsize = 65536

    def __init__(
        self,
        *args: Any,
        directory: Optional[str] = None,
        analyzer: Optional[SatQueryUploadAnalyzer] = None,
        quiet: bool = False,
        **kwargs: Any,
    ):
        self.analyzer = analyzer
        self.quiet = quiet
        super().__init__(*args, directory=directory or str(REPO_ROOT), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        if not self.quiet:
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.close_connection = True
        view = memoryview(body)
        sent = 0
        chunk_size = 32768
        while sent < len(body):
            written = self.wfile.write(view[sent : sent + chunk_size])
            if written is None:
                break
            if written <= 0:
                raise BrokenPipeError("Socket write returned 0 bytes before completing response")
            sent += written
        self.wfile.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def copyfile(self, source: Any, outputfile: Any) -> None:
        """Stream static file chunks reliably and flush before socket teardown on Windows."""
        try:
            while True:
                buf = source.read(32768)
                if not buf:
                    break
                view = memoryview(buf)
                sent = 0
                while sent < len(buf):
                    written = outputfile.write(view[sent:])
                    if written is None:
                        sent = len(buf)
                        break
                    if written <= 0:
                        raise BrokenPipeError("Socket write returned 0 bytes")
                    sent += written
            outputfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header(
                "Location",
                "/SatQuery/exports/visualizations/orbitra_mission_dashboard.html",
            )
            self.end_headers()
            return

        if clean_path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return

        if clean_path == "/api/sensitivity_zones":
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            matcher = (
                self.analyzer.zone_matcher
                if self.analyzer is not None
                else SensitivityZoneMatcher.from_default_kanpur()
            )
            bbox_param = (qs.get("bbox") or [""])[0].strip()
            if bbox_param:
                try:
                    w, s, e, n = [float(x) for x in bbox_param.split(",")]
                    feats = matcher.zones_in_viewport(w, s, e, n)
                except Exception:
                    feats = []
            else:
                feats = matcher.zones_in_viewport(79.4, 25.9, 80.7, 27.1)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "type": "FeatureCollection",
                    "stats": matcher.get_stats(),
                    "features": feats,
                },
            )
            return

        if clean_path == "/api/health":
            info = (
                self.analyzer.get_available_models()
                if self.analyzer is not None
                else {"default_model": "baseline", "models": {}}
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "ORBITRA SatQuery + ARES Live Server",
                    **info,
                },
            )
            return

        super().do_GET()

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path not in ("/api/analyze", "/api/analyze_aoi"):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"status": "error", "error": f"Unknown endpoint: {clean_path}"},
            )
            return

        if self.analyzer is None:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"status": "error", "error": "Analyzer is not initialized"},
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "error": "Invalid Content-Length header"},
            )
            return

        if content_length <= 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "error": "Empty request body"},
            )
            return

        if content_length > MAX_JSON_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {
                    "status": "error",
                    "error": f"Payload exceeds {MAX_JSON_BODY_BYTES // (1024 * 1024)} MB limit",
                },
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "error": f"Malformed JSON payload: {exc}"},
            )
            return

        if not isinstance(payload, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"status": "error", "error": "JSON body must be an object"},
            )
            return

        try:
            if clean_path == "/api/analyze_aoi":
                analysis = self.analyzer.analyze_aoi(
                    bbox=payload.get("bbox"),
                    t1_date=str(payload.get("t1_date", "2020-12-16")),
                    t2_date=str(payload.get("t2_date", "2024-12-12")),
                    imagery_source=str(payload.get("imagery_source", "auto")),
                    max_cloud=float(payload.get("max_cloud", 20.0)),
                    zone_name=payload.get("zone_name", "Live Map AOI Analysis"),
                    model_choice=payload.get("model", "auto"),
                    threshold=float(payload.get("threshold", 0.42)),
                    min_pixel_area=int(payload.get("min_pixel_area", 12)),
                    tile_anchor_m=float(payload.get("tile_anchor_m", 500.0)),
                    policy_id=str(payload.get("policy", "B2")),
                    battery_wh=float(payload.get("battery_wh", 18.0)),
                    allow_human_review=bool(payload.get("allow_human_review", True)),
                )
            else:
                analysis = self.analyzer.analyze_pair(
                    pre_image_b64=payload.get("pre_image", ""),
                    post_image_b64=payload.get("post_image", ""),
                    zone_name=payload.get("zone_name", "Custom Upload Analysis"),
                    model_choice=payload.get("model", "auto"),
                    threshold=float(payload.get("threshold", 0.42)),
                    min_pixel_area=int(payload.get("min_pixel_area", 12)),
                    gsd_meters=float(payload.get("gsd_meters", 0.5)),
                    home_lat=float(payload.get("home_lat", 26.4470)),
                    home_lon=float(payload.get("home_lon", 80.1980)),
                    tile_anchor_m=float(payload.get("tile_anchor_m", 500.0)),
                    policy_id=str(payload.get("policy", "B2")),
                    battery_wh=float(payload.get("battery_wh", 18.0)),
                    allow_human_review=bool(payload.get("allow_human_review", True)),
                    t1_label=str(payload.get("t1_label", "Past (T1)")),
                    t2_label=str(payload.get("t2_label", "Present (T2)")),
                )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": str(exc)})
            return
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"status": "error", "error": f"Analysis failed: {exc}"},
            )
            return

        self._send_json(HTTPStatus.OK, analysis)


class OrbitraHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with higher listen backlog for concurrent dashboard loads."""

    request_queue_size = 64
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    analyzer: Optional[SatQueryUploadAnalyzer] = None,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Creates a configured OrbitraHTTPServer for ORBITRA Mission Control."""
    active_analyzer = analyzer or SatQueryUploadAnalyzer()
    handler_cls = partial(
        OrbitraRequestHandler,
        directory=str(REPO_ROOT),
        analyzer=active_analyzer,
        quiet=quiet,
    )
    return OrbitraHTTPServer((host, port), handler_cls)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Regenerates the dashboard if absent and starts the live ORBITRA web server."""
    dashboard_html = (
        SATQUERY_ROOT / "exports" / "visualizations" / "orbitra_mission_dashboard.html"
    )
    if not dashboard_html.exists():
        from satquery.data.dashboard_generator import MissionDashboardGenerator

        MissionDashboardGenerator().generate_html(str(dashboard_html))

    analyzer = SatQueryUploadAnalyzer()
    info = analyzer.get_available_models()
    server = create_server(host=host, port=port, analyzer=analyzer)
    bound_port = server.server_address[1]
    url = f"http://{host}:{bound_port}/SatQuery/exports/visualizations/orbitra_mission_dashboard.html"

    print("=" * 68)
    print("ORBITRA LIVE MISSION CONTROL SERVER")
    print("=" * 68)
    print(f"Dashboard URL : {url}")
    print(f"Health Check  : http://{host}:{bound_port}/api/health")
    print(f"Analyze API   : http://{host}:{bound_port}/api/analyze")
    print(f"Device        : {info['device']} (CUDA={info['cuda_available']})")
    print(f"Default Model : {info['default_model']}")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ORBITRA Live Server...")
    finally:
        server.server_close()
