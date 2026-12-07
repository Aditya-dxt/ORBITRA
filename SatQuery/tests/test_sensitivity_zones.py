"""Tests for real Kanpur sensitivity-zone spatial matching, filtering, and ARES triage."""

import json
from pathlib import Path
import sys
import unittest

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SATQUERY_ROOT.parent
if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))

from satquery.vision.sensitivity_zones import (
    DEFAULT_KANPUR_ZONES_PATH,
    SensitivityZoneMatcher,
    classify_change_view_group,
)
from satquery.web_server import OrbitraRequestHandler, SatQueryUploadAnalyzer


class TestSensitivityZones(unittest.TestCase):
    """Verifies real Kanpur GeoJSON loading, non-structural suppression, and ARES separation."""

    def test_real_kanpur_dataset_loaded(self):
        self.assertTrue(
            DEFAULT_KANPUR_ZONES_PATH.exists(),
            "Expected downloaded Kanpur GeoJSON at SatQuery/data/sensitivity_zones_kanpur.geojson",
        )
        matcher = SensitivityZoneMatcher.from_default_kanpur()
        stats = matcher.get_stats()
        self.assertGreater(stats["total_zones"], 100)
        self.assertEqual(stats["data_authenticity"], "REAL_LEGAL_OSM_ESRI_INDIA_NO_SYNTHETIC")
        self.assertTrue(matcher.region_covered(26.4470, 80.1980))
        self.assertFalse(matcher.region_covered(12.8500, 77.6600))  # Bengaluru outside Kanpur dataset

    def test_change_view_group_classification(self):
        self.assertEqual(classify_change_view_group("building"), "building")
        self.assertEqual(classify_change_view_group("new_construction"), "building")
        self.assertEqual(classify_change_view_group("vehicle"), "vehicle")
        self.assertEqual(classify_change_view_group("grass_vegetation"), "grass")
        self.assertEqual(classify_change_view_group("seasonal_vegetation"), "grass")

    def test_spatial_separation_inside_real_kanpur_zone_vs_clear(self):
        matcher = SensitivityZoneMatcher.from_default_kanpur()
        # Pick a genuine Kanpur defence_buffer polygon centroid dynamically from downloaded dataset
        defence_zone = next(
            z for z in matcher.zones if z["zone_type"] == "defence_buffer"
        )
        ring = (
            defence_zone["geometry"]["coordinates"][0]
            if defence_zone["geometry"]["type"] == "Polygon"
            else defence_zone["geometry"]["coordinates"][0][0]
        )
        # Compute interior vertex/midpoint inside the polygon bbox or average
        cx = sum(pt[0] for pt in ring) / len(ring)
        cy = sum(pt[1] for pt in ring) / len(ring)
        # Ensure we use a point verified inside that polygon
        if not matcher.match_candidate(
            {"predicted_change": "building", "region": {"coordinates": {"center_lat": cy, "center_lon": cx}}}
        )["spatial_in_zone"]:
            cx, cy = float(ring[0][0]), float(ring[0][1])

        bld_in = matcher.match_candidate({
            "predicted_change": "building",
            "region": {"coordinates": {"center_lat": cy, "center_lon": cx}},
        })
        self.assertTrue(bld_in["spatial_in_zone"])
        self.assertTrue(bld_in["zone_alert"])
        self.assertEqual(bld_in["legal_status"], "ILLEGAL_ZONE_ALERT")
        self.assertGreaterEqual(bld_in["zone_multiplier"], 2.0)

        # Vehicle and grass at the exact same sensitive coordinate must NOT trigger alerts!
        veh_in = matcher.match_candidate({
            "predicted_change": "vehicle",
            "region": {"coordinates": {"center_lat": cy, "center_lon": cx}},
        })
        grass_in = matcher.match_candidate({
            "predicted_change": "grass",
            "region": {"coordinates": {"center_lat": cy, "center_lon": cx}},
        })
        self.assertFalse(veh_in["zone_alert"])
        self.assertEqual(veh_in["legal_status"], "MAP_ONLY_NON_STRUCTURAL")
        self.assertFalse(grass_in["zone_alert"])
        self.assertEqual(grass_in["legal_status"], "MAP_ONLY_NON_STRUCTURAL")

        # Point in Kanpur Bhauti outside any restricted zone (check or pick clear point)
        clear_pt = matcher.match_candidate({
            "predicted_change": "building",
            "region": {"coordinates": {"center_lat": 26.4470, "center_lon": 80.1980}},
        })
        if not clear_pt["spatial_in_zone"]:
            self.assertFalse(clear_pt["zone_alert"])
            self.assertEqual(clear_pt["legal_status"], "CLEAR_SUITABLE_CONSTRUCTION")

    def test_api_sensitivity_zones_endpoint_and_ares_zero_energy_for_non_alerts(self):
        from tests.test_web_server import _dispatch_http

        analyzer = SatQueryUploadAnalyzer(device="cpu")
        code, _, body = _dispatch_http(
            analyzer,
            "GET",
            "/api/sensitivity_zones?bbox=80.10,26.35,80.45,26.55",
        )
        self.assertEqual(code, 200)
        fc = json.loads(body.decode("utf-8"))
        self.assertEqual(fc["status"], "ok")
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertGreater(len(fc["features"]), 10)

        # Verify ARES triage clears outside-zone buildings & suppresses vehicle/grass drone flights
        sample_candidates = [
            {
                "schema_version": "v1.0.0",
                "candidate_id": "cand_veh_only",
                "image_pair_id": "pair_test_kanpur",
                "timestamp": "2026-12-06T10:00:00Z",
                "predicted_change": "vehicle",
                "confidence": 0.65,
                "uncertainty": 0.93,
                "region": {
                    "crs": "local_meter_grid",
                    "local_grid": {"x_meters": 200.0, "y_meters": 200.0, "z_meters": 50.0},
                    "coordinates": {"center_lat": 26.4470, "center_lon": 80.1980, "altitude_m": 50.0},
                    "bbox_pixels": [10, 10, 30, 30],
                },
            },
            {
                "schema_version": "v1.0.0",
                "candidate_id": "cand_grass_only",
                "image_pair_id": "pair_test_kanpur",
                "timestamp": "2026-12-06T10:00:00Z",
                "predicted_change": "grass",
                "confidence": 0.62,
                "uncertainty": 0.95,
                "region": {
                    "crs": "local_meter_grid",
                    "local_grid": {"x_meters": 250.0, "y_meters": 250.0, "z_meters": 50.0},
                    "coordinates": {"center_lat": 26.4472, "center_lon": 80.1982, "altitude_m": 50.0},
                    "bbox_pixels": [40, 40, 70, 70],
                },
            },
        ]
        ares_map, report, _ = analyzer._run_ares_simulation(
            candidate_dicts=sample_candidates,
            policy_id="B2",
            battery_wh=18.0,
            allow_human_review=True,
            apply_sensitivity_triage=True,
        )
        self.assertEqual(ares_map["cand_veh_only"]["ares_recommendation_label"], "NONE (MAP VIEW ONLY)")
        self.assertEqual(ares_map["cand_veh_only"]["ares_energy_j"], 0.0)
        self.assertEqual(ares_map["cand_grass_only"]["ares_recommendation_label"], "NONE (MAP VIEW ONLY)")
        self.assertEqual(ares_map["cand_grass_only"]["ares_energy_j"], 0.0)
        self.assertEqual(report["sensitivity_summary"]["zone_alerts_count"], 0)
        self.assertEqual(report["sensitivity_summary"]["map_only_count"], 2)
        self.assertAlmostEqual(report["final_battery_wh"], 18.0, places=2)


if __name__ == "__main__":
    unittest.main()
