"""Tests for live map AOI imagery fetcher and /api/analyze_aoi endpoint."""

from datetime import date
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SATQUERY_ROOT.parent
if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))

from satquery.data.live_map_fetcher import (
    LiveMapImageryFetcher,
    choose_optimal_wayback_zoom,
    compute_aoi_metrics,
    latlon_to_tile_float,
    parse_wayback_catalog,
    select_wayback_releases,
    validate_bbox,
)
from satquery.web_server import OrbitraRequestHandler, SatQueryUploadAnalyzer


class _DummyRawWriter(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self._buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b):
        data = bytes(b)
        self._buf.extend(data)
        return len(data)


class _DummySock:
    def __init__(self, raw_req: bytes):
        self._r = io.BytesIO(raw_req)
        self._raw_w = _DummyRawWriter()
        self._w = None

    def makefile(self, mode: str, buffering: int = -1, *args, **kwargs):
        if "r" in mode:
            return self._r
        self._w = io.BufferedWriter(self._raw_w, buffer_size=max(1024, buffering))
        return self._w

    def response_bytes(self) -> bytes:
        if self._w and not self._w.closed:
            self._w.flush()
        return bytes(self._raw_w._buf)


class _DummyServer:
    server_name = "127.0.0.1"
    server_port = 8000


class TestLiveMapFetcher(unittest.TestCase):
    """Validates Web Mercator math, Wayback catalog selection, and /api/analyze_aoi."""

    def test_bbox_validation_and_metrics(self):
        w, s, e, n = validate_bbox([80.19, 26.44, 80.20, 26.45])
        self.assertLess(w, e)
        self.assertLess(s, n)
        metrics = compute_aoi_metrics([80.19, 26.44, 80.20, 26.45])
        self.assertGreater(metrics["area_km2"], 0.5)
        self.assertAlmostEqual(metrics["center_lat"], 26.445, places=4)

        with self.assertRaises(ValueError):
            validate_bbox([80.20, 26.44, 80.19, 26.45])

    def test_wayback_catalog_parsing_and_release_selection(self):
        sample_catalog = {
            "29260": {
                "itemTitle": "World Imagery (Wayback 2020-12-16)",
                "itemURL": "https://wayback.maptiles.arcgis.com/.../29260/{level}/{row}/{col}",
            },
            "16453": {
                "itemTitle": "World Imagery (Wayback 2024-12-12)",
                "itemURL": "https://wayback.maptiles.arcgis.com/.../16453/{level}/{row}/{col}",
            },
            "31144": {
                "itemTitle": "World Imagery (Wayback 2014-06-11)",
                "itemURL": "https://wayback.maptiles.arcgis.com/.../31144/{level}/{row}/{col}",
            },
        }
        releases = parse_wayback_catalog(sample_catalog)
        self.assertEqual([r["release_id"] for r in releases], ["31144", "29260", "16453"])

        r1, r2 = select_wayback_releases(releases, date(2020, 11, 1), date(2024, 10, 1))
        self.assertEqual(r1["release_id"], "29260")
        self.assertEqual(r2["release_id"], "16453")

        z = choose_optimal_wayback_zoom([80.194, 26.444, 80.201, 26.451], max_grid_tiles=6)
        self.assertGreaterEqual(z, 15)
        self.assertLessEqual(z, 18)

        tx, ty = latlon_to_tile_float(26.4475, 80.1975, 18)
        self.assertGreater(tx, 100000)
        self.assertGreater(ty, 100000)

    def test_http_analyze_aoi_roundtrip_with_mocked_fetcher(self):
        analyzer = SatQueryUploadAnalyzer(device="cpu")
        rng = np.random.default_rng(11)
        t1 = rng.integers(60, 85, size=(256, 256, 3), dtype=np.uint8)
        t2 = t1.copy()
        t2[64:128, 80:144, :] = [235, 220, 205]

        fake_fetch = {
            "img_pre": t1,
            "img_post": t2,
            "gsd_meters": 0.65,
            "t1_actual_date": "2020-12-16",
            "t2_actual_date": "2024-12-12",
            "t1_scene_id": "Wayback_29260",
            "t2_scene_id": "Wayback_16453",
            "source_used": "esri_wayback",
            "source_label": "Esri Wayback Sub-Meter (Zoom 18)",
            "identical_tiles": False,
            "warning": None,
            "aoi_metrics": {
                "center_lat": 26.4475,
                "center_lon": 80.1975,
                "width_m": 166.4,
                "height_m": 166.4,
                "area_km2": 0.0277,
            },
        }

        payload = {
            "bbox": [80.1965, 26.4465, 80.1985, 26.4485],
            "t1_date": "2020-12-16",
            "t2_date": "2024-12-12",
            "imagery_source": "wayback",
            "model": "baseline",
            "threshold": 0.25,
            "min_pixel_area": 10,
            "policy": "B2",
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        raw_req = (
            f"POST /api/analyze_aoi HTTP/1.1\r\n"
            f"Host: 127.0.0.1:8000\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("utf-8") + body_bytes

        with patch.object(LiveMapImageryFetcher, "fetch_aoi_pair", return_value=fake_fetch):
            sock = _DummySock(raw_req)
            OrbitraRequestHandler(
                sock,
                ("127.0.0.1", 54322),
                _DummyServer(),
                directory=str(REPO_ROOT),
                analyzer=analyzer,
                quiet=True,
            )

        raw_resp = sock.response_bytes()
        head, _, body = raw_resp.partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"HTTP/1.0 200"))
        out = json.loads(body.decode("utf-8"))
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["zone_key"], "live_map_aoi")
        self.assertEqual(out["meta"]["source_used"], "esri_wayback")
        cands = out["zone"]["candidates"]
        self.assertGreaterEqual(len(cands), 1)
        self.assertIn("geo_bounds", cands[0])
        self.assertEqual(len(cands[0]["geo_bounds"]), 2)
        self.assertEqual(out["ares_report"]["policy_id"], "B2")

    def test_future_and_inverted_dates_rejected(self):
        """Future observation dates (> today) and inverted dates (T1 > T2) are blocked."""
        fetcher = LiveMapImageryFetcher()
        bbox = [80.190, 26.445, 80.200, 26.455]

        with self.assertRaisesRegex(ValueError, "Future dates are not allowed"):
            fetcher.fetch_aoi_pair(bbox, "2020-12-16", "2099-01-01")

        with self.assertRaisesRegex(ValueError, "cannot be after Present date"):
            fetcher.fetch_aoi_pair(bbox, "2024-06-01", "2020-01-01")

        analyzer = SatQueryUploadAnalyzer(device="cpu")
        body_bytes = json.dumps(
            {
                "bbox": bbox,
                "t1_date": "2020-12-16",
                "t2_date": "2099-01-01",
                "imagery_source": "auto",
                "model": "hybrid_enhanced",
                "policy": "B2",
            }
        ).encode("utf-8")
        raw_req = (
            f"POST /api/analyze_aoi HTTP/1.1\r\n"
            f"Host: 127.0.0.1:8000\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n\r\n"
        ).encode("utf-8") + body_bytes

        sock = _DummySock(raw_req)
        OrbitraRequestHandler(
            sock,
            ("127.0.0.1", 54323),
            _DummyServer(),
            directory=str(REPO_ROOT),
            analyzer=analyzer,
            quiet=True,
        )
        head, _, body = sock.response_bytes().partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"HTTP/1.0 400"))
        out = json.loads(body.decode("utf-8"))
        self.assertIn("Future dates are not allowed", out["error"])

        dash_path = REPO_ROOT / "SatQuery" / "exports" / "visualizations" / "orbitra_mission_dashboard.html"
        self.assertIn("syncMapDateBounds", dash_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
