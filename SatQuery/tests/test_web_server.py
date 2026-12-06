"""Tests for the live SatQuery + ARES web server and custom T1/T2 upload analyzer."""

import base64
import io
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SATQUERY_ROOT.parent
if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))

from satquery.web_server import OrbitraRequestHandler, SatQueryUploadAnalyzer


def _make_png_data_url(img_rgb: np.ndarray) -> str:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _synthetic_t1_t2_pair(h: int = 256, w: int = 256):
    rng = np.random.default_rng(42)
    base = rng.integers(55, 85, size=(h, w, 3), dtype=np.uint8)
    base[110:145, :, :] = [95, 95, 100]
    t1 = base.copy()
    t2 = base.copy()
    # Inject clear multi-pixel structural/vehicle changes in T2
    t2[40:78, 50:92, :] = [235, 225, 210]
    t2[116:132, 160:188, :] = [220, 45, 45]
    return t1, t2


class _ChunkedRawWriter(io.RawIOBase):
    """Simulates a raw Windows SocketIO stream whose write() writes at most max_chunk bytes."""

    def __init__(self, max_chunk: int = 4096):
        super().__init__()
        self.max_chunk = max_chunk
        self._buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b):
        data = bytes(b)
        chunk = data[: self.max_chunk]
        self._buf.extend(chunk)
        return len(chunk)

    def captured_bytes(self) -> bytes:
        return bytes(self._buf)


class _FakeSocket:
    """In-memory socket adapter matching real socket.makefile() buffering semantics."""

    def __init__(self, raw_request: bytes, max_write_chunk: int = 4096):
        self._rfile = io.BytesIO(raw_request)
        self._raw_w = _ChunkedRawWriter(max_chunk=max_write_chunk)
        self._wstream = None

    def makefile(self, mode: str, buffering: int = -1, *args, **kwargs):
        if "r" in mode:
            return self._rfile
        if buffering == 0:
            self._wstream = self._raw_w
        else:
            self._wstream = io.BufferedWriter(self._raw_w, buffer_size=max(1024, buffering))
        return self._wstream

    def sendall(self, data: bytes) -> None:
        self._raw_w.write(data)

    def response_bytes(self) -> bytes:
        if self._wstream is not None and not self._wstream.closed:
            self._wstream.flush()
        return self._raw_w.captured_bytes()


class _DummyServer:
    server_name = "127.0.0.1"
    server_port = 8000


def _dispatch_http(
    analyzer: SatQueryUploadAnalyzer,
    method: str,
    path: str,
    body_obj=None,
):
    body_bytes = b""
    headers = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1:8000"]
    if body_obj is not None:
        body_bytes = json.dumps(body_obj).encode("utf-8")
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(body_bytes)}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body_bytes

    sock = _FakeSocket(raw_req)
    OrbitraRequestHandler(
        sock,
        ("127.0.0.1", 54321),
        _DummyServer(),
        directory=str(REPO_ROOT),
        analyzer=analyzer,
        quiet=True,
    )
    raw_resp = sock.response_bytes()
    head_bytes, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status_line = head_bytes.decode("utf-8", errors="replace").splitlines()[0]
    status_code = int(status_line.split()[1])
    return status_code, head_bytes.decode("utf-8", errors="replace"), resp_body


class TestOrbitraWebServer(unittest.TestCase):
    """Validates direct image-pair analysis and live HTTP request handling."""

    def test_analyzer_baseline_and_ares_integration(self):
        analyzer = SatQueryUploadAnalyzer(device="cpu")
        models = analyzer.get_available_models()
        self.assertIn("models", models)
        self.assertTrue(models["models"]["baseline"]["available"])

        t1, t2 = _synthetic_t1_t2_pair(256, 256)
        # Deliberately pass a resized T2 to verify shape harmonization
        t2_resized = cv2.resize(t2, (320, 240), interpolation=cv2.INTER_LINEAR)

        res = analyzer.analyze_pair(
            pre_image_b64=_make_png_data_url(t1),
            post_image_b64=_make_png_data_url(t2_resized),
            zone_name="UnitTest Yard",
            model_choice="baseline",
            threshold=0.25,
            min_pixel_area=12,
            gsd_meters=0.5,
            policy_id="B2",
            battery_wh=15.0,
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["zone_key"], "custom_upload")
        self.assertTrue(res["meta"]["resized_post_to_match_pre"])
        self.assertEqual(res["meta"]["processed_shape"], [256, 256])
        self.assertGreaterEqual(res["meta"]["candidate_count"], 1)

        zone = res["zone"]
        self.assertEqual(zone["name"], "UnitTest Yard")
        self.assertIn("lat", zone["home_coordinates"])
        for key in ("pre_img_url", "post_img_url", "heatmap_url", "mask_url"):
            self.assertTrue(zone[key].startswith("data:image/"))
        for cand in zone["candidates"]:
            self.assertIn("ares_recommendation", cand)
            self.assertIn("ares_cost", cand)
            self.assertIn("ares_badge", cand)
            self.assertIn("bbox_pixels", cand)
            self.assertIn("x_meters", cand["local_grid"])
            self.assertIn("center_lat", cand["coordinates"])
            self.assertIn("transit_distance_m", cand)
            self.assertIn("area_ha", cand)
            self.assertGreater(cand["area_m2"], 0.0)

        self.assertEqual(res["ares_report"]["policy_id"], "B2")
        self.assertTrue(res["ares_report"]["safe_return_completed"])
        ledger_actions = {rec["candidate_id"]: rec["selected_action"] for rec in res["ledger"]}
        for cand in zone["candidates"]:
            expected = ledger_actions.get(cand["candidate_id"])
            if expected and expected != "NONE":
                self.assertTrue(cand["ares_recommendation"].startswith(expected))
                self.assertNotEqual(cand["ares_cost"], "0 J (0.00 Wh)")

    def test_http_health_dashboard_and_analyze_roundtrip(self):
        analyzer = SatQueryUploadAnalyzer(device="cpu")

        # 1. GET / redirects to dashboard
        code, headers, _ = _dispatch_http(analyzer, "GET", "/")
        self.assertEqual(code, 302)
        self.assertIn("orbitra_mission_dashboard.html", headers)

        # 2. GET /api/health
        code, _, body = _dispatch_http(analyzer, "GET", "/api/health")
        self.assertEqual(code, 200)
        health = json.loads(body.decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertIn("default_model", health)

        # 3. GET dashboard HTML includes interactive upload UI and API endpoint
        code, _, html_body = _dispatch_http(
            analyzer,
            "GET",
            "/SatQuery/exports/visualizations/orbitra_mission_dashboard.html",
        )
        self.assertEqual(code, 200)
        html = html_body.decode("utf-8")
        self.assertIn("btn-open-upload", html)
        self.assertIn("upload-modal", html)
        self.assertIn("/api/analyze", html)

        # 4. POST /api/analyze roundtrip
        t1, t2 = _synthetic_t1_t2_pair(192, 192)
        payload = {
            "pre_image": _make_png_data_url(t1),
            "post_image": _make_png_data_url(t2),
            "zone_name": "HTTP Test Corridor",
            "model": "baseline",
            "threshold": 0.25,
            "min_pixel_area": 10,
            "policy": "B3",
            "battery_wh": 12.0,
            "gsd_meters": 0.4,
        }
        code, _, out_body = _dispatch_http(analyzer, "POST", "/api/analyze", payload)
        self.assertEqual(code, 200)
        out = json.loads(out_body.decode("utf-8"))
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["ares_report"]["policy_id"], "B3")
        self.assertGreaterEqual(len(out["zone"]["candidates"]), 1)

        # 5. Invalid payload returns HTTP 400 cleanly
        code, _, err_body = _dispatch_http(
            analyzer,
            "POST",
            "/api/analyze",
            {"pre_image": "", "post_image": ""},
        )
        self.assertEqual(code, 400)
        err = json.loads(err_body.decode("utf-8"))
        self.assertEqual(err["status"], "error")

    def test_two_stage_live_compute_routing(self):
        """Stage-1 baseline scan -> ARES routing -> selective Stage-2 Hybrid VHR on escalated crops."""
        analyzer = SatQueryUploadAnalyzer(device="cpu")
        models = analyzer.get_available_models()
        self.assertIn("two_stage_routing", models["models"])

        # 384x384 scene with one clear change box and uniform background
        t1, t2 = _synthetic_t1_t2_pair(384, 384)
        # B2 with low battery (1.5 Wh) forces flight-infeasible boxes to STRONGER_MODEL
        payload = {
            "pre_image": _make_png_data_url(t1),
            "post_image": _make_png_data_url(t2),
            "zone_name": "Two-Stage Routing Verification",
            "model": "two_stage_routing",
            "threshold": 0.35,
            "min_pixel_area": 10,
            "policy": "B2",
            "battery_wh": 1.5,
            "gsd_meters": 0.5,
        }
        code, _, out_body = _dispatch_http(analyzer, "POST", "/api/analyze", payload)
        self.assertEqual(code, 200)
        out = json.loads(out_body.decode("utf-8"))
        self.assertEqual(out["status"], "ok")
        meta = out["meta"]
        self.assertTrue(meta["two_stage_routing"])
        self.assertEqual(meta["model_resolved"], "two_stage_routing")
        self.assertGreaterEqual(meta["stage1_candidate_count"], 1)
        self.assertGreaterEqual(meta["stage2_escalated_count"], 1)
        self.assertLess(meta["compute_pixel_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
