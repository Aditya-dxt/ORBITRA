"""Live AOI satellite imagery fetcher for interactive map selection.

Given a WGS84 bounding box [west, south, east, north] and T1/T2 target dates:
- Esri World Imagery Wayback mode queries the live Wayback release catalog
  (~2014-present), selects releases closest to T1 and T2, stitches Web Mercator
  sub-meter orthophoto tiles, and crops precisely to the selected AOI box.
- Sentinel-2 L2A mode queries Microsoft Planetary Computer STAC around T1 and T2
  under the user's max cloud-cover filter and downloads exact AOI-clipped RGB
  visual composites.
- Auto mode uses sharp Esri Wayback for focused areas and seamlessly falls back
  to Sentinel-2 L2A if an AOI is regional (> 8 km^2) or if Wayback tiles at that
  location were unchanged between the two release dates.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import cv2
import numpy as np
from PIL import Image


WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
)
PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_SAS_TOKEN_URL = (
    "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
)
PC_BBOX_TILE_URL = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"


def validate_bbox(bbox: List[float]) -> Tuple[float, float, float, float]:
    """Validates and normalizes [west, south, east, north] WGS84 bounds."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must be [west, south, east, north]")
    west, south, east, north = [float(x) for x in bbox]
    if west >= east or south >= north:
        raise ValueError(f"Invalid bbox ordering: {bbox}")
    if west < -180.0 or east > 180.0 or south < -85.0 or north > 85.0:
        raise ValueError(f"bbox coordinates out of valid Web Mercator range: {bbox}")
    return west, south, east, north


def validate_observation_dates(
    t1_str: str, t2_str: str, today: Optional[date] = None
) -> Tuple[date, date]:
    """Validates T1/T2 ISO dates, ensuring neither exceeds today and T1 <= T2."""
    if not t1_str or not t2_str:
        raise ValueError("Both T1 and T2 dates are required (YYYY-MM-DD).")
    t1_target = date.fromisoformat(str(t1_str).strip())
    t2_target = date.fromisoformat(str(t2_str).strip())
    ref_today = today or date.today()
    if t1_target > ref_today or t2_target > ref_today:
        raise ValueError(
            f"Future dates are not allowed (latest selectable date is {ref_today.isoformat()})."
        )
    if t1_target > t2_target:
        raise ValueError(
            f"Past date T1 ({t1_target.isoformat()}) cannot be after Present date T2 ({t2_target.isoformat()})."
        )
    return t1_target, t2_target


def compute_aoi_metrics(bbox: List[float]) -> Dict[str, float]:
    """Computes physical width, height, and area of a WGS84 bounding box."""
    west, south, east, north = validate_bbox(bbox)
    center_lat = (south + north) / 2.0
    center_lon = (west + east) / 2.0
    width_m = abs(east - west) * 111_320.0 * math.cos(math.radians(center_lat))
    height_m = abs(north - south) * 110_574.0
    area_km2 = (width_m * height_m) / 1_000_000.0
    return {
        "center_lat": center_lat,
        "center_lon": center_lon,
        "width_m": width_m,
        "height_m": height_m,
        "area_km2": area_km2,
    }


def latlon_to_tile_float(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[float, float]:
    """Converts WGS84 lat/lon to fractional Web Mercator tile indices (x, y)."""
    lat_clamped = max(-85.0511, min(85.0511, float(lat_deg)))
    lat_rad = math.radians(lat_clamped)
    n = 2.0 ** zoom
    tx = (float(lon_deg) + 180.0) / 360.0 * n
    ty = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return tx, ty


def parse_wayback_catalog(raw_catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extracts sorted release entries with parsed release dates from Wayback JSON."""
    releases: List[Dict[str, Any]] = []
    for release_id, entry in raw_catalog.items():
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("itemTitle", ""))
        item_url = str(entry.get("itemURL", ""))
        match = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        if not match or not item_url:
            continue
        try:
            rel_date = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        releases.append(
            {
                "release_id": str(release_id),
                "date": rel_date,
                "date_str": rel_date.isoformat(),
                "title": title,
                "url_template": item_url,
            }
        )
    releases.sort(key=lambda r: r["date"])
    return releases


def select_wayback_releases(
    releases: List[Dict[str, Any]],
    t1_target: date,
    t2_target: date,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Selects historical (T1) and current (T2) Wayback releases closest to target dates."""
    if not releases:
        raise ValueError("Wayback catalog contains no dated releases")

    def nearest(target: date, exclude_id: Optional[str] = None) -> Dict[str, Any]:
        pool = [r for r in releases if r["release_id"] != exclude_id] or releases
        return min(pool, key=lambda r: abs((r["date"] - target).days))

    rel_t1 = nearest(t1_target)
    rel_t2 = nearest(t2_target, exclude_id=rel_t1["release_id"] if t1_target != t2_target else None)
    if rel_t1["date"] > rel_t2["date"] and t1_target <= t2_target:
        rel_t1, rel_t2 = rel_t2, rel_t1
    return rel_t1, rel_t2


def choose_optimal_wayback_zoom(
    bbox: List[float], max_grid_tiles: int = 6, min_zoom: int = 11, max_zoom: int = 18
) -> int:
    """Finds the crispest zoom level whose AOI tile grid fits within max_grid_tiles."""
    west, south, east, north = validate_bbox(bbox)
    for z in range(max_zoom, min_zoom - 1, -1):
        tx0, ty0 = latlon_to_tile_float(north, west, z)
        tx1, ty1 = latlon_to_tile_float(south, east, z)
        cols = math.floor(tx1) - math.floor(tx0) + 1
        rows = math.floor(ty1) - math.floor(ty0) + 1
        if cols <= max_grid_tiles and rows <= max_grid_tiles:
            return z
    return min_zoom


class LiveMapImageryFetcher:
    """Fetches real bi-temporal satellite/orthophoto pairs for arbitrary map AOI boxes."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self._lock = threading.Lock()
        self._wayback_releases: Optional[List[Dict[str, Any]]] = None
        self._sas_token: Optional[str] = None
        self._sas_fetched_at: Optional[datetime] = None
        self._cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(__file__).resolve().parents[2] / "data" / ".cache"
        )

    def get_wayback_releases(self) -> List[Dict[str, Any]]:
        """Loads and caches Esri World Imagery Wayback releases (memory + 24h disk cache)."""
        with self._lock:
            if self._wayback_releases is not None:
                return self._wayback_releases

        disk_cache = self._cache_dir / "waybackconfig.json"
        raw: Optional[Dict[str, Any]] = None
        if disk_cache.exists():
            try:
                age_sec = time.time() - disk_cache.stat().st_mtime
                if age_sec < 86400:
                    raw = json.loads(disk_cache.read_text(encoding="utf-8"))
            except Exception:
                raw = None

        if raw is None:
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        WAYBACK_CONFIG_URL, headers={"User-Agent": "ORBITRA-SatQuery/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    try:
                        self._cache_dir.mkdir(parents=True, exist_ok=True)
                        disk_cache.write_text(json.dumps(raw), encoding="utf-8")
                    except Exception:
                        pass
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.0 * (attempt + 1))
            if raw is None:
                # Fall back to stale disk cache if available
                if disk_cache.exists():
                    raw = json.loads(disk_cache.read_text(encoding="utf-8"))
                else:
                    raise RuntimeError(f"Failed to load Esri Wayback catalog: {last_err}")

        parsed = parse_wayback_catalog(raw)
        with self._lock:
            self._wayback_releases = parsed
        return parsed

    def _get_pc_sas_token(self) -> str:
        """Fetches or refreshes Microsoft Planetary Computer read SAS token."""
        now = datetime.utcnow()
        with self._lock:
            if (
                self._sas_token
                and self._sas_fetched_at
                and (now - self._sas_fetched_at) < timedelta(minutes=25)
            ):
                return self._sas_token
        req = urllib.request.Request(
            PC_SAS_TOKEN_URL, headers={"User-Agent": "ORBITRA-SatQuery/1.0"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        token = str(data.get("token", ""))
        with self._lock:
            self._sas_token = token
            self._sas_fetched_at = now
        return token

    def _download_wayback_tile(
        self, url_template: str, z: int, row: int, col: int
    ) -> Tuple[Image.Image, bool]:
        url = (
            url_template.replace("{level}", str(z))
            .replace("{row}", str(row))
            .replace("{col}", str(col))
        )
        for attempt in range(3):
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "image/jpeg,image/png,image/*",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=18) as resp:
                    return Image.open(io.BytesIO(resp.read())).convert("RGB"), True
            except Exception:
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
        return Image.new("RGB", (256, 256), (128, 128, 128)), False

    def _fetch_wayback_crop(
        self, release: Dict[str, Any], bbox: List[float], zoom: int
    ) -> np.ndarray:
        """Stitches Wayback tiles covering bbox at zoom and crops cleanly to exact AOI."""
        west, south, east, north = validate_bbox(bbox)
        tx0, ty0 = latlon_to_tile_float(north, west, zoom)
        tx1, ty1 = latlon_to_tile_float(south, east, zoom)

        x_min, x_max = math.floor(tx0), math.floor(tx1)
        y_min, y_max = math.floor(ty0), math.floor(ty1)
        cols = x_max - x_min + 1
        rows = y_max - y_min + 1

        canvas = Image.new("RGB", (cols * 256, rows * 256))
        coords = [(r, c) for r in range(y_min, y_max + 1) for c in range(x_min, x_max + 1)]

        def fetch_one(rc: Tuple[int, int]) -> Tuple[int, int, Image.Image, bool]:
            r, c = rc
            img, ok = self._download_wayback_tile(release["url_template"], zoom, r, c)
            return r, c, img, ok

        ok_count = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for r, c, tile_img, ok in pool.map(fetch_one, coords):
                if ok:
                    ok_count += 1
                canvas.paste(tile_img, ((c - x_min) * 256, (r - y_min) * 256))

        if coords and ok_count < max(1, int(math.ceil(0.75 * len(coords)))):
            raise RuntimeError(
                f"Esri Wayback tile fetch failed ({ok_count}/{len(coords)} tiles loaded for {release['date_str']})"
            )

        px0 = max(0, int(round((tx0 - x_min) * 256)))
        py0 = max(0, int(round((ty0 - y_min) * 256)))
        px1 = min(cols * 256, max(px0 + 16, int(round((tx1 - x_min) * 256))))
        py1 = min(rows * 256, max(py0 + 16, int(round((ty1 - y_min) * 256))))

        cropped = np.array(canvas.crop((px0, py0, px1, py1)), dtype=np.uint8)
        return cropped

    def _normalize_output_pair(
        self, img_pre: np.ndarray, img_post: np.ndarray, aoi_metrics: Dict[str, float]
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Normalizes output pair dimensions cleanly to 256..1024 px and computes exact GSD."""
        h, w = img_pre.shape[:2]
        if img_post.shape[:2] != (h, w):
            img_post = cv2.resize(img_post, (w, h), interpolation=cv2.INTER_LINEAR)

        max_side = max(h, w)
        min_side = min(h, w)
        target_w, target_h = w, h
        if max_side > 1024:
            scale = 1024.0 / float(max_side)
            target_w = max(64, int(round(w * scale)))
            target_h = max(64, int(round(h * scale)))
        elif min_side < 256:
            scale = 256.0 / float(min_side)
            target_w = min(1024, int(round(w * scale)))
            target_h = min(1024, int(round(h * scale)))

        if (target_w, target_h) != (w, h):
            interp = cv2.INTER_AREA if target_w < w else cv2.INTER_CUBIC
            img_pre = cv2.resize(img_pre, (target_w, target_h), interpolation=interp)
            img_post = cv2.resize(img_post, (target_w, target_h), interpolation=interp)

        effective_gsd = max(0.05, aoi_metrics["width_m"] / float(img_pre.shape[1]))
        return img_pre, img_post, effective_gsd

    def fetch_wayback_pair(
        self, bbox: List[float], t1_str: str, t2_str: str
    ) -> Dict[str, Any]:
        """Fetches cropped Esri World Imagery Wayback pair matching T1 and T2 dates."""
        t1_target, t2_target = validate_observation_dates(t1_str, t2_str)
        aoi_metrics = compute_aoi_metrics(bbox)

        releases = self.get_wayback_releases()
        rel_t1, rel_t2 = select_wayback_releases(releases, t1_target, t2_target)
        zoom = choose_optimal_wayback_zoom(bbox, max_grid_tiles=8, max_zoom=18)

        img_pre = self._fetch_wayback_crop(rel_t1, bbox, zoom)
        img_post = self._fetch_wayback_crop(rel_t2, bbox, zoom)
        img_pre, img_post, gsd = self._normalize_output_pair(img_pre, img_post, aoi_metrics)

        mean_abs_diff = float(np.mean(np.abs(img_pre.astype(np.float32) - img_post.astype(np.float32))))
        identical_tiles = mean_abs_diff < 0.25

        return {
            "img_pre": img_pre,
            "img_post": img_post,
            "gsd_meters": gsd,
            "t1_actual_date": rel_t1["date_str"],
            "t2_actual_date": rel_t2["date_str"],
            "t1_scene_id": f"Wayback_{rel_t1['release_id']}",
            "t2_scene_id": f"Wayback_{rel_t2['release_id']}",
            "source_used": "esri_wayback",
            "source_label": f"Esri Wayback Sub-Meter (Zoom {zoom})",
            "identical_tiles": identical_tiles,
            "aoi_metrics": aoi_metrics,
        }

    def _query_pc_scene(
        self, bbox: List[float], target_date: date, max_cloud: float
    ) -> Optional[Dict[str, Any]]:
        """Queries Planetary Computer Sentinel-2 L2A around target_date under cloud filter."""
        for half_win in (45, 90, 150):
            start_dt = target_date - timedelta(days=half_win)
            end_dt = target_date + timedelta(days=half_win)
            payload = {
                "collections": ["sentinel-2-l2a"],
                "bbox": bbox,
                "datetime": f"{start_dt.isoformat()}T00:00:00Z/{end_dt.isoformat()}T23:59:59Z",
                "query": {"eo:cloud_cover": {"lte": float(max_cloud)}},
                "limit": 30,
            }
            req = urllib.request.Request(
                PC_STAC_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "ORBITRA-SatQuery/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                features = json.loads(resp.read().decode("utf-8")).get("features", [])
            if features:
                def score_item(it: Dict[str, Any]) -> Tuple[float, float]:
                    props = it.get("properties", {})
                    dt_str = str(props.get("datetime", ""))[:10]
                    try:
                        d_acq = date.fromisoformat(dt_str)
                        days_off = abs((d_acq - target_date).days)
                    except ValueError:
                        days_off = 999
                    cloud = float(props.get("eo:cloud_cover", 100.0))
                    return (days_off + cloud * 1.2, cloud)

                best = min(features, key=score_item)
                props = best.get("properties", {})
                return {
                    "id": best["id"],
                    "date_str": str(props.get("datetime", ""))[:10],
                    "cloud_cover": round(float(props.get("eo:cloud_cover", 0.0)), 2),
                }
        return None

    def _download_pc_bbox_png(
        self, scene_id: str, bbox: List[float], width: int, height: int
    ) -> np.ndarray:
        west, south, east, north = bbox
        token = self._get_pc_sas_token()
        url = (
            f"{PC_BBOX_TILE_URL}/{west},{south},{east},{north}.png"
            f"?collection=sentinel-2-l2a&item={scene_id}&assets=visual"
            f"&width={width}&height={height}&nodata=0&{token}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ORBITRA-SatQuery/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return np.array(Image.open(io.BytesIO(resp.read())).convert("RGB"), dtype=np.uint8)

    def fetch_sentinel2_pair(
        self,
        bbox: List[float],
        t1_str: str,
        t2_str: str,
        max_cloud: float = 20.0,
    ) -> Dict[str, Any]:
        """Queries and downloads AOI-clipped Sentinel-2 L2A visual pairs for T1 and T2."""
        t1_target, t2_target = validate_observation_dates(t1_str, t2_str)
        aoi_metrics = compute_aoi_metrics(bbox)

        s1 = self._query_pc_scene(bbox, t1_target, max_cloud=max_cloud)
        if s1 is None:
            raise ValueError(
                f"No Sentinel-2 L2A scene found near T1={t1_str} with <= {max_cloud}% cloud cover. Try raising Max Cloud Cover."
            )
        s2 = self._query_pc_scene(bbox, t2_target, max_cloud=max_cloud)
        if s2 is None:
            raise ValueError(
                f"No Sentinel-2 L2A scene found near T2={t2_str} with <= {max_cloud}% cloud cover. Try raising Max Cloud Cover."
            )

        aspect = aoi_metrics["width_m"] / max(1.0, aoi_metrics["height_m"])
        if aspect >= 1.0:
            out_w = 640
            out_h = max(256, min(640, int(round(640.0 / aspect))))
        else:
            out_h = 640
            out_w = max(256, min(640, int(round(640.0 * aspect))))

        img_pre = self._download_pc_bbox_png(s1["id"], bbox, out_w, out_h)
        img_post = self._download_pc_bbox_png(s2["id"], bbox, out_w, out_h)
        img_pre, img_post, gsd = self._normalize_output_pair(img_pre, img_post, aoi_metrics)

        return {
            "img_pre": img_pre,
            "img_post": img_post,
            "gsd_meters": gsd,
            "t1_actual_date": f"{s1['date_str']} ({s1['cloud_cover']}% cloud)",
            "t2_actual_date": f"{s2['date_str']} ({s2['cloud_cover']}% cloud)",
            "t1_scene_id": s1["id"],
            "t2_scene_id": s2["id"],
            "source_used": "sentinel2_l2a",
            "source_label": "ESA Sentinel-2 L2A (Planetary Computer AOI Clip)",
            "identical_tiles": False,
            "aoi_metrics": aoi_metrics,
        }

    def fetch_aoi_pair(
        self,
        bbox: List[float],
        t1_str: str,
        t2_str: str,
        source: str = "auto",
        max_cloud: float = 20.0,
    ) -> Dict[str, Any]:
        """Fetches real T1/T2 imagery for a selected map bounding box."""
        west, south, east, north = validate_bbox(bbox)
        validate_observation_dates(t1_str, t2_str)
        norm_bbox = [west, south, east, north]
        aoi_metrics = compute_aoi_metrics(norm_bbox)
        src = (source or "auto").strip().lower()

        if src == "sentinel2":
            res = self.fetch_sentinel2_pair(norm_bbox, t1_str, t2_str, max_cloud=max_cloud)
            res["warning"] = None
            return res

        if src == "wayback":
            res = self.fetch_wayback_pair(norm_bbox, t1_str, t2_str)
            res["warning"] = (
                "Esri Wayback served identical tiles for these two dates at this spot — try wider dates (e.g. 2018 vs 2025) or select Sentinel-2 L2A."
                if res["identical_tiles"]
                else None
            )
            return res

        # Auto mode: sharp Wayback for AOIs <= 20 km^2, Sentinel-2 for regional zones or unchanged Wayback releases
        if aoi_metrics["area_km2"] <= 20.0:
            try:
                wb = self.fetch_wayback_pair(norm_bbox, t1_str, t2_str)
                if not wb["identical_tiles"]:
                    wb["warning"] = None
                    return wb
                # No Wayback update between those two releases at this spot -> fall back to exact-date Sentinel-2
                s2 = self.fetch_sentinel2_pair(norm_bbox, t1_str, t2_str, max_cloud=max_cloud)
                s2["warning"] = (
                    f"Esri Wayback tiles were identical/unchanged between {wb['t1_actual_date']} and {wb['t2_actual_date']} at this location; switched to 10m/px Sentinel-2 L2A."
                )
                return s2
            except Exception as wb_exc:
                s2 = self.fetch_sentinel2_pair(norm_bbox, t1_str, t2_str, max_cloud=max_cloud)
                s2["warning"] = f"Esri Wayback request failed ({wb_exc}); fell back to 10m/px Sentinel-2 L2A."
                return s2

        s2 = self.fetch_sentinel2_pair(norm_bbox, t1_str, t2_str, max_cloud=max_cloud)
        s2["warning"] = (
            f"AOI area ({aoi_metrics['area_km2']:.1f} km²) exceeds 20 km² sub-meter limit; used 10m/px Sentinel-2 L2A. Draw a smaller box for 0.5–1m Wayback sharpness."
        )
        return s2
