"""Spatial Sensitivity Zone matching & legal/illegal change triage for ORBITRA.

Loads real GeoJSON sensitivity zone polygons (starting with OpenStreetMap ODbL
Kanpur boundaries in ``SatQuery/data/sensitivity_zones_kanpur.geojson``) and
matches SatQuery georeferenced detections against restricted/government lands.

Rules enforced per ORBITRA mission specification:
1. Only genuine loaded GeoJSON polygons are used (no synthetic zone fallback).
2. Vehicles and grass/vegetation changes are preserved for map display and UI
   filtering, and NEVER trigger sensitivity-zone alerts.
3. Structural/building/construction changes falling inside PROHIBITED or
   RESTRICTED zones trigger sensitivity-zone alerts with elevated importance.
4. Structural/building changes outside all sensitivity zones are marked
   ``CLEAR_SUITABLE_CONSTRUCTION`` so ARES skips UAV flight and saves battery.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SATQUERY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KANPUR_ZONES_PATH = SATQUERY_ROOT / "data" / "sensitivity_zones_kanpur.geojson"

_VEHICLE_KEYWORDS = ("vehicle", "car", "truck", "transport", "fleet", "bus", "van")
_GRASS_KEYWORDS = (
    "grass",
    "vegetation",
    "seasonal",
    "tree",
    "crop",
    "foliage",
    "greenery",
    "flora",
    "land",
    "other",
    "soil",
    "field",
)
_BUILDING_KEYWORDS = (
    "building",
    "construct",
    "structure",
    "encroach",
    "shed",
    "warehouse",
    "factory",
    "infra",
    "road",
    "concrete",
    "roof",
    "wall",
    "excavat",
    "foundation",
    "urban",
)


def classify_change_view_group(predicted_change: Optional[str]) -> str:
    """Normalize a candidate's predicted_change into 'building', 'vehicle', or 'grass'."""
    text = str(predicted_change or "").strip().lower()
    if any(k in text for k in _VEHICLE_KEYWORDS):
        return "vehicle"
    if any(k in text for k in _BUILDING_KEYWORDS):
        return "building"
    if any(k in text for k in _GRASS_KEYWORDS):
        return "grass"
    return "building" if "change" in text else "grass"


def _point_in_ring(lon: float, lat: float, ring: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon check in WGS-84 (lon, lat)."""
    n = len(ring)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) if (yj - yi) != 0.0 else 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _point_in_polygon(lon: float, lat: float, coords: List[List[List[float]]]) -> bool:
    """Checks outer ring inclusion and outer-ring holes."""
    if not coords:
        return False
    if not _point_in_ring(lon, lat, coords[0]):
        return False
    for hole in coords[1:]:
        if _point_in_ring(lon, lat, hole):
            return False
    return True


def _point_in_geometry(lon: float, lat: float, geometry: Dict[str, Any]) -> bool:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates") or []
    if gtype == "Polygon":
        return _point_in_polygon(lon, lat, coords)
    if gtype == "MultiPolygon":
        return any(_point_in_polygon(lon, lat, poly) for poly in coords)
    return False


def _geometry_bbox(geometry: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates") or []
    pts: List[List[float]] = []
    if gtype == "Polygon" and coords:
        pts = coords[0]
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            if poly and poly[0]:
                pts.extend(poly[0])
    if not pts:
        return None
    lons = [float(p[0]) for p in pts]
    lats = [float(p[1]) for p in pts]
    return (min(lons), min(lats), max(lons), max(lats))


def _bbox_overlaps(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


class SensitivityZoneMatcher:
    """Loads real GeoJSON sensitivity zones and evaluates spatial zone intersection."""

    def __init__(self, geojson_data: Optional[Dict[str, Any]] = None, source_path: Optional[Path] = None):
        self.source_path = Path(source_path) if source_path else None
        self.metadata: Dict[str, Any] = {}
        self.zones: List[Dict[str, Any]] = []
        if geojson_data is not None:
            self._load_geojson_dict(geojson_data)
        elif self.source_path is not None and self.source_path.exists():
            with open(self.source_path, "r", encoding="utf-8") as f:
                self._load_geojson_dict(json.load(f))

    @classmethod
    def from_default_kanpur(cls) -> "SensitivityZoneMatcher":
        if DEFAULT_KANPUR_ZONES_PATH.exists():
            return cls(source_path=DEFAULT_KANPUR_ZONES_PATH)
        return cls(geojson_data={"type": "FeatureCollection", "metadata": {}, "features": []})

    def _load_geojson_dict(self, data: Dict[str, Any]) -> None:
        self.metadata = dict(data.get("metadata") or {})
        self.zones = []
        min_lon, min_lat = 180.0, 90.0
        max_lon, max_lat = -180.0, -90.0
        for idx, feat in enumerate(data.get("features") or []):
            geom = feat.get("geometry") or {}
            if geom.get("type") not in {"Polygon", "MultiPolygon"}:
                continue
            props = dict(feat.get("properties") or {})
            bbox_raw = props.get("bbox_wgs84")
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
                bbox = (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
            else:
                bbox = _geometry_bbox(geom)
            if bbox is None:
                continue

            min_lon = min(min_lon, bbox[0])
            min_lat = min(min_lat, bbox[1])
            max_lon = max(max_lon, bbox[2])
            max_lat = max(max_lat, bbox[3])

            ztype = str(props.get("zone_type") or "government_land").strip().lower()
            mult = float(props.get("importance_multiplier") or 2.0)
            rlevel = str(props.get("restriction_level") or "PROHIBITED").strip().upper()
            self.zones.append({
                "zone_id": str(props.get("zone_id") or feat.get("id") or f"zone_{idx:04d}"),
                "name": str(props.get("name") or f"Zone {idx + 1}"),
                "zone_type": ztype,
                "zone_label": str(props.get("zone_label") or ztype.replace("_", " ").title()),
                "restriction_level": rlevel,
                "importance_multiplier": mult,
                "governing_authority": str(props.get("governing_authority") or "Government Authority"),
                "source": str(props.get("source") or self.metadata.get("license") or "GeoJSON"),
                "osm_ref": props.get("osm_ref"),
                "bbox": bbox,
                "geometry": geom,
            })
        self.coverage_bbox = (
            (min_lon, min_lat, max_lon, max_lat) if self.zones else None
        )

    def region_covered(self, lat: float, lon: float, margin_deg: float = 0.08) -> bool:
        """True if coordinates fall inside the active GeoJSON dataset coverage region."""
        if self.coverage_bbox is None:
            return False
        min_lon, min_lat, max_lon, max_lat = self.coverage_bbox
        return (
            (min_lon - margin_deg) <= float(lon) <= (max_lon + margin_deg)
            and (min_lat - margin_deg) <= float(lat) <= (max_lat + margin_deg)
        )

    def get_stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for z in self.zones:
            counts[z["zone_type"]] = counts.get(z["zone_type"], 0) + 1
        return {
            "total_zones": len(self.zones),
            "counts_by_type": counts,
            "region": self.metadata.get("region", "Custom GeoJSON"),
            "license": self.metadata.get("license", "OpenStreetMap (ODbL)"),
            "data_authenticity": self.metadata.get("data_authenticity", "GEOJSON"),
            "coverage_bbox": list(self.coverage_bbox) if self.coverage_bbox else None,
        }

    def zones_in_viewport(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        limit: int = 350,
    ) -> List[Dict[str, Any]]:
        """Return lightweight GeoJSON-ready features intersecting a WGS-84 viewport."""
        qbox = (min_lon, min_lat, max_lon, max_lat)
        hits: List[Dict[str, Any]] = []
        for z in self.zones:
            if not _bbox_overlaps(z["bbox"], qbox):
                continue
            hits.append({
                "type": "Feature",
                "properties": {
                    "zone_id": z["zone_id"],
                    "name": z["name"],
                    "zone_type": z["zone_type"],
                    "zone_label": z["zone_label"],
                    "restriction_level": z["restriction_level"],
                    "importance_multiplier": z["importance_multiplier"],
                    "governing_authority": z["governing_authority"],
                    "source": z["source"],
                },
                "geometry": z["geometry"],
            })
            if len(hits) >= limit:
                break
        return hits

    @staticmethod
    def _candidate_sample_points(
        center_lat: float,
        center_lon: float,
        georeferencer: Optional[Any] = None,
        bbox_pixels: Optional[List[int]] = None,
        geo_bounds: Optional[List[List[float]]] = None,
    ) -> List[Tuple[float, float]]:
        """Generate (lon, lat) sample points covering centroid + box corners."""
        pts: List[Tuple[float, float]] = [(float(center_lon), float(center_lat))]
        if geo_bounds and len(geo_bounds) == 2:
            lat_min, lon_min = float(geo_bounds[0][0]), float(geo_bounds[0][1])
            lat_max, lon_max = float(geo_bounds[1][0]), float(geo_bounds[1][1])
            pts.extend([
                (lon_min, lat_min),
                (lon_max, lat_min),
                (lon_max, lat_max),
                (lon_min, lat_max),
            ])
        elif georeferencer is not None and bbox_pixels and len(bbox_pixels) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox_pixels]
            for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                gx, gy, _ = georeferencer.pixel_to_local_grid(px, py)
                lat, lon, _ = georeferencer.local_grid_to_geodetic(gx, gy)
                pts.append((float(lon), float(lat)))
        return pts

    def match_candidate(
        self,
        candidate: Dict[str, Any],
        georeferencer: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Spatially match one candidate against sensitivity zones and classify legal triage."""
        region = candidate.get("region") or {}
        coords = region.get("coordinates") or candidate.get("coordinates") or {}
        lat = coords.get("center_lat")
        lon = coords.get("center_lon")
        bbox_px = region.get("bbox_pixels") or candidate.get("bbox_pixels")
        geo_bounds = candidate.get("geo_bounds")
        predicted_change = candidate.get("predicted_change", "")
        change_view_group = classify_change_view_group(predicted_change)

        if lat is None or lon is None:
            return {
                "change_view_group": change_view_group,
                "dataset_covered": False,
                "spatial_in_zone": False,
                "zone_alert": False,
                "matched_zones": [],
                "primary_zone_id": "clear_unrestricted",
                "primary_zone_type": "clear_unrestricted",
                "primary_zone_name": None,
                "restriction_level": "NONE",
                "zone_multiplier": 1.0,
                "legal_status": (
                    "MAP_ONLY_NON_STRUCTURAL" if change_view_group in {"vehicle", "grass"} else "OUTSIDE_DATASET_COVERAGE"
                ),
            }

        covered = self.region_covered(float(lat), float(lon))
        sample_pts = self._candidate_sample_points(
            center_lat=float(lat),
            center_lon=float(lon),
            georeferencer=georeferencer,
            bbox_pixels=bbox_px,
            geo_bounds=geo_bounds,
        )
        slons = [p[0] for p in sample_pts]
        slats = [p[1] for p in sample_pts]
        cbox = (min(slons), min(slats), max(slons), max(slats))

        matched: List[Dict[str, Any]] = []
        for z in self.zones:
            if not _bbox_overlaps(z["bbox"], cbox):
                continue
            if any(_point_in_geometry(plon, plat, z["geometry"]) for plon, plat in sample_pts):
                matched.append({
                    "zone_id": z["zone_id"],
                    "name": z["name"],
                    "zone_type": z["zone_type"],
                    "zone_label": z["zone_label"],
                    "restriction_level": z["restriction_level"],
                    "importance_multiplier": z["importance_multiplier"],
                    "governing_authority": z["governing_authority"],
                    "osm_ref": z["osm_ref"],
                })

        # Rank matched zones by importance_multiplier descending
        matched.sort(key=lambda m: float(m["importance_multiplier"]), reverse=True)
        spatial_in_zone = len(matched) > 0
        is_structural = change_view_group == "building"

        if not is_structural:
            # Vehicles & Grass/Vegetation are shown on map & filterable, NEVER sensitivity alerts
            primary = matched[0] if spatial_in_zone else None
            return {
                "change_view_group": change_view_group,
                "dataset_covered": covered,
                "spatial_in_zone": spatial_in_zone,
                "zone_alert": False,
                "matched_zones": matched,
                "primary_zone_id": primary["zone_type"] if primary else "clear_unrestricted",
                "primary_zone_type": primary["zone_type"] if primary else "clear_unrestricted",
                "primary_zone_name": primary["name"] if primary else None,
                "restriction_level": primary["restriction_level"] if primary else "NONE",
                "zone_multiplier": 1.0,
                "legal_status": "MAP_ONLY_NON_STRUCTURAL",
            }

        if spatial_in_zone:
            primary = matched[0]
            rlevel = str(primary["restriction_level"]).upper()
            legal_status = "ILLEGAL_ZONE_ALERT" if rlevel == "PROHIBITED" else "RESTRICTED_ZONE_ALERT"
            return {
                "change_view_group": change_view_group,
                "dataset_covered": True,
                "spatial_in_zone": True,
                "zone_alert": True,
                "matched_zones": matched,
                "primary_zone_id": primary["zone_type"],
                "primary_zone_type": primary["zone_type"],
                "primary_zone_name": primary["name"],
                "restriction_level": rlevel,
                "zone_multiplier": float(primary["importance_multiplier"]),
                "legal_status": legal_status,
            }

        return {
            "change_view_group": change_view_group,
            "dataset_covered": covered,
            "spatial_in_zone": False,
            "zone_alert": False,
            "matched_zones": [],
            "primary_zone_id": "clear_unrestricted",
            "primary_zone_type": "clear_unrestricted",
            "primary_zone_name": None,
            "restriction_level": "NONE",
            "zone_multiplier": 0.4 if covered else 1.0,
            "legal_status": "CLEAR_SUITABLE_CONSTRUCTION" if covered else "OUTSIDE_DATASET_COVERAGE",
        }
