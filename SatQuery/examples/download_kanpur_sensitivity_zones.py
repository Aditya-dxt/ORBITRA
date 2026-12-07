"""Download real, legal Kanpur sensitivity zones from Esri India Living Atlas (OSM India).

Fetches genuine mapped vector polygons for Kanpur (Kanpur Nagar & Kanpur Dehat)
from official Esri India ArcGIS MapServer services (OpenStreetMap India ODbL +
Indian LGD district boundaries):
  - OSM/LandUse/MapServer/0          (Military, Forest, Nature Reserve, Park, etc.)
  - OSM/Water/MapServer/0            (Rivers, Wetlands, Reservoirs, Lakes, Canals)
  - OSM/OSM_Natural_Feature/MapServer/0 (Protected woodlands, scrub/ecosensitive)
  - OSM/POI_Polygon/MapServer/0      (Government offices, Courts, Police, Prisons, Heritage)
  - OSM/Transport_Polygon/MapServer/0 (Aerodromes, Airfields, Helipads, Railway stations)

Saves an RFC 7946 GeoJSON dataset to:
    SatQuery/data/sensitivity_zones_kanpur.geojson

No synthetic or fabricated polygons are generated; every feature preserves its
real OSM ID, LGD district/subdistrict metadata, coordinates, and ODbL attribution.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request


SATQUERY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_PATH = SATQUERY_ROOT / "data" / "sensitivity_zones_kanpur.geojson"

ESRI_INDIA_OSM_BASE = "https://livingatlas.esri.in/server/rest/services/OSM"

# Services to query for Kanpur Nagar / Kanpur Dehat
ESRI_SERVICES = [
    (
        "LandUse",
        "OSM/LandUse",
        "UPPER(district) LIKE '%KANPUR%' AND UPPER(fclass) IN ('MILITARY','FOREST','NATURE RESERVE','PARK','CEMETERY','RECREATION GROUND','QUARRY')",
    ),
    (
        "Water",
        "OSM/Water",
        "UPPER(district) LIKE '%KANPUR%'",
    ),
    (
        "OSM_Natural_Feature",
        "OSM/OSM_Natural_Feature",
        "UPPER(district) LIKE '%KANPUR%'",
    ),
    (
        "POI_Polygon",
        "OSM/POI_Polygon",
        "UPPER(district) LIKE '%KANPUR%' AND UPPER(fclass) IN ('COURTHOUSE','POLICE','PRISON','TOWN HALL','PUBLIC BUILDING','GOVERNMENT','FIRE STATION','POST OFFICE','MONUMENT','MEMORIAL','CASTLE','FORT','RUINS','ZOO','PARK')",
    ),
    (
        "Transport_Polygon",
        "OSM/Transport_Polygon",
        "UPPER(district) LIKE '%KANPUR%'",
    ),
]


def _classify_esri_osm_feature(svc_name: str, props: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Map genuine Esri India OSM attributes to ORBITRA sensitivity zone categories.

    Returns None for ordinary unrestricted land classes (Residential, Commercial,
    Retail, Industrial, Farmland) so only genuine restricted / government /
    protected / ecological / transport-ROW zones are included.
    """
    fclass = str(props.get("fclass") or props.get("type") or "").strip().lower()
    fname = str(props.get("fname") or props.get("name") or "").strip()
    fname_lower = fname.lower()

    if fclass in {"military"} or any(
        kw in fname_lower for kw in ("cantonment", "ordnance", "military", "army", "defence", "defense", "air force", "drdo", "dmsrde")
    ):
        return {
            "zone_type": "defence_buffer",
            "zone_label": "Defence / Military Zone",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.5,
            "governing_authority": "Ministry of Defence / Kanpur Cantonment",
        }

    if fclass in {"airport", "airfield", "apron", "helipad", "aerodrome", "runway"} or (
        svc_name == "Transport_Polygon" and any(k in fname_lower for k in ("airport", "chakeri", "airbase"))
    ):
        return {
            "zone_type": "defence_buffer",
            "zone_label": "Aerodrome / Aviation Restricted Zone",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.5,
            "governing_authority": "AAI / IAF Chakeri Airbase",
        }

    if fclass in {"nature reserve", "nature_reserve", "protected_area", "wetland", "zoo"}:
        return {
            "zone_type": "protected_reserve",
            "zone_label": "Protected Reserve / Wetland Zone",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.0,
            "governing_authority": "MoEFCC / UP Forest & Wildlife",
        }

    if fclass in {"forest", "wood"}:
        return {
            "zone_type": "forest_ecosensitive",
            "zone_label": "Forest / Eco-Sensitive Woodland",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.0,
            "governing_authority": "UP Forest Department",
        }

    if svc_name == "Water" or fclass in {"water", "river", "riverbank", "reservoir", "lake", "pond", "canal", "basin"}:
        # Exclude tiny swimming pools / fountains; keep rivers, lakes, reservoirs, waterbodies
        if fclass in {"swimming_pool", "fountain"}:
            return None
        return {
            "zone_type": "river_floodplain",
            "zone_label": "River / Floodplain / Waterbody Buffer",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.0,
            "governing_authority": "UP Irrigation / Namami Gange / NGT Floodplain",
        }

    if fclass in {
        "courthouse",
        "police",
        "prison",
        "town_hall",
        "townhall",
        "public_building",
        "government",
        "fire_station",
        "post_office",
        "embassy",
        "community_centre",
    } or (
        svc_name == "POI_Polygon"
        and any(k in fname_lower for k in ("collectorate", "nigam", "kda", "tehsil", "secretariat", "government", "govt", "court", "police", "jail", "iit kanpur", "csa"))
    ):
        return {
            "zone_type": "government_land",
            "zone_label": "Government / Public Institutional Land",
            "restriction_level": "PROHIBITED",
            "importance_multiplier": 2.2,
            "governing_authority": "Government of India / Government of UP",
        }

    if fclass in {"railway_station", "railway", "railway_halt", "tram_stop"} or (
        svc_name == "Transport_Polygon" and "railway" in fclass
    ):
        return {
            "zone_type": "railway_row",
            "zone_label": "Railway Operational Land / ROW",
            "restriction_level": "RESTRICTED",
            "importance_multiplier": 1.8,
            "governing_authority": "Indian Railways (NCR / NER)",
        }

    if fclass in {"monument", "memorial", "castle", "fort", "ruins", "archaeological"}:
        return {
            "zone_type": "heritage_buffer",
            "zone_label": "Protected Heritage Monument",
            "restriction_level": "RESTRICTED",
            "importance_multiplier": 1.8,
            "governing_authority": "Archaeological Survey of India (ASI)",
        }

    if fclass in {"park", "cemetery", "graveyard", "recreation ground", "recreation_ground"}:
        # Public green spaces / municipal grounds protected against unauthorized construction
        return {
            "zone_type": "government_land",
            "zone_label": f"Public / Municipal {fclass.title()} Reserve",
            "restriction_level": "RESTRICTED",
            "importance_multiplier": 1.6,
            "governing_authority": "Kanpur Nagar Nigam / KDA",
        }

    return None


def _ring_bbox(pts: List[List[float]]) -> Tuple[float, float, float, float]:
    lons = [float(p[0]) for p in pts]
    lats = [float(p[1]) for p in pts]
    return (min(lons), min(lats), max(lons), max(lats))


def _geom_bbox(geom: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    pts: List[List[float]] = []
    if gtype == "Polygon" and coords:
        pts = coords[0]
    elif gtype == "MultiPolygon" and coords:
        for poly in coords:
            if poly and poly[0]:
                pts.extend(poly[0])
    if not pts:
        return None
    return _ring_bbox(pts)


def _fetch_esri_layer_kanpur(
    svc_short: str,
    svc_path: str,
    district_filter: str = "UPPER(district) LIKE '%KANPUR%'",
) -> List[Dict[str, Any]]:
    """Query an Esri India ArcGIS MapServer layer with automatic pagination."""
    all_features: List[Dict[str, Any]] = []
    offset = 0
    page_size = 1000
    base_url = f"https://livingatlas.esri.in/server/rest/services/{svc_path}/MapServer/0/query"

    while True:
        params = urllib.parse.urlencode({
            "where": district_filter,
            "outFields": "id,fclass,fname,district,subdistrict,state,country,lgd_districtcode",
            "outSR": "4326",
            "f": "geojson",
            "maxAllowableOffset": "0.00005",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        })
        url = f"{base_url}?{params}"
        print(f"Querying Esri India [{svc_short}] offset={offset}...", flush=True)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ORBITRA-SatQuery-SensitivityZones/1.0"},
        )
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if "error" in data:
            raise RuntimeError(f"ArcGIS error on {svc_path}: {data['error']}")

        feats = data.get("features") or []
        all_features.extend(feats)
        print(f"  -> fetched {len(feats)} features (total={len(all_features)})", flush=True)
        if len(feats) < page_size:
            break
        offset += page_size

    return all_features


def download_kanpur_zones(out_path: Path = DEFAULT_OUT_PATH) -> Dict[str, Any]:
    seen_keys = set()
    features: List[Dict[str, Any]] = []
    counts_by_type: Dict[str, int] = {}
    counts_by_district: Dict[str, int] = {}

    for svc_short, svc_path, where_sql in ESRI_SERVICES:
        try:
            raw_feats = _fetch_esri_layer_kanpur(svc_short, svc_path, district_filter=where_sql)
        except Exception as exc:
            print(f"  Warning: skipping {svc_path} due to error: {exc}", flush=True)
            continue

        for feat in raw_feats:
            geom = feat.get("geometry") or {}
            if geom.get("type") not in {"Polygon", "MultiPolygon"}:
                continue

            props = dict(feat.get("properties") or {})
            meta = _classify_esri_osm_feature(svc_short, props)
            if meta is None:
                continue

            osm_id = str(props.get("id") or feat.get("id") or props.get("objectid") or "")
            dedup_key = f"{svc_short}:{osm_id}:{meta['zone_type']}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            bbox = _geom_bbox(geom)
            if bbox is None:
                continue

            fclass = str(props.get("fclass") or "Unknown")
            fname = str(props.get("fname") or "").strip()
            district = str(props.get("district") or "Kanpur").strip()
            subdistrict = str(props.get("subdistrict") or "").strip()
            state = str(props.get("state") or "Uttar Pradesh").strip()

            display_name = fname if fname else f"{meta['zone_label']} ({fclass}, OSM #{osm_id})"
            zone_id = f"kanpur_{svc_short.lower()}_{osm_id}"

            out_feat = {
                "type": "Feature",
                "id": zone_id,
                "properties": {
                    "zone_id": zone_id,
                    "osm_id": osm_id,
                    "osm_ref": f"osm/{osm_id}",
                    "name": display_name,
                    "fclass": fclass,
                    "layer_source": svc_path,
                    "zone_type": meta["zone_type"],
                    "zone_label": meta["zone_label"],
                    "restriction_level": meta["restriction_level"],
                    "importance_multiplier": meta["importance_multiplier"],
                    "governing_authority": meta["governing_authority"],
                    "subdistrict": subdistrict,
                    "district": district,
                    "state": state,
                    "country": str(props.get("country") or "India"),
                    "lgd_district_code": props.get("lgd_districtcode"),
                    "source": "Esri India Living Atlas / OpenStreetMap (ODbL)",
                    "bbox_wgs84": [round(v, 7) for v in bbox],
                },
                "geometry": geom,
            }
            features.append(out_feat)
            zt = meta["zone_type"]
            counts_by_type[zt] = counts_by_type.get(zt, 0) + 1
            counts_by_district[district] = counts_by_district.get(district, 0) + 1

    geojson = {
        "type": "FeatureCollection",
        "name": "ORBITRA Kanpur Sensitivity Zones (Real Legal Esri India + OpenStreetMap ODbL)",
        "metadata": {
            "region": "Kanpur Nagar & Kanpur Dehat, Uttar Pradesh, India",
            "total_features": len(features),
            "counts_by_type": counts_by_type,
            "counts_by_district": counts_by_district,
            "data_authenticity": "REAL_LEGAL_OSM_ESRI_INDIA_NO_SYNTHETIC",
            "source_base": "https://livingatlas.esri.in/server/rest/services/OSM",
            "license": "Open Database License (ODbL) - © OpenStreetMap contributors & Esri India Living Atlas",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        },
        "features": features,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(features)} real Kanpur sensitivity polygons -> {out_path}", flush=True)
    for k, v in sorted(counts_by_type.items(), key=lambda kv: -kv[1]):
        print(f"  - {k}: {v}", flush=True)
    return geojson


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real Kanpur sensitivity zones from Esri India OSM Living Atlas")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    download_kanpur_zones(out_path=args.output)


if __name__ == "__main__":
    main()
