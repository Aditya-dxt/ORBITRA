"""Interactive Web Dashboard Generator for ORBITRA SatQuery.

Compiles a standalone, browser-executable mission operations dashboard
linking Sentinel-2 satellite imagery, change heatmaps, candidate bounding boxes,
calibration diagnostics, and downstream ARES energy decisions.
"""

import json
import math
import os
from typing import Dict, List, Optional, Any

from .india_satellite_data import INDIAN_MISSION_ZONES
from ..vision.sensitivity_zones import SensitivityZoneMatcher


class MissionDashboardGenerator:
    """Generates the interactive single-page mission operations dashboard."""

    def __init__(self, repo_root: Optional[str] = None):
        if repo_root is None:
            self.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        else:
            self.repo_root = repo_root

        self.satquery_root = os.path.join(self.repo_root, "SatQuery")
        self.exports_root = os.path.join(self.satquery_root, "exports")
        self.vis_root = os.path.join(self.exports_root, "visualizations")
        self.data_root = os.path.join(self.satquery_root, "data")

    def build_dashboard_data(self) -> Dict[str, Any]:
        """Aggregate data for all 4 Indian corridors into a single JSON bundle for the frontend."""
        zones_data = {}
        zone_matcher = SensitivityZoneMatcher.from_default_kanpur()

        for z_key, z_info in INDIAN_MISSION_ZONES.items():
            meta_path = os.path.join(self.data_root, "india_scenes", f"{z_key}_meta.json")
            metadata = {}
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)

            cands_path = os.path.join(self.exports_root, f"candidates_{z_key}.json")
            candidates = []
            if os.path.exists(cands_path):
                with open(cands_path, "r", encoding="utf-8") as f:
                    raw_cands = json.load(f)
                    for c in raw_cands:
                        bx = c["region"]["bbox_pixels"]
                        px_area = (bx[2] - bx[0]) * (bx[3] - bx[1])
                        m2_area = px_area * 100.0  # GSD = 10m -> 100 m^2/px
                        lg = c["region"]["local_grid"]
                        dist_m = math.sqrt(lg["x_meters"]**2 + lg["y_meters"]**2)

                        p = c["confidence"]
                        p_c = max(1e-6, min(1.0 - 1e-6, p))
                        h_p = - (p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))

                        u = c["uncertainty"]
                        if u < 0.60:
                            ares_act = "NONE (CONFIRMED)"
                            act_cost = "0 J (0.00 Wh)"
                            act_badge = "badge-success"
                        elif u > 0.95 and dist_m < 2500.0:
                            ares_act = "RECAPTURE (UAV FLIGHT)"
                            act_cost = f"{int(dist_m * 22.5 + 450):,} J ({((dist_m * 22.5 + 450)/3600):.2f} Wh)"
                            act_badge = "badge-danger"
                        elif u >= 0.70:
                            ares_act = "STRONGER_MODEL (DEEP SIAMESE)"
                            act_cost = "1,450 J (0.40 Wh)"
                            act_badge = "badge-warning"
                        else:
                            ares_act = "HUMAN_REVIEW (ANALYST)"
                            act_cost = "150 J (0.04 Wh)"
                            act_badge = "badge-info"

                        zmatch = zone_matcher.match_candidate(c)
                        candidates.append({
                            "candidate_id": c["candidate_id"],
                            "confidence": round(p, 4),
                            "uncertainty": round(u, 4),
                            "shannon_entropy": round(h_p, 4),
                            "bbox_pixels": bx,
                            "pixel_area": px_area,
                            "area_m2": m2_area,
                            "area_ha": round(m2_area / 10000.0, 3),
                            "local_grid": lg,
                            "transit_distance_m": round(dist_m, 1),
                            "coordinates": c["region"].get("coordinates", {}),
                            "predicted_change": c.get("predicted_change", "building"),
                            "change_view_group": zmatch.get("change_view_group", "building"),
                            "spatial_in_zone": bool(zmatch.get("spatial_in_zone", False)),
                            "zone_alert": bool(zmatch.get("zone_alert", False)),
                            "legal_status": zmatch.get("legal_status", "OUTSIDE_DATASET_COVERAGE"),
                            "primary_zone_type": zmatch.get("primary_zone_type", "clear_unrestricted"),
                            "primary_zone_name": zmatch.get("primary_zone_name"),
                            "restriction_level": zmatch.get("restriction_level", "NONE"),
                            "zone_multiplier": zmatch.get("zone_multiplier", 1.0),
                            "timestamp": c.get("timestamp", "N/A"),
                            "ares_recommendation": ares_act,
                            "ares_cost": act_cost,
                            "ares_badge": act_badge,
                        })

            report_path = os.path.join(self.exports_root, f"mission_report_{z_key}.json")
            mission_summary = {}
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    m_data = json.load(f)
                    mission_summary = m_data.get("mission_summary", {})

            zones_data[z_key] = {
                "key": z_key,
                "name": z_info["name"],
                "description": z_info["description"],
                "home_coordinates": {"lat": z_info["home_lat"], "lon": z_info["home_lon"]},
                "bbox": z_info["bbox"],
                "pre_date": metadata.get("pre_datetime", "2021-12-01")[:10],
                "post_date": metadata.get("post_datetime", "2023-12-24")[:10],
                "pre_scene_id": metadata.get("pre_scene_id", "ESA Sentinel-2 L2A"),
                "post_scene_id": metadata.get("post_scene_id", "ESA Sentinel-2 L2A"),
                "pre_img_url": f"../../data/india_scenes/{z_key}_pre_real.png",
                "post_img_url": f"../../data/india_scenes/{z_key}_post_real.png",
                "heatmap_url": f"{z_key}_heatmap.png",
                "mask_url": f"{z_key}_mask.png",
                "total_candidates": len(candidates),
                "candidates": candidates,
                "mission_summary": mission_summary,
            }

        return {
            "app_title": "ORBITRA Mission Operations Dashboard",
            "version": "1.0.0",
            "ece_metric": 0.0557,
            "brier_metric": 0.1767,
            "zones": zones_data,
        }

    def generate_html(self, output_path: Optional[str] = None) -> str:
        """Compile and write the standalone interactive dashboard HTML file."""
        target_path = output_path or os.path.join(self.vis_root, "orbitra_mission_dashboard.html")
        data_bundle = self.build_dashboard_data()
        json_blob = json.dumps(data_bundle, indent=2)

        template_path = os.path.join(os.path.dirname(__file__), "dashboard_template.html")
        if os.path.exists(template_path):
            with open(template_path, "r", encoding="utf-8") as f:
                template_html = f.read()
        else:
            template_html = self._get_fallback_template()

        html_content = template_html.replace("__ORBITRA_DATA_JSON__", json_blob)

        with open(target_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return target_path

    @staticmethod
    def _get_fallback_template() -> str:
        return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ORBITRA: Mission Operations & Vision Dashboard</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    :root {
      --bg-dark: #060b16;
      --bg-elevated: #0c1324;
      --card-bg: rgba(15, 23, 42, 0.88);
      --card-solid: #0f172a;
      --card-border: rgba(56, 189, 248, 0.16);
      --border-subtle: rgba(148, 163, 184, 0.14);
      --accent-blue: #38bdf8;
      --accent-cyan: #0ea5e9;
      --accent-emerald: #34d399;
      --accent-amber: #fbbf24;
      --accent-rose: #f43f5e;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    *::-webkit-scrollbar { width: 6px; height: 6px; }
    *::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.5); }
    *::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 999px; }
    *::-webkit-scrollbar-thumb:hover { background: rgba(56, 189, 248, 0.45); }

    body {
      background:
        radial-gradient(circle at 12% 0%, rgba(14, 165, 233, 0.12), transparent 36%),
        radial-gradient(circle at 88% 8%, rgba(16, 185, 129, 0.08), transparent 34%),
        var(--bg-dark);
      color: var(--text-main);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      font-variant-numeric: tabular-nums;
    }

    header.app-header {
      background: rgba(8, 14, 28, 0.90);
      backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border-subtle);
      padding: 10px 22px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      position: sticky;
      top: 0;
      z-index: 100;
    }
    .brand { display: flex; align-items: center; gap: 11px; }
    .brand-icon {
      background: linear-gradient(135deg, #0284c7, #38bdf8);
      width: 36px; height: 36px; border-radius: 9px;
      display: flex; align-items: center; justify-content: center;
      font-size: 17px; color: white;
      box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
    }
    .app-nav {
      display: flex;
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid var(--border-subtle);
      border-radius: 10px;
      padding: 3px;
      gap: 4px;
      flex-wrap: wrap;
    }
    .app-nav-tab {
      background: transparent;
      color: var(--text-muted);
      border: 1px solid transparent;
      border-radius: 7px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.18s ease;
    }
    .app-nav-tab:hover { color: var(--text-main); background: rgba(56, 189, 248, 0.08); }
    .app-nav-tab.active {
      background: linear-gradient(135deg, #0284c7, #0ea5e9);
      color: #ffffff;
      box-shadow: 0 2px 10px rgba(14, 165, 233, 0.38);
    }

    .app-page { display: none; flex: 1; max-width: 1620px; width: 100%; margin: 0 auto; padding: 14px 22px 24px; }
    .app-page.active { display: block; animation: fadeSlideIn 0.18s ease-out; }
    @keyframes fadeSlideIn {
      from { opacity: 0; transform: translateY(4px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .ops-subbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 12px;
      padding: 8px 12px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid var(--border-subtle);
      border-radius: 10px;
    }
    .nav-corridors { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
    .corridor-btn { background: #16223a; color: var(--text-muted); border: 1px solid rgba(148, 163, 184, 0.15); padding: 5px 11px; border-radius: 7px; font-size: 11px; font-weight: 600; cursor: pointer; transition: all 0.2s; }
    .corridor-btn:hover { background: #223252; color: var(--text-main); }
    .corridor-btn.active { background: #0284c7; color: white; border-color: var(--accent-blue); box-shadow: 0 0 12px rgba(56, 189, 248, 0.30); }
    .mini-kpi-strip { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .mini-kpi { background: #091020; border: 1px solid var(--border-subtle); border-radius: 7px; padding: 4px 10px; font-size: 11px; color: var(--text-muted); display: inline-flex; align-items: center; gap: 5px; }
    .mini-kpi b { color: var(--text-main); font-weight: 700; }

    .badge { padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; display: inline-flex; align-items: center; gap: 5px; }
    .badge-success { background: rgba(52, 211, 153, 0.14); color: var(--accent-emerald); border: 1px solid rgba(52, 211, 153, 0.32); }
    .badge-info { background: rgba(56, 189, 248, 0.14); color: var(--accent-blue); border: 1px solid rgba(56, 189, 248, 0.32); }
    .badge-warning { background: rgba(251, 191, 36, 0.14); color: var(--accent-amber); border: 1px solid rgba(251, 191, 36, 0.32); }
    .badge-danger { background: rgba(244, 63, 94, 0.15); color: var(--accent-rose); border: 1px solid rgba(244, 63, 94, 0.35); }

    main { display: grid; grid-template-columns: 1fr 385px; gap: 16px; width: 100%; }
    @media (max-width: 1080px) { main { grid-template-columns: 1fr; } }

    .viewport-card, .inspector-card, .glass-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 12px 34px rgba(0, 0, 0, 0.32);
    }
    .glass-card-body { padding: 16px 18px; }
    .page-grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 16px; }
    .page-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 1024px) { .page-grid-4, .page-grid-2 { grid-template-columns: 1fr; } }
    .stat-card { background: var(--card-bg); border: 1px solid var(--border-subtle); border-radius: 12px; padding: 14px 16px; display: flex; flex-direction: column; gap: 6px; }
    .stat-k { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
    .stat-v { font-size: 22px; font-weight: 800; color: var(--text-main); }
    .stat-sub { font-size: 11px; color: var(--text-muted); }

    .viewport-toolbar { padding: 10px 14px; background: rgba(9, 15, 30, 0.96); border-bottom: 1px solid var(--border-subtle); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .view-modes { display: flex; background: #16223a; border-radius: 7px; padding: 3px; gap: 2px; flex-wrap: wrap; }
    .mode-tab { padding: 5px 11px; font-size: 11px; font-weight: 600; color: var(--text-muted); cursor: pointer; border-radius: 5px; border: none; background: transparent; transition: all 0.15s; }
    .mode-tab:hover { color: #ffffff; }
    .mode-tab.active { background: #0284c7; color: white; box-shadow: 0 2px 8px rgba(2, 132, 199, 0.4); }
    .cfilter-bar { display: flex; align-items: center; gap: 4px; background: #101b33; border: 1px solid var(--border-subtle); border-radius: 7px; padding: 3px; flex-wrap: wrap; }
    .cfilter-btn { display: inline-flex; align-items: center; gap: 5px; padding: 4px 8px; font-size: 11px; font-weight: 600; color: #cbd5e1; background: transparent; border: 1px solid transparent; border-radius: 5px; cursor: pointer; transition: all 0.15s; }
    .cfilter-btn:hover { background: rgba(56, 189, 248, 0.12); color: #ffffff; }
    .cfilter-btn.active { background: rgba(14, 165, 233, 0.22); color: #ffffff; border-color: rgba(56, 189, 248, 0.55); }
    .viewport-canvas-container { position: relative; width: 100%; height: 560px; background: #04070f; display: flex; align-items: center; justify-content: center; }
    #viewer-stage { position: relative; width: 512px; height: 512px; box-shadow: 0 12px 36px rgba(0,0,0,0.75); border-radius: 8px; overflow: hidden; user-select: none; border: 1px solid rgba(148, 163, 184, 0.16); }
    .stage-layer { position: absolute; top: 0; left: 0; width: 512px; height: 512px; pointer-events: none; }
    #pre-layer { z-index: 1; }
    #post-layer { z-index: 2; }
    #heatmap-layer { z-index: 3; opacity: 0; mix-blend-mode: screen; }
    #mask-layer { z-index: 4; opacity: 0; mix-blend-mode: lighten; }
    #overlay-canvas { position: absolute; top: 0; left: 0; width: 512px; height: 512px; z-index: 5; cursor: crosshair; }
    .swipe-divider { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--accent-blue); box-shadow: 0 0 10px var(--accent-blue); z-index: 6; pointer-events: none; }
    .swipe-handle { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 28px; height: 28px; border-radius: 50%; background: var(--accent-blue); border: 2px solid white; display: flex; align-items: center; justify-content: center; color: #0f172a; font-size: 11px; }
    .viewport-footer { padding: 9px 14px; background: rgba(9, 15, 30, 0.96); border-top: 1px solid var(--border-subtle); display: flex; justify-content: space-between; font-size: 11px; color: var(--text-muted); flex-wrap: wrap; gap: 8px; }
    .inspector-header { padding: 13px 16px; background: rgba(9, 15, 30, 0.96); border-bottom: 1px solid var(--border-subtle); }
    .selected-candidate-panel { padding: 14px 16px; border-bottom: 1px solid var(--border-subtle); background: rgba(20, 31, 56, 0.42); }
    .meter-block { margin-bottom: 10px; }
    .meter-label { display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 4px; }
    .meter-track { width: 100%; height: 6px; background: #091020; border-radius: 3px; overflow: hidden; }
    .meter-fill-conf { height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); width: 0%; transition: width 0.3s; }
    .meter-fill-unc { height: 100%; background: linear-gradient(90deg, #fbbf24, #f43f5e); width: 0%; transition: width 0.3s; }
    .telemetry-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
    .tele-item { background: #091020; padding: 7px 10px; border-radius: 7px; border: 1px solid rgba(148, 163, 184, 0.1); }
    .tele-k { font-size: 9px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .tele-v { font-size: 12px; font-weight: 700; color: var(--text-main); margin-top: 2px; }
    .ares-action-box { margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: #091020; border: 1px solid var(--card-border); }
    .cand-table-scroll { flex: 1; max-height: 280px; overflow-y: auto; }
    .cand-item { padding: 9px 14px; border-bottom: 1px solid rgba(255,255,255,0.04); display: flex; justify-content: space-between; align-items: center; cursor: pointer; font-size: 12px; transition: background 0.15s; }
    .cand-item:hover { background: rgba(56, 189, 248, 0.08); }
    .cand-item.active { background: rgba(56, 189, 248, 0.18); border-left: 3px solid var(--accent-blue); }

    table.data-table { width: 100%; border-collapse: collapse; font-size: 11px; }
    table.data-table th { background: rgba(9, 15, 30, 0.96); padding: 9px 12px; color: var(--text-muted); border-bottom: 1px solid var(--border-subtle); text-align: left; font-weight: 700; text-transform: uppercase; font-size: 10px; letter-spacing: 0.04em; }
    table.data-table td { padding: 9px 12px; border-bottom: 1px solid rgba(255,255,255,0.05); }
    table.data-table tbody tr:hover { background: rgba(56, 189, 248, 0.06); }
    .btn-pill { background: #16223a; color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 8px; padding: 7px 13px; font-size: 11px; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: all 0.16s; text-decoration: none; }
    .btn-pill:hover { background: #223252; border-color: rgba(56, 189, 248, 0.45); color: #ffffff; }
    .btn-pill.primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: rgba(56, 189, 248, 0.55); color: #ffffff; }
    .btn-pill.emerald { background: linear-gradient(135deg, #059669, #10b981); border-color: rgba(52, 211, 153, 0.55); color: #ffffff; }
  </style>
</head>
<body>
  <header class="app-header">
    <div class="brand">
      <div class="brand-icon"><i class="fa-solid fa-satellite"></i></div>
      <div class="brand-text">
        <h1 style="font-size: 15px; font-weight: 800; letter-spacing: 0.02em;">ORBITRA MISSION CONTROL</h1>
        <p style="font-size: 11px; color: var(--text-muted);">SatQuery Vision Engine &amp; ARES Autonomy | v1.0.0</p>
      </div>
    </div>

    <nav class="app-nav" aria-label="ORBITRA Pages">
      <button type="button" class="app-nav-tab active" data-page="page-operations" onclick="switchPage('page-operations')">
        <i class="fa-solid fa-earth-asia"></i> Operations &amp; Live Map
      </button>
      <button type="button" class="app-nav-tab" data-page="page-ares" onclick="switchPage('page-ares')">
        <i class="fa-solid fa-bolt"></i> ARES Triage &amp; Energy
      </button>
      <button type="button" class="app-nav-tab" data-page="page-models" onclick="switchPage('page-models')">
        <i class="fa-solid fa-brain"></i> Models &amp; Calibration
      </button>
      <button type="button" class="app-nav-tab" data-page="page-studio" onclick="switchPage('page-studio')">
        <i class="fa-solid fa-layer-group"></i> Upload &amp; GIS Hub
      </button>
    </nav>

    <div style="display: flex; gap: 7px; align-items: center; flex-wrap: wrap;">
      <span id="server-live-pill" class="badge badge-info"><i class="fa-solid fa-server"></i> Standalone</span>
      <span id="header-ece-badge" class="badge badge-success"><i class="fa-solid fa-check"></i> ECE: 0.0557</span>
      <span id="header-gsd-badge" class="badge badge-info"><i class="fa-solid fa-crosshairs"></i> 10m GSD</span>
      <button id="btn-open-map" type="button" onclick="openLiveMapView()" class="btn-pill emerald">
        <i class="fa-solid fa-map-location-dot"></i> Map
      </button>
      <button id="btn-open-upload" type="button" onclick="openUploadModal()" class="btn-pill primary">
        <i class="fa-solid fa-cloud-arrow-up"></i> Upload
      </button>
    </div>
  </header>

  <section id="page-operations" class="app-page active">
    <div class="ops-subbar">
      <div class="nav-corridors" id="corridor-nav"></div>
      <div class="mini-kpi-strip">
        <span class="mini-kpi"><i class="fa-solid fa-crosshairs" style="color: var(--accent-blue);"></i> Targets: <b id="kpi-ops-count">0</b></span>
        <span class="mini-kpi"><i class="fa-solid fa-vector-square" style="color: var(--accent-emerald);"></i> Area: <b id="kpi-ops-ha">0 ha</b></span>
        <span class="mini-kpi"><i class="fa-solid fa-gauge-high" style="color: var(--accent-amber);"></i> Mean Conf: <b id="kpi-ops-conf">0.00</b></span>
        <span class="mini-kpi"><i class="fa-solid fa-shield-halved" style="color: var(--accent-emerald);"></i> Policy: <b id="kpi-ops-policy">B2</b></span>
      </div>
    </div>

  <main>
    <div class="viewport-card">
      <div class="viewport-toolbar">
        <div class="view-modes">
          <button class="mode-tab" data-mode="map"><i class="fa-solid fa-map-location-dot"></i> Live Map AOI</button>
          <button class="mode-tab active" data-mode="swipe"><i class="fa-solid fa-arrows-left-right"></i> Wipe / Swipe</button>
          <button class="mode-tab" data-mode="heatmap"><i class="fa-solid fa-fire"></i> Heatmap</button>
          <button class="mode-tab" data-mode="detections"><i class="fa-solid fa-vector-square"></i> Detections</button>
          <button class="mode-tab" data-mode="t1">T1</button>
          <button class="mode-tab" data-mode="t2">T2</button>
        </div>
        <div class="cfilter-bar" title="Filter map, overlay &amp; detection list by change category">
          <button type="button" class="cfilter-btn active" data-cfilter="all" onclick="setChangeFilter('all')">All Changes</button>
          <button type="button" class="cfilter-btn" data-cfilter="building" onclick="setChangeFilter('building')"><span style="width:9px;height:9px;border-radius:2px;background:#ef4444;display:inline-block;"></span>Buildings</button>
          <button type="button" class="cfilter-btn" data-cfilter="vehicle" onclick="setChangeFilter('vehicle')"><span style="width:9px;height:9px;border-radius:2px;background:#facc15;display:inline-block;"></span>Vehicles</button>
          <button type="button" class="cfilter-btn" data-cfilter="grass" onclick="setChangeFilter('grass')"><span style="width:9px;height:9px;border-radius:2px;background:#38bdf8;display:inline-block;"></span>Grass / Veg</button>
          <button type="button" class="cfilter-btn" data-cfilter="zone_alert" onclick="setChangeFilter('zone_alert')" title="Show structural changes overlapping Kanpur Sensitivity Zones"><span style="width:9px;height:9px;border-radius:2px;background:#f97316;display:inline-block;"></span>Zone Alerts</button>
        </div>
        <div id="swipe-control" style="display: flex; align-items: center; gap: 8px; font-size: 11px;">
          <span>Wipe:</span>
          <input type="range" id="swipe-range" min="0" max="100" value="50" style="accent-color: var(--accent-blue);">
          <span id="swipe-val">50%</span>
        </div>
        <div id="heat-control" style="display: none; align-items: center; gap: 8px; font-size: 11px;">
          <span>Heatmap Alpha:</span>
          <input type="range" id="heat-range" min="0" max="100" value="70" style="accent-color: var(--accent-blue);">
          <span id="heat-val">70%</span>
        </div>
      </div>
      <div class="viewport-canvas-container" id="viewport-canvas-container">
        <div id="map-stage" style="display: none; position: relative; width: 100%; height: 100%; background: #020617;">
          <style>
            #map-stage .leaflet-container { background: #020617; font-family: inherit; }
            #map-stage .map-glass { background: rgba(10, 15, 29, 0.90); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 10px; backdrop-filter: blur(8px); box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55); color: #e2e8f0; }
            #map-stage .map-btn { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 6px; padding: 5px 9px; font-size: 11px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; }
            #map-stage .map-btn:hover { background: #283548; color: #ffffff; }
            #map-stage .map-btn.active { background: #0284c7; color: #ffffff; border-color: #38bdf8; }
            #map-stage .map-ctrl-input { width: 100%; background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 5px 7px; font-size: 11px; box-sizing: border-box; }
          </style>
          <div id="leaflet-map" style="width: 100%; height: 100%; z-index: 1;"></div>

          <div style="position: absolute; top: 10px; left: 10px; z-index: 1000; display: flex; flex-direction: column; gap: 6px; max-width: 340px;">
            <form id="map-search-form" onsubmit="searchMapPlace(event)" class="map-glass" style="display: flex; align-items: center; gap: 6px; padding: 6px 10px;">
              <i class="fa-solid fa-magnifying-glass" style="color: #94a3b8; font-size: 12px;"></i>
              <input id="map-search-input" type="text" placeholder="Search place (Kanpur, PSIT, Noida...)" style="flex: 1; background: transparent; border: none; color: #f8fafc; font-size: 12px; outline: none; min-width: 185px;" />
              <button type="submit" class="map-btn" style="padding: 3px 8px;">Go</button>
            </form>
            <div id="map-aoi-pill" class="map-glass" style="padding: 6px 10px; font-size: 11px; color: #cbd5e1;">
              <i class="fa-solid fa-vector-square" style="color: #38bdf8;"></i> Click <b>Draw AOI</b> &amp; drag on map, or click <b>Use View</b>.
            </div>
          </div>

          <div style="position: absolute; top: 10px; right: 10px; z-index: 1000; display: flex; flex-direction: column; align-items: flex-end; gap: 6px;">
            <div class="map-glass" style="padding: 5px; display: flex; gap: 5px; flex-wrap: wrap;">
              <button id="btn-map-draw" type="button" class="map-btn" onclick="toggleMapDraw()"><i class="fa-solid fa-crosshairs"></i> Draw AOI</button>
              <button type="button" class="map-btn" onclick="useMapViewAoi()"><i class="fa-solid fa-expand"></i> Use View</button>
              <button type="button" class="map-btn" onclick="clearMapAoi()" title="Clear AOI & detections"><i class="fa-solid fa-rotate-left"></i> Clear</button>
            </div>
            <div class="map-glass" style="padding: 4px; display: flex; gap: 4px; flex-wrap: wrap;">
              <button type="button" class="map-btn active" data-basemap="sat" onclick="setMapBaseLayer('sat')">Satellite</button>
              <button type="button" class="map-btn" data-basemap="hybrid" onclick="setMapBaseLayer('hybrid')">Hybrid</button>
              <button type="button" class="map-btn" data-basemap="street" onclick="setMapBaseLayer('street')">Street</button>
              <button id="btn-toggle-zones" type="button" class="map-btn active" onclick="toggleSensitivityZonesLayer()" title="Overlay Kanpur Sensitivity Zones (Military, Govt Land, Forest, Floodplain)"><i class="fa-solid fa-shield-halved"></i> Zones</button>
            </div>
          </div>

          <div class="map-glass" style="position: absolute; right: 10px; bottom: 10px; z-index: 1000; width: 325px; max-width: calc(100% - 20px); padding: 10px 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(148, 163, 184, 0.2); padding-bottom: 6px;">
              <span style="font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 0.04em;"><i class="fa-solid fa-satellite"></i> AUTO FETCH &amp; COMPARE</span>
              <button id="btn-map-panel-toggle" type="button" class="map-btn" style="padding: 2px 7px; font-size: 10px;" onclick="toggleMapCtrlBody()">Hide</button>
            </div>
            <div id="map-ctrl-body" style="margin-top: 8px; display: flex; flex-direction: column; gap: 7px;">
              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Past Date (T1)</label>
                  <input id="map-t1-date" type="date" value="2020-12-16" class="map-ctrl-input" />
                </div>
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Present Date (T2)</label>
                  <input id="map-t2-date" type="date" value="2024-12-12" class="map-ctrl-input" />
                </div>
              </div>
              <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Imagery Source</label>
                  <select id="map-source" class="map-ctrl-input">
                    <option value="auto" selected>Auto (Sub-Meter Wayback -&gt; 10m S2)</option>
                    <option value="wayback">Esri Wayback ONLY (Sub-Meter)</option>
                    <option value="sentinel2">Sentinel-2 L2A (10m Native)</option>
                  </select>
                </div>
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Max Cloud: <span id="map-cloud-val" style="color: #38bdf8;">15%</span></label>
                  <input id="map-cloud" type="range" min="0" max="80" value="15" style="width: 100%; margin-top: 4px; accent-color: #38bdf8;" oninput="document.getElementById('map-cloud-val').textContent=this.value+'%'" />
                </div>
              </div>
              <div style="display: grid; grid-template-columns: 1.2fr 0.8fr 0.7fr; gap: 6px;">
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Model</label>
                  <select id="map-model" class="map-ctrl-input">
                    <option value="hybrid_enhanced" selected>Enhanced Hybrid (VHR + Veh/Bld)</option>
                    <option value="two_stage_routing">Two-Stage Compute Routing (Fast -&gt; VHR)</option>
                    <option value="finetuned_vhr">Fine-Tuned VHR Only</option>
                    <option value="deep_siamese">Building ResNet34</option>
                    <option value="baseline">Baseline</option>
                  </select>
                </div>
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">ARES</label>
                  <select id="map-policy" class="map-ctrl-input">
                    <option value="B2" selected>B2</option>
                    <option value="B3">B3</option>
                    <option value="B4">B4</option>
                    <option value="B1">B1</option>
                    <option value="B0">B0</option>
                  </select>
                </div>
                <div>
                  <label style="display: block; font-size: 10px; color: #94a3b8; margin-bottom: 2px;">Thresh</label>
                  <input id="map-thresh" type="number" min="0.15" max="0.85" step="0.05" value="0.45" class="map-ctrl-input" />
                </div>
              </div>
              <div style="display: flex; gap: 6px; margin-top: 2px;">
                <button id="btn-map-run" type="button" onclick="runLiveMapAnalysis()" style="flex: 1; background: linear-gradient(135deg, #059669, #10b981); color: #ffffff; border: none; border-radius: 7px; padding: 7px 10px; font-size: 11px; font-weight: 700; cursor: pointer;">
                  <i class="fa-solid fa-satellite-dish"></i> Fetch &amp; Detect Changes
                </button>
                <button id="btn-map-compare-img" type="button" onclick="setViewMode('swipe')" style="display: none; background: #0284c7; color: #ffffff; border: none; border-radius: 7px; padding: 7px 9px; font-size: 11px; font-weight: 700; cursor: pointer;" title="Inspect fetched T1/T2 Wipe &amp; Heatmap">
                  <i class="fa-solid fa-images"></i> Compare
                </button>
              </div>
              <div id="map-status-line" style="font-size: 10px; color: #94a3b8; line-height: 1.35;">Select an area on the map, pick dates, and run.</div>
            </div>
          </div>
        </div>
        <div id="viewer-stage">
          <img id="pre-layer" class="stage-layer" alt="Pre Image">
          <img id="post-layer" class="stage-layer" alt="Post Image">
          <img id="heatmap-layer" class="stage-layer" alt="Heatmap Image">
          <img id="mask-layer" class="stage-layer" alt="Mask Image">
          <canvas id="overlay-canvas" width="512" height="512"></canvas>
          <div id="stage-t1-tag" style="display:none; position:absolute; top:8px; left:8px; z-index:35; background:rgba(15,23,42,0.86); color:#fbbf24; border:1px solid rgba(251,191,36,0.45); border-radius:6px; padding:3px 8px; font-size:10px; font-weight:700; pointer-events:none;">PAST (T1)</div>
          <div id="stage-t2-tag" style="display:none; position:absolute; top:8px; right:8px; z-index:35; background:rgba(15,23,42,0.86); color:#34d399; border:1px solid rgba(52,211,153,0.45); border-radius:6px; padding:3px 8px; font-size:10px; font-weight:700; pointer-events:none;">PRESENT (T2)</div>
          <div class="swipe-divider" id="divider" style="left: 50%;">
            <div class="swipe-handle"><i class="fa-solid fa-left-right"></i></div>
          </div>
        </div>
      </div>
      <div class="viewport-footer">
        <div><i class="fa-solid fa-calendar"></i> <span id="interval-label">Epoch: 2021 -> 2023</span></div>
        <div><i class="fa-solid fa-location-dot"></i> <span id="coords-label">Home Base: 26.447°N, 80.198°E</span></div>
        <div><i class="fa-solid fa-satellite-dish"></i> <span id="sensor-label">Sensor: ESA Sentinel-2 Level-2A</span></div>
      </div>
      <div id="custom-ares-summary" style="display: none; background: rgba(15, 23, 42, 0.92); border-top: 1px solid rgba(56, 189, 248, 0.25); padding: 12px 16px; font-size: 12px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px;">
          <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
            <span style="color: #38bdf8; font-weight: 700;"><i class="fa-solid fa-microchip"></i> LIVE SATQUERY + ARES RUN</span>
            <span id="live-meta-pill" style="background: rgba(56, 189, 248, 0.14); color: #bae6fd; padding: 3px 8px; border-radius: 6px; border: 1px solid rgba(56, 189, 248, 0.3);"></span>
            <span id="live-ares-pill" style="background: rgba(34, 197, 94, 0.14); color: #bbf7d0; padding: 3px 8px; border-radius: 6px; border: 1px solid rgba(34, 197, 94, 0.3);"></span>
            <span id="live-warning-pill" style="display: none; background: rgba(245, 158, 11, 0.16); color: #fcd34d; padding: 3px 8px; border-radius: 6px; border: 1px solid rgba(245, 158, 11, 0.4);"></span>
          </div>
          <div style="display: flex; gap: 8px; flex-wrap: wrap;">
            <button type="button" onclick="downloadCustomJson('candidates')" style="background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 10px; font-size: 11px; cursor: pointer;"><i class="fa-solid fa-download"></i> Candidates JSON</button>
            <button type="button" onclick="downloadCustomJson('ares')" style="background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 10px; font-size: 11px; cursor: pointer;"><i class="fa-solid fa-file-shield"></i> ARES Ledger JSON</button>
          </div>
        </div>
        <div style="max-height: 150px; overflow-y: auto; border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 6px;">
          <table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 11px;">
            <thead style="background: rgba(30, 41, 59, 0.95); color: #94a3b8; position: sticky; top: 0;">
              <tr>
                <th style="padding: 6px 8px;">Candidate</th>
                <th style="padding: 6px 8px;">Class</th>
                <th style="padding: 6px 8px;">Conf / Unc</th>
                <th style="padding: 6px 8px;">ARES Action</th>
                <th style="padding: 6px 8px;">Energy</th>
                <th style="padding: 6px 8px;">Decision Reason</th>
              </tr>
            </thead>
            <tbody id="live-ares-ledger-body"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="inspector-card">
      <div class="inspector-header" style="display:flex; justify-content:space-between; align-items:center;">
        <div>
          <h2 style="font-size: 14px; color: var(--accent-blue);"><i class="fa-solid fa-bullseye"></i> Candidate Verification</h2>
          <p style="font-size: 11px; color: var(--text-muted);">Telemetry, Entropy Uncertainty &amp; ARES Triage</p>
        </div>
        <button type="button" class="btn-pill" style="padding:4px 9px; font-size:10px;" onclick="switchPage('page-ares')" title="Open full ARES Ledger">Ledger <i class="fa-solid fa-arrow-right"></i></button>
      </div>
      <div class="selected-candidate-panel">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 6px; flex-wrap: wrap;">
          <div style="display: flex; align-items: center; gap: 6px; flex-wrap: wrap;">
            <strong style="font-size: 15px;" id="sel-cand-id">cand_sq_levir_001</strong>
            <span id="sel-cand-cat" class="badge" style="font-size: 10px;">Building</span>
          </div>
          <span class="badge badge-info" id="sel-cand-area">0.32 ha</span>
        </div>
        <div id="sel-zone-box" style="margin-bottom: 10px; padding: 7px 10px; border-radius: 7px; background: rgba(15, 23, 42, 0.75); border: 1px solid rgba(148, 163, 184, 0.18); display: flex; flex-direction: column; gap: 3px;">
          <div style="display: flex; justify-content: space-between; align-items: center; gap: 6px;">
            <span style="font-size: 9px; text-transform: uppercase; color: var(--text-muted); letter-spacing: 0.04em;">Sensitivity Zone Match</span>
            <span id="sel-zone-pill" class="badge badge-info" style="font-size: 9px;">CHECKING...</span>
          </div>
          <div id="sel-zone-detail" style="font-size: 10px; color: #cbd5e1; line-height: 1.3;">Evaluating Kanpur zone polygon coverage...</div>
        </div>
        <div class="meter-block">
          <div class="meter-label"><span>Calibrated Confidence (p):</span><span id="sel-conf-val" style="color: var(--accent-blue); font-weight: 700;">0.520</span></div>
          <div class="meter-track"><div class="meter-fill-conf" id="sel-conf-bar"></div></div>
        </div>
        <div class="meter-block">
          <div class="meter-label"><span>Shannon Uncertainty (u):</span><span id="sel-unc-val" style="color: var(--accent-amber); font-weight: 700;">0.990</span></div>
          <div class="meter-track"><div class="meter-fill-unc" id="sel-unc-bar"></div></div>
        </div>
        <div class="telemetry-grid">
          <div class="tele-item"><div class="tele-k">Local X / Y (ENU)</div><div class="tele-v" id="sel-local-xy">520.0m, 3840.0m</div></div>
          <div class="tele-item"><div class="tele-k">Transit Distance</div><div class="tele-v" id="sel-dist">3,875.0 m</div></div>
          <div class="tele-item"><div class="tele-k">Geodetic (Lat, Lon)</div><div class="tele-v" id="sel-geodetic">26.481°, 80.203°</div></div>
          <div class="tele-item"><div class="tele-k">Surface Area</div><div class="tele-v" id="sel-m2">3,200 m²</div></div>
        </div>
        <div class="ares-action-box">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
            <span style="font-size: 10px; color: var(--text-muted); text-transform: uppercase;">ARES Autonomous Triage</span>
            <span id="sel-cand-imp" style="font-size: 10px; color: #94a3b8; font-weight: 600;">w = 2.0</span>
          </div>
          <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
            <span style="font-size: 12px; font-weight: 700;" id="sel-ares-act">STRONGER_MODEL</span>
            <span class="badge badge-warning" id="sel-ares-cost">1,450 J (0.40 Wh)</span>
          </div>
          <div id="sel-ares-reason" style="font-size: 10px; color: #94a3b8; margin-top: 6px; line-height: 1.35;"></div>
        </div>
      </div>
      <div style="padding: 10px 14px; background: rgba(9, 15, 30, 0.96); border-bottom: 1px solid var(--border-subtle); display: flex; justify-content: space-between; align-items: center;">
        <span style="font-size: 12px; font-weight: 700;">Detections (<span id="cand-count">0</span>)</span>
        <input type="text" id="cand-search" placeholder="Search ID..." style="background: #16223a; border: 1px solid var(--border-subtle); color: white; padding: 4px 8px; border-radius: 6px; font-size: 11px; width: 135px;">
      </div>
      <div class="cand-table-scroll" id="cand-list" style="max-height: 320px;"></div>
    </div>
  </main>
  </section>

  <!-- PAGE 2: ARES TRIAGE & ENERGY PLANNER -->
  <section id="page-ares" class="app-page">
    <div class="ops-subbar">
      <div>
        <h2 style="font-size: 15px; color: var(--text-main);"><i class="fa-solid fa-bolt" style="color: var(--accent-amber);"></i> ARES Autonomous Triage &amp; Battery Planner — <span id="ares-page-zone-name" style="color: var(--accent-blue);">Kanpur</span></h2>
        <p style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Return-reserve feasible sortie budgeting, importance weighting (w), and discrete-event decision log.</p>
      </div>
      <div style="display: flex; gap: 8px; flex-wrap: wrap;">
        <button type="button" class="btn-pill" onclick="downloadCustomJson('ares')"><i class="fa-solid fa-file-shield"></i> Export ARES Ledger JSON</button>
        <button type="button" class="btn-pill primary" onclick="switchPage('page-operations')"><i class="fa-solid fa-arrow-left"></i> Back to Map &amp; Viewer</button>
      </div>
    </div>

    <div class="page-grid-4">
      <div class="stat-card">
        <div class="stat-k">Active Policy &amp; Safety</div>
        <div class="stat-v" id="ares-kpi-policy">B2</div>
        <div class="stat-sub" id="ares-kpi-safe">Safe Return: YES</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Battery Reserve Status</div>
        <div class="stat-v" id="ares-kpi-batt">18.00 Wh</div>
        <div class="stat-sub" id="ares-kpi-energy">0 J spent on verification</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Target Coverage</div>
        <div class="stat-v" id="ares-kpi-inspected">0 / 0</div>
        <div class="stat-sub" id="ares-kpi-deferred">0 deferred to preserve reserve</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Priority Classes (Y / R / B)</div>
        <div class="stat-v" id="ares-kpi-classes">0 / 0 / 0</div>
        <div class="stat-sub">Vehicle (w=2) · Building (w=4) · Other (w=1)</div>
      </div>
    </div>

    <div class="page-grid-2">
      <div class="glass-card">
        <div class="inspector-header"><h3 style="font-size: 13px; color: var(--accent-blue);"><i class="fa-solid fa-bars-progress"></i> Action Allocation Breakdown</h3></div>
        <div class="glass-card-body" id="ares-action-bars" style="display: flex; flex-direction: column; gap: 10px; font-size: 12px;"></div>
      </div>
      <div class="glass-card">
        <div class="inspector-header"><h3 style="font-size: 13px; color: var(--accent-emerald);"><i class="fa-solid fa-shield-halved"></i> Guardrail Equations &amp; Triage Rules</h3></div>
        <div class="glass-card-body" style="font-size: 12px; color: var(--text-muted); line-height: 1.65;">
          <p><strong style="color: #f8fafc;">Return Reserve Rule:</strong> E<sub>rem</sub> - E<sub>a</sub> &ge; E<sub>return</sub>(x<sub>a</sub>) + E<sub>safety</sub>. Sortie aborts cleanly into <code>DEFERRED</code> / <code>RETURN_HOME</code> if an action risks home transit.</p>
          <p style="margin-top: 6px;"><strong style="color: #f8fafc;">Priority Score (Policy B2/B3):</strong> Expected utility scales with w &times; u. Physical <code>RECAPTURE</code> requires u &ge; 0.65, w &ge; 4.0, and &ge; 35% battery.</p>
          <p style="margin-top: 6px;"><strong style="color: #f8fafc;">Action Tiers:</strong> <code>RECAPTURE</code> (UAV flight + capture), <code>STRONGER_MODEL</code> (1,450 J compute tier), <code>HUMAN_REVIEW</code> (50 J analyst queue), <code>NONE</code> (0 J).</p>
        </div>
      </div>
    </div>

    <div class="glass-card">
      <div class="viewport-toolbar">
        <div>
          <strong style="font-size: 13px; color: var(--text-main);">Full ARES Decision Ledger</strong>
          <span style="font-size: 11px; color: var(--text-muted); margin-left: 8px;">Click any candidate row to jump to its location on the map</span>
        </div>
        <div style="display: flex; gap: 6px; align-items: center; flex-wrap: wrap;">
          <label for="ares-filter-action" style="font-size: 11px; color: var(--text-muted);">Filter Action:</label>
          <select id="ares-filter-action" onchange="filterAresPageLedger()" style="background: #16223a; color: #f8fafc; border: 1px solid var(--border-subtle); border-radius: 6px; padding: 4px 8px; font-size: 11px;">
            <option value="ALL" selected>All Decisions</option>
            <option value="RECAPTURE">RECAPTURE (UAV Flight)</option>
            <option value="STRONGER_MODEL">STRONGER_MODEL</option>
            <option value="HUMAN_REVIEW">HUMAN_REVIEW</option>
            <option value="NONE">NONE (Confirmed)</option>
            <option value="DEFERRED">DEFERRED (Reserve Limit)</option>
          </select>
        </div>
      </div>
      <div style="max-height: 420px; overflow-y: auto;">
        <table class="data-table">
          <thead>
            <tr><th>Candidate ID</th><th>Category</th><th>Area (m²)</th><th>Conf (p)</th><th>Unc (u)</th><th>Weight (w)</th><th>ARES Decision</th><th>Energy</th><th>Decision Reason</th></tr>
          </thead>
          <tbody id="ares-page-ledger-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- PAGE 3: MODELS, BENCHMARKS & CALIBRATION -->
  <section id="page-models" class="app-page">
    <div class="ops-subbar">
      <div>
        <h2 style="font-size: 15px; color: var(--text-main);"><i class="fa-solid fa-brain" style="color: var(--accent-blue);"></i> SatQuery Vision Models, Calibration &amp; Corridors</h2>
        <p style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Checkpoint audit, held-out benchmark metrics (`CDD_Real/test`), Platt scaling calibration, and Indian corridor registry.</p>
      </div>
      <button type="button" class="btn-pill primary" onclick="switchPage('page-operations')"><i class="fa-solid fa-arrow-left"></i> Back to Map &amp; Viewer</button>
    </div>

    <div class="page-grid-4">
      <div class="stat-card">
        <div class="stat-k">Hybrid Enhanced (Default)</div>
        <div class="stat-v" style="color: var(--accent-emerald);">0.923 F1</div>
        <div class="stat-sub">P=0.920 · R=0.926 · IoU=0.857 (CDD test N=200)</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Pure VHR Siamese</div>
        <div class="stat-v" style="color: var(--accent-blue);">0.922 F1</div>
        <div class="stat-sub">ResNet-34 CBAM · best_siamese_finetuned_vhr.pth</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Held-Out Calibration ECE</div>
        <div class="stat-v" style="color: var(--accent-emerald);">0.0557</div>
        <div class="stat-sub">Platt scaling (&lt; 0.10) · Brier 0.1767 · N=600</div>
      </div>
      <div class="stat-card">
        <div class="stat-k">Inference Acceleration</div>
        <div class="stat-v" id="models-device-label">Standalone</div>
        <div class="stat-sub">Calibrated CBAM ×1.05, Head ×1.10 / -0.08 + 4-TTA</div>
      </div>
    </div>

    <div class="page-grid-2">
      <div class="glass-card">
        <div class="inspector-header"><h3 style="font-size: 13px; color: var(--accent-blue);"><i class="fa-solid fa-layer-group"></i> Model Ensemble &amp; Post-Training Refinements</h3></div>
        <div class="glass-card-body" style="font-size: 12px; color: var(--text-muted); line-height: 1.65;">
          <p><strong style="color: #f8fafc;">1. Attention &amp; Logit Calibration:</strong> CBAM spatial/channel weights scaled by <code>1.05</code> and classification head adjusted (<code>weight * 1.10, bias - 0.08</code>), paired with 4-way dihedral TTA.</p>
          <p style="margin-top: 6px;"><strong style="color: #f8fafc;">2. Dual-Checkpoint Gated Consensus:</strong> Fuses <code>0.85 * 1x + 0.15 * 1.5x</code> VHR maps with gated LEVIR building predictions (<code>best_siamese_model.pth</code>) and bright vehicle salience.</p>
          <p style="margin-top: 6px;"><strong style="color: #f8fafc;">3. Co-Registration &amp; Artifact Suppression:</strong> Phase correlation corrects <code>0.15–4.5 px</code> ortho shifts and masks flat grey missing tiles before thresholding.</p>
        </div>
      </div>

      <div class="glass-card">
        <div class="inspector-header" style="display: flex; justify-content: space-between; align-items: center;">
          <h3 style="font-size: 13px; color: var(--accent-emerald);"><i class="fa-solid fa-chart-line"></i> Reliability Diagram (Held-Out Test)</h3>
          <a href="calibration_reliability_diagram.svg" target="_blank" class="btn-pill" style="padding: 3px 9px; font-size: 10px;"><i class="fa-solid fa-arrow-up-right-from-square"></i> Full SVG</a>
        </div>
        <div class="glass-card-body" style="display: flex; align-items: center; justify-content: center; background: #04070f; padding: 10px;">
          <img src="calibration_reliability_diagram.svg" alt="Calibration Reliability Diagram" style="max-width: 100%; max-height: 210px; border-radius: 6px;" onerror="this.style.display='none'" />
        </div>
      </div>
    </div>

    <div class="glass-card">
      <div class="inspector-header"><h3 style="font-size: 13px; color: var(--text-main);"><i class="fa-solid fa-globe"></i> Multi-Zone Strategic Corridors Registry</h3></div>
      <div style="overflow-x: auto;">
        <table class="data-table">
          <thead>
            <tr><th>Corridor Key</th><th>Region Name</th><th>Baseline Window</th><th>Candidates</th><th>Total Footprint</th><th>ARES Policy</th><th>Safe Return</th></tr>
          </thead>
          <tbody id="corridors-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- PAGE 4: UPLOAD & GIS EXPORT HUB -->
  <section id="page-studio" class="app-page">
    <div class="ops-subbar">
      <div>
        <h2 style="font-size: 15px; color: var(--text-main);"><i class="fa-solid fa-layer-group" style="color: var(--accent-emerald);"></i> Custom Upload Studio &amp; GIS Export Hub</h2>
        <p style="font-size: 11px; color: var(--text-muted); margin-top: 2px;">Run SatQuery + ARES on your own Past/Present GeoTIFF/PNG pairs or download RFC 7946 GeoJSON layers.</p>
      </div>
      <button type="button" class="btn-pill primary" onclick="openUploadModal()"><i class="fa-solid fa-cloud-arrow-up"></i> Launch T1 / T2 Upload Modal</button>
    </div>

    <div class="page-grid-2">
      <div class="glass-card">
        <div class="inspector-header"><h3 style="font-size: 13px; color: var(--accent-blue);"><i class="fa-solid fa-upload"></i> Analyze Custom Bitemporal Imagery</h3></div>
        <div class="glass-card-body" style="font-size: 12px; color: var(--text-muted); line-height: 1.65;">
          <p>Upload any aligned <strong>Past (T1)</strong> and <strong>Present (T2)</strong> aerial, drone, or satellite images (PNG, JPG, or GeoTIFF up to 1024 px processing scale) directly to the local Python CUDA server.</p>
          <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px;">
            <button type="button" class="btn-pill primary" onclick="openUploadModal()"><i class="fa-solid fa-images"></i> Open Upload T1 / T2 Studio</button>
            <button type="button" class="btn-pill emerald" onclick="openLiveMapView()"><i class="fa-solid fa-map-location-dot"></i> Switch to Live Map AOI</button>
          </div>
          <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border-subtle); display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">
            <span style="font-size: 11px; color: #cbd5e1; font-weight: 600;">Latest Live Run Exports:</span>
            <button type="button" class="btn-pill" onclick="downloadCustomJson('candidates')"><i class="fa-solid fa-download"></i> Candidates JSON</button>
            <button type="button" class="btn-pill" onclick="downloadCustomJson('ares')"><i class="fa-solid fa-file-shield"></i> ARES Ledger JSON</button>
          </div>
        </div>
      </div>

      <div class="glass-card">
        <div class="inspector-header"><h3 style="font-size: 13px; color: var(--accent-emerald);"><i class="fa-solid fa-map"></i> Standards-Compliant GIS Vector Layers</h3></div>
        <div class="glass-card-body" style="font-size: 12px; color: var(--text-muted); line-height: 1.6;">
          <p style="margin-bottom: 12px;">Pre-compiled OGC GeoTIFF (EPSG:4326) and RFC 7946 GeoJSON polygons stored in <code>SatQuery/exports/gis/</code>:</p>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px;">
            <a href="../gis/kanpur_bhauti/kanpur_bhauti_candidates.geojson" download class="btn-pill"><i class="fa-solid fa-download" style="color: var(--accent-blue);"></i> Kanpur (.geojson)</a>
            <a href="../gis/delhi_ncr/delhi_ncr_candidates.geojson" download class="btn-pill"><i class="fa-solid fa-download" style="color: var(--accent-blue);"></i> Delhi NCR (.geojson)</a>
            <a href="../gis/bengaluru_tech/bengaluru_tech_candidates.geojson" download class="btn-pill"><i class="fa-solid fa-download" style="color: var(--accent-blue);"></i> Bengaluru (.geojson)</a>
            <a href="../gis/chennai_sriperumbudur/chennai_sriperumbudur_candidates.geojson" download class="btn-pill"><i class="fa-solid fa-download" style="color: var(--accent-blue);"></i> Chennai (.geojson)</a>
          </div>
        </div>
      </div>
    </div>
  </section>

  <div id="upload-modal" style="display: none; position: fixed; inset: 0; z-index: 9999; background: rgba(2, 6, 23, 0.82); backdrop-filter: blur(6px); align-items: center; justify-content: center; padding: 16px;">
    <style>
      #upload-modal .up-card { width: 100%; max-width: 820px; max-height: 92vh; overflow-y: auto; background: #0f172a; border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 14px; padding: 20px 22px; color: #e2e8f0; box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65); }
      #upload-modal .up-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }
      #upload-modal .up-drop { border: 2px dashed rgba(148, 163, 184, 0.35); border-radius: 10px; padding: 12px; text-align: center; background: rgba(30, 41, 59, 0.55); cursor: pointer; transition: border-color 0.2s, background 0.2s; }
      #upload-modal .up-drop:hover, #upload-modal .up-drop.dragover { border-color: #38bdf8; background: rgba(56, 189, 248, 0.1); }
      #upload-modal .up-thumb { width: 100%; height: 155px; object-fit: contain; background: #020617; border-radius: 6px; margin-top: 8px; display: none; border: 1px solid rgba(148, 163, 184, 0.2); }
      #upload-modal .up-ctrl { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 14px; }
      #upload-modal label { display: block; font-size: 11px; color: #94a3b8; margin-bottom: 4px; font-weight: 600; }
      #upload-modal input[type="text"], #upload-modal input[type="number"], #upload-modal select { width: 100%; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; font-size: 12px; box-sizing: border-box; }
      @media (max-width: 720px) { #upload-modal .up-grid, #upload-modal .up-ctrl { grid-template-columns: 1fr; } }
    </style>
    <div class="up-card">
      <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(148, 163, 184, 0.2); padding-bottom: 10px;">
        <div>
          <h2 style="margin: 0; font-size: 16px; color: #f8fafc;"><i class="fa-solid fa-images" style="color: #38bdf8;"></i> Analyze Custom Past (T1) &amp; Present (T2) Images</h2>
          <p style="margin: 3px 0 0; font-size: 11px; color: #94a3b8;">Runs live SatQuery change detection, calibration, georeferencing, and ARES autonomous triage.</p>
        </div>
        <button type="button" onclick="closeUploadModal()" style="background: transparent; border: none; color: #94a3b8; font-size: 18px; cursor: pointer;">&times;</button>
      </div>

      <div id="server-status-banner" style="margin-top: 12px; padding: 9px 12px; border-radius: 8px; font-size: 12px; background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3); color: #bae6fd; display: flex; justify-content: space-between; align-items: center; gap: 10px;">
        <span id="server-status-text"><i class="fa-solid fa-circle-notch fa-spin"></i> Checking local SatQuery live server...</span>
        <button type="button" onclick="checkServerHealth()" style="background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 4px 10px; font-size: 11px; cursor: pointer;">Retry</button>
      </div>

      <div class="up-grid">
        <div class="up-drop" id="drop-t1" onclick="document.getElementById('file-t1').click()">
          <input id="file-t1" type="file" accept="image/*,.tif,.tiff" style="display: none;" />
          <div style="font-size: 12px; font-weight: 700; color: #38bdf8;"><i class="fa-solid fa-clock-rotate-left"></i> 1. Past Image (T1 / Before)</div>
          <div id="info-t1" style="font-size: 11px; color: #94a3b8; margin-top: 4px;">Click or drag PNG / JPG / TIF here</div>
          <img id="preview-t1" class="up-thumb" alt="T1 Preview" />
        </div>
        <div class="up-drop" id="drop-t2" onclick="document.getElementById('file-t2').click()">
          <input id="file-t2" type="file" accept="image/*,.tif,.tiff" style="display: none;" />
          <div style="font-size: 12px; font-weight: 700; color: #22c55e;"><i class="fa-solid fa-bolt"></i> 2. Present Image (T2 / After)</div>
          <div id="info-t2" style="font-size: 11px; color: #94a3b8; margin-top: 4px;">Click or drag PNG / JPG / TIF here</div>
          <img id="preview-t2" class="up-thumb" alt="T2 Preview" />
        </div>
      </div>

      <div class="up-ctrl">
        <div>
          <label for="up-model">Detection Model</label>
          <select id="up-model">
            <option value="hybrid_enhanced" selected>Enhanced Hybrid (VHR + Building &amp; Vehicle)</option>
            <option value="two_stage_routing">Two-Stage Compute Routing (Fast Scan -&gt; VHR)</option>
            <option value="finetuned_vhr">Fine-Tuned VHR Siamese (CDD_Real)</option>
            <option value="deep_siamese">Siamese ResNet34-UNet (Building)</option>
            <option value="baseline">Differential Baseline (No GPU Needed)</option>
          </select>
        </div>
        <div>
          <label for="up-threshold">Change Threshold: <span id="up-threshold-val" style="color: #38bdf8;">0.45</span></label>
          <input id="up-threshold" type="range" min="0.15" max="0.85" step="0.01" value="0.45" style="width: 100%; margin-top: 6px;" oninput="document.getElementById('up-threshold-val').textContent=this.value" />
        </div>
        <div>
          <label for="up-min-area">Min Region Area (px)</label>
          <input id="up-min-area" type="number" min="4" max="2000" value="12" title="Use 8-15 px for vehicles/small targets, 25-60 px for large buildings" />
        </div>
        <div>
          <label for="up-policy">ARES Triage Policy</label>
          <select id="up-policy">
            <option value="B2" selected>B2 - Adaptive Computation</option>
            <option value="B3">B3 - Joint Benefit / Energy</option>
            <option value="B4">B4 - Greedy Benefit / Energy</option>
            <option value="B1">B1 - Uncertainty First</option>
            <option value="B0">B0 - Fixed Pass Baseline</option>
          </select>
        </div>
        <div>
          <label for="up-battery">Drone Battery (Wh)</label>
          <input id="up-battery" type="number" min="1" max="500" step="0.5" value="18.0" />
        </div>
        <div>
          <label for="up-gsd">Ground Sample Distance (m/px)</label>
          <input id="up-gsd" type="number" min="0.02" max="100" step="0.05" value="0.5" />
        </div>
      </div>

      <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 12px; gap: 10px; flex-wrap: wrap;">
        <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
          <input id="up-zone-name" type="text" value="Custom Upload Analysis" style="width: 210px;" placeholder="Mission / Zone Title" />
          <label style="display: inline-flex; align-items: center; gap: 6px; margin: 0; cursor: pointer; color: #cbd5e1;">
            <input id="up-human-review" type="checkbox" checked /> Allow ARES Human Review
          </label>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
          <button type="button" onclick="applyTargetPreset(8, 0.38, 0.3)" style="background: #1e293b; color: #cbd5e1; border: 1px solid #475569; border-radius: 6px; padding: 6px 10px; font-size: 11px; cursor: pointer;">Vehicle / Fine Preset</button>
          <button type="button" onclick="applyTargetPreset(25, 0.45, 10.0)" style="background: #1e293b; color: #cbd5e1; border: 1px solid #475569; border-radius: 6px; padding: 6px 10px; font-size: 11px; cursor: pointer;">Sentinel-2 Building Preset</button>
          <button id="btn-run-analysis" type="button" onclick="runCustomAnalysis()" style="background: linear-gradient(135deg, #059669, #10b981); color: #ffffff; border: none; border-radius: 8px; padding: 8px 16px; font-size: 12px; font-weight: 700; cursor: pointer; display: inline-flex; align-items: center; gap: 6px;">
            <i class="fa-solid fa-play"></i> Detect Changes &amp; Run ARES
          </button>
        </div>
      </div>
      <div id="upload-error-box" style="display: none; margin-top: 10px; padding: 8px 12px; border-radius: 6px; background: rgba(239, 68, 68, 0.16); border: 1px solid rgba(239, 68, 68, 0.45); color: #fecaca; font-size: 12px;"></div>
    </div>
  </div>

  <script id="orbitra-data" type="application/json">
__ORBITRA_DATA_JSON__
  </script>

  <script>
    const db = JSON.parse(document.getElementById('orbitra-data').textContent);
    let activeZoneKey = 'kanpur_bhauti';
    let activeCandidateId = null;
    let viewMode = 'swipe';
    let swipePercent = 50;
    let heatOpacity = 0.7;

    const preLayer = document.getElementById('pre-layer');
    const postLayer = document.getElementById('post-layer');
    const heatLayer = document.getElementById('heatmap-layer');
    const maskLayer = document.getElementById('mask-layer');
    const overlayCanvas = document.getElementById('overlay-canvas');
    const ctx = overlayCanvas.getContext('2d');
    const divider = document.getElementById('divider');

    function getLocalTodayIso() {
      const now = new Date();
      const y = now.getFullYear();
      const m = String(now.getMonth() + 1).padStart(2, '0');
      const d = String(now.getDate()).padStart(2, '0');
      return `${y}-${m}-${d}`;
    }

    function syncMapDateBounds() {
      const t1El = document.getElementById('map-t1-date');
      const t2El = document.getElementById('map-t2-date');
      const st = document.getElementById('map-status-line');
      if (!t1El || !t2El) return;

      const todayIso = getLocalTodayIso();
      t2El.max = todayIso;

      let clampedNotice = '';
      if (t2El.value && t2El.value > todayIso) {
        t2El.value = todayIso;
        clampedNotice = `Future dates are unavailable — Present Date (T2) clamped to ${todayIso}.`;
      }
      if (t1El.value && t1El.value > todayIso) {
        t1El.value = todayIso;
        clampedNotice = `Future dates are unavailable — Past Date (T1) clamped to ${todayIso}.`;
      }
      if (t1El.value && t2El.value && t1El.value > t2El.value) {
        t1El.value = t2El.value;
      }

      t1El.max = (t2El.value && t2El.value < todayIso) ? t2El.value : todayIso;
      t2El.min = t1El.value || '';

      if (clampedNotice && st) {
        st.innerHTML = `<span style="color:#f59e0b;">${clampedNotice}</span>`;
      }

      if (!t1El.dataset.boundDateGuard) {
        t1El.dataset.boundDateGuard = '1';
        t1El.addEventListener('change', syncMapDateBounds);
        t2El.addEventListener('change', syncMapDateBounds);
      }
    }

    function init() {
      renderCorridorNav();
      renderCorridorsTable();
      switchCorridor('kanpur_bhauti');
      setupEventListeners();
      initUploadStudio();
      syncMapDateBounds();
      if (window.location.protocol !== 'file:' && typeof L !== 'undefined') {
        setViewMode('map');
      }
    }

    let uploadedT1DataUrl = null;
    let uploadedT2DataUrl = null;
    let lastCustomPayload = null;
    const lastZonePayloads = {};
    let liveServerAvailable = false;

    let liveMap = null;
    let mapBaseTileA = null;
    let mapLabelsLayer = null;
    let mapSensitivityLayer = null;
    let mapAoiLayer = null;
    let mapResultLayer = null;
    let mapCandidateRects = {};
    let mapDrawActive = false;
    let selectedAoiBbox = null;
    let activeChangeFilter = 'all';
    let showSensitivityZonesLayer = true;

    function switchPage(pageId) {
      document.querySelectorAll('.app-nav-tab').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.page === pageId);
      });
      document.querySelectorAll('.app-page').forEach(sec => {
        sec.classList.toggle('active', sec.id === pageId);
      });
      if (pageId === 'page-operations' && viewMode === 'map' && liveMap) {
        setTimeout(() => {
          liveMap.invalidateSize();
          renderMapDetections();
        }, 60);
      }
      refreshMultiPagePanels();
    }

    function openLiveMapView() {
      switchPage('page-operations');
      setViewMode('map');
    }

    function setViewMode(mode) {
      viewMode = mode;
      document.querySelectorAll('.mode-tab').forEach(b => {
        b.classList.toggle('active', b.dataset.mode === mode);
      });
      updateView();
      refreshMultiPagePanels();
    }

    function computeAoiSummary(b) {
      const [w, s, e, n] = b;
      const lat = (s + n) / 2.0;
      const lon = (w + e) / 2.0;
      const km2 = Math.abs((e - w) * 111.32 * Math.cos((lat * Math.PI) / 180.0) * (n - s) * 110.574);
      return { km2, ha: km2 * 100.0, lat, lon };
    }

    function updateAoiDisplay(b) {
      selectedAoiBbox = b;
      const pill = document.getElementById('map-aoi-pill');
      if (mapAoiLayer) mapAoiLayer.clearLayers();
      if (!b) {
        if (pill) pill.innerHTML = '<i class="fa-solid fa-vector-square" style="color: #38bdf8;"></i> Click <b>Draw AOI</b> &amp; drag on map, or click <b>Use View</b>.';
        return;
      }
      const info = computeAoiSummary(b);
      if (pill) {
        pill.innerHTML = `<i class="fa-solid fa-vector-square" style="color: #38bdf8;"></i> AOI: <b style="color:#38bdf8;">${info.km2.toFixed(3)} km²</b> (${info.ha.toFixed(1)} ha) · ${info.lat.toFixed(4)}°N, ${info.lon.toFixed(4)}°E`;
      }
      if (liveMap && mapAoiLayer && typeof L !== 'undefined') {
        L.rectangle([[b[1], b[0]], [b[3], b[2]]], {
          color: '#38bdf8',
          weight: 2,
          dashArray: '6 4',
          fillOpacity: 0.08
        }).addTo(mapAoiLayer);
      }
    }

    function initLiveMap() {
      if (liveMap || typeof L === 'undefined') return;
      const el = document.getElementById('leaflet-map');
      if (!el) return;

      const zCur = db.zones[activeZoneKey];
      const lat0 = (zCur && zCur.home_coordinates) ? zCur.home_coordinates.lat : 26.4475;
      const lon0 = (zCur && zCur.home_coordinates) ? zCur.home_coordinates.lon : 80.1975;

      liveMap = L.map(el, { center: [lat0, lon0], zoom: 15, boxZoom: false, zoomControl: false });
      L.control.zoom({ position: 'bottomleft' }).addTo(liveMap);
      const SAT = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
      const LABELS = 'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}';

      mapBaseTileA = L.tileLayer(SAT, { attribution: 'Imagery © Esri', maxZoom: 19 }).addTo(liveMap);
      mapLabelsLayer = L.tileLayer(LABELS, { maxZoom: 19, opacity: 0.9 });
      mapSensitivityLayer = L.layerGroup().addTo(liveMap);
      mapAoiLayer = L.layerGroup().addTo(liveMap);
      mapResultLayer = L.layerGroup().addTo(liveMap);

      let zoneReloadTimer = null;
      liveMap.on('moveend', () => {
        if (zoneReloadTimer) clearTimeout(zoneReloadTimer);
        zoneReloadTimer = setTimeout(loadMapSensitivityZones, 250);
      });
      loadMapSensitivityZones();

      let startPt = null;
      let dragRect = null;
      liveMap.on('mousedown', (e) => {
        if (!mapDrawActive) return;
        liveMap.dragging.disable();
        startPt = e.latlng;
      });
      liveMap.on('mousemove', (e) => {
        if (!startPt) return;
        if (dragRect) dragRect.remove();
        dragRect = L.rectangle(L.latLngBounds(startPt, e.latlng), {
          color: '#38bdf8',
          weight: 2,
          dashArray: '6 4',
          fillOpacity: 0.12
        }).addTo(liveMap);
      });
      liveMap.on('mouseup', (e) => {
        if (!startPt) return;
        const bnd = L.latLngBounds(startPt, e.latlng);
        startPt = null;
        if (dragRect) { dragRect.remove(); dragRect = null; }
        liveMap.dragging.enable();
        setMapDrawActive(false);
        if ((bnd.getEast() - bnd.getWest()) > 0.0001 && (bnd.getNorth() - bnd.getSouth()) > 0.0001) {
          updateAoiDisplay([bnd.getWest(), bnd.getSouth(), bnd.getEast(), bnd.getNorth()]);
        }
      });

      if (selectedAoiBbox) {
        updateAoiDisplay(selectedAoiBbox);
      }
      renderMapDetections();
    }

    function setMapDrawActive(flag) {
      mapDrawActive = !!flag;
      const btn = document.getElementById('btn-map-draw');
      const mapEl = document.getElementById('leaflet-map');
      if (btn) {
        btn.classList.toggle('active', mapDrawActive);
        btn.innerHTML = mapDrawActive
          ? '<i class="fa-solid fa-crosshairs"></i> Drag Box...'
          : '<i class="fa-solid fa-crosshairs"></i> Draw AOI';
      }
      if (mapEl) mapEl.style.cursor = mapDrawActive ? 'crosshair' : '';
    }

    function toggleMapDraw() {
      initLiveMap();
      setMapDrawActive(!mapDrawActive);
    }

    function useMapViewAoi() {
      initLiveMap();
      if (!liveMap) return;
      const b = liveMap.getBounds().pad(-0.28);
      updateAoiDisplay([b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]);
    }

    function clearMapAoi() {
      setMapDrawActive(false);
      updateAoiDisplay(null);
      if (mapResultLayer) mapResultLayer.clearLayers();
      mapCandidateRects = {};
      const st = document.getElementById('map-status-line');
      if (st) st.textContent = 'Select an area on the map, pick dates, and run.';
    }

    function setMapBaseLayer(mode) {
      initLiveMap();
      if (!liveMap || !mapBaseTileA) return;
      const SAT = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
      const OSM = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
      mapBaseTileA.setUrl(mode === 'street' ? OSM : SAT);
      if (mode === 'hybrid') {
        if (!liveMap.hasLayer(mapLabelsLayer)) liveMap.addLayer(mapLabelsLayer);
      } else {
        if (liveMap.hasLayer(mapLabelsLayer)) liveMap.removeLayer(mapLabelsLayer);
      }
      document.querySelectorAll('[data-basemap]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.basemap === mode);
      });
    }

    function toggleMapCtrlBody() {
      const body = document.getElementById('map-ctrl-body');
      const btn = document.getElementById('btn-map-panel-toggle');
      if (!body || !btn) return;
      const hidden = body.style.display === 'none';
      body.style.display = hidden ? 'flex' : 'none';
      btn.textContent = hidden ? 'Hide' : 'Show';
    }

    async function searchMapPlace(e) {
      if (e) e.preventDefault();
      initLiveMap();
      const input = document.getElementById('map-search-input');
      const st = document.getElementById('map-status-line');
      if (!input || !input.value.trim()) return;
      const q = input.value.trim();
      if (st) st.textContent = `Searching "${q}"...`;
      try {
        const res = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`);
        const arr = await res.json();
        if (arr && arr[0] && liveMap) {
          const lat = parseFloat(arr[0].lat);
          const lon = parseFloat(arr[0].lon);
          liveMap.setView([lat, lon], 16);
          if (st) st.textContent = `Centered on: ${arr[0].display_name.slice(0, 65)}`;
        } else if (st) {
          st.textContent = 'Place not found. Try a nearby city or landmark.';
        }
      } catch (err) {
        if (st) st.textContent = 'Geocoding unavailable. Zoom manually on the map.';
      }
    }

    function getCandidateViewGroup(c) {
      if (c && c.change_view_group) return String(c.change_view_group).toLowerCase();
      const s = String((c && c.predicted_change) || '').toLowerCase();
      if (s.includes('vehicle') || s.includes('car') || s.includes('bus') || s.includes('truck')) return 'vehicle';
      if (s.includes('building') || s.includes('construct') || s.includes('struct') || s.includes('infra') || s.includes('road') || s.includes('encroach')) return 'building';
      return 'grass';
    }

    function matchesChangeFilter(c) {
      if (!c) return false;
      if (activeChangeFilter === 'all') return true;
      if (activeChangeFilter === 'zone_alert') return !!c.zone_alert;
      return getCandidateViewGroup(c) === activeChangeFilter;
    }

    function setChangeFilter(filterKey) {
      activeChangeFilter = filterKey || 'all';
      document.querySelectorAll('.cfilter-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.cfilter === activeChangeFilter);
      });
      const z = db.zones[activeZoneKey];
      const searchEl = document.getElementById('cand-search');
      const term = searchEl ? searchEl.value.toLowerCase() : '';
      if (z && z.candidates) {
        const filtered = z.candidates.filter(c =>
          matchesChangeFilter(c) && (!term || c.candidate_id.toLowerCase().includes(term))
        );
        renderCandidatesList(filtered);
        const countEl = document.getElementById('cand-count');
        if (countEl) countEl.textContent = filtered.length;
      }
      drawOverlay();
      if (viewMode === 'map') {
        renderMapDetections();
      }
    }

    function toggleSensitivityZonesLayer() {
      showSensitivityZonesLayer = !showSensitivityZonesLayer;
      const btn = document.getElementById('btn-toggle-zones');
      if (btn) btn.classList.toggle('active', showSensitivityZonesLayer);
      if (!liveMap || !mapSensitivityLayer) return;
      if (showSensitivityZonesLayer) {
        if (!liveMap.hasLayer(mapSensitivityLayer)) liveMap.addLayer(mapSensitivityLayer);
        loadMapSensitivityZones();
      } else {
        if (liveMap.hasLayer(mapSensitivityLayer)) liveMap.removeLayer(mapSensitivityLayer);
      }
    }

    function getZonePolygonStyle(zoneType) {
      const t = String(zoneType || '').toLowerCase();
      if (t === 'defence_buffer') return { color: '#ef4444', fillColor: '#ef4444', fillOpacity: 0.22, weight: 2 };
      if (t === 'government_land') return { color: '#a855f7', fillColor: '#a855f7', fillOpacity: 0.20, weight: 1.8 };
      if (t === 'forest_ecosensitive' || t === 'protected_reserve') return { color: '#10b981', fillColor: '#10b981', fillOpacity: 0.20, weight: 1.8 };
      if (t === 'river_floodplain') return { color: '#06b6d4', fillColor: '#06b6d4', fillOpacity: 0.18, weight: 1.6 };
      return { color: '#f59e0b', fillColor: '#f59e0b', fillOpacity: 0.18, weight: 1.6 };
    }

    async function loadMapSensitivityZones() {
      if (!liveMap || !mapSensitivityLayer || typeof L === 'undefined' || !showSensitivityZonesLayer) return;
      if (window.location.protocol === 'file:') return;
      try {
        const b = liveMap.getBounds();
        const bboxParam = `${b.getWest().toFixed(5)},${b.getSouth().toFixed(5)},${b.getEast().toFixed(5)},${b.getNorth().toFixed(5)}`;
        const res = await fetch(`/api/sensitivity_zones?bbox=${encodeURIComponent(bboxParam)}`);
        if (!res.ok) return;
        const fc = await res.json();
        mapSensitivityLayer.clearLayers();
        if (!fc || !fc.features || !fc.features.length) return;
        L.geoJSON(fc, {
          style: (feat) => getZonePolygonStyle(feat.properties && feat.properties.zone_type),
          onEachFeature: (feat, layer) => {
            const p = feat.properties || {};
            layer.bindPopup(
              `<div style="font-size:11px;line-height:1.4;">` +
              `<b style="color:#f87171;">${p.restriction_level || 'RESTRICTED'} · ${p.zone_label || p.zone_type}</b><br>` +
              `<b>${p.name || 'Sensitivity Zone'}</b><br>` +
              `Authority: ${p.governing_authority || 'Govt'}<br>` +
              `Importance Multiplier: <b>${p.importance_multiplier || 2.0}×</b><br>` +
              `<span style="color:#64748b;font-size:10px;">Source: ${p.source || 'OSM ODbL'}</span></div>`
            );
          }
        }).addTo(mapSensitivityLayer);
      } catch (err) {
        // Ignore transient offline errors
      }
    }

    function getCategoryStyle(predictedChange) {
      const s = String(predictedChange || '').toLowerCase();
      if (s.includes('vehicle') || s.includes('car') || s.includes('bus')) {
        return {
          color: '#facc15',
          fill: 'rgba(250, 204, 21, 0.24)',
          label: 'Vehicle Change',
          shortLabel: 'VEH',
          badgeStyle: 'background: rgba(250, 204, 21, 0.18); color: #fde047; border: 1px solid rgba(250, 204, 21, 0.45);'
        };
      }
      if (s.includes('building') || s.includes('construction') || s.includes('struct')) {
        return {
          color: '#ef4444',
          fill: 'rgba(239, 68, 68, 0.22)',
          label: 'Building / Structure',
          shortLabel: 'BLD',
          badgeStyle: 'background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45);'
        };
      }
      return {
        color: '#38bdf8',
        fill: 'rgba(56, 189, 248, 0.18)',
        label: 'Grass / Ground / Other',
        shortLabel: 'OTH',
        badgeStyle: 'background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.40);'
      };
    }

    function renderMapDetections() {
      if (!liveMap || !mapResultLayer || typeof L === 'undefined') return;
      mapResultLayer.clearLayers();
      mapCandidateRects = {};
      const z = db.zones[activeZoneKey];
      if (!z || !z.candidates) return;

      z.candidates.forEach(c => {
        if (!matchesChangeFilter(c)) return;
        if (!c.geo_bounds || c.geo_bounds.length !== 2) return;
        const isSel = c.candidate_id === activeCandidateId;
        const cat = getCategoryStyle(c.predicted_change);
        const zoneTag = c.zone_alert
          ? `<br><span style="color:#ef4444;font-weight:700;">⚠️ SENSITIVITY ALERT: ${c.primary_zone_name || c.primary_zone_type} (${c.restriction_level})</span>`
          : (c.legal_status === 'CLEAR_SUITABLE_CONSTRUCTION'
              ? `<br><span style="color:#10b981;font-weight:700;">✅ CLEAR / SUITABLE AREA (Outside Sensitivity Zones)</span>`
              : `<br><span style="color:#38bdf8;">🗺️ Map View Only (${cat.shortLabel} — no zone alert)</span>`);

        const strokeCol = isSel ? '#ffffff' : (c.zone_alert ? '#f97316' : cat.color);
        const rect = L.rectangle(c.geo_bounds, {
          color: strokeCol,
          weight: isSel ? 3.5 : (c.zone_alert ? 2.6 : 1.8),
          dashArray: c.legal_status === 'CLEAR_SUITABLE_CONSTRUCTION' ? '4 3' : null,
          fillColor: cat.color,
          fillOpacity: isSel ? 0.42 : (c.zone_alert ? 0.30 : 0.20)
        }).bindPopup(
          `<b>${c.candidate_id}</b> (${cat.label})${zoneTag}<br>` +
          `Class: ${c.predicted_change || 'change'} | Area: ${Number(c.area_m2 || 0).toLocaleString()} m²<br>` +
          `Conf: ${c.confidence.toFixed(3)} | Uncert: ${c.uncertainty.toFixed(3)}<br>` +
          `ARES: <b>${c.ares_recommendation}</b> (${c.ares_cost})`
        ).on('click', () => selectCandidate(c.candidate_id)).addTo(mapResultLayer);
        mapCandidateRects[c.candidate_id] = rect;
      });
    }

    async function runLiveMapAnalysis() {
      initLiveMap();
      const st = document.getElementById('map-status-line');
      const btn = document.getElementById('btn-map-run');
      const compareBtn = document.getElementById('btn-map-compare-img');

      if (!selectedAoiBbox) {
        useMapViewAoi();
      }
      if (!selectedAoiBbox) {
        if (st) st.textContent = 'Please select an area on the map first.';
        return;
      }
      if (window.location.protocol === 'file:') {
        if (st) st.innerHTML = 'Open via <code>http://127.0.0.1:8000</code> (run <code>python SatQuery/examples/launch_orbitra_ui.py</code>).';
        return;
      }

      const t1El = document.getElementById('map-t1-date');
      const t2El = document.getElementById('map-t2-date');
      const todayIso = getLocalTodayIso();
      const rawT1 = (t1El && t1El.value ? t1El.value : '').trim();
      const rawT2 = (t2El && t2El.value ? t2El.value : '').trim();

      if (!rawT1 || !rawT2) {
        if (st) st.innerHTML = '<span style="color:#f87171;">Please select both Past (T1) and Present (T2) dates.</span>';
        return;
      }
      if (rawT1 > todayIso || rawT2 > todayIso) {
        syncMapDateBounds();
        if (st) st.innerHTML = `<span style="color:#f87171;">Future dates cannot be selected (latest date allowed is ${todayIso}).</span>`;
        return;
      }
      if (rawT1 > rawT2) {
        if (st) st.innerHTML = '<span style="color:#f87171;">Past Date (T1) must be on or before Present Date (T2).</span>';
        return;
      }

      const prevHtml = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Fetching & Analyzing...';
      if (st) st.textContent = 'Downloading T1 & T2 imagery for selected dates and running SatQuery + ARES...';

      try {
        const body = {
          bbox: selectedAoiBbox,
          t1_date: rawT1,
          t2_date: rawT2,
          imagery_source: document.getElementById('map-source').value || 'auto',
          max_cloud: parseFloat(document.getElementById('map-cloud').value) || 15,
          model: document.getElementById('map-model').value || 'hybrid_enhanced',
          policy: document.getElementById('map-policy').value || 'B2',
          threshold: parseFloat(document.getElementById('map-thresh').value) || 0.45,
          min_pixel_area: 10,
          zone_name: 'Live Map AOI'
        };

        const res = await fetch('/api/analyze_aoi', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok || data.status !== 'ok') {
          throw new Error(data.error || ('Server error HTTP ' + res.status));
        }

        lastZonePayloads[data.zone_key] = data;
        lastCustomPayload = data;
        db.zones[data.zone_key] = data.zone;
        renderCorridorNav();
        renderCorridorsTable();
        switchCorridor(data.zone_key);
        renderCustomAnalysisSummary(data);
        renderMapDetections();

        if (compareBtn) compareBtn.style.display = 'inline-flex';
        const m = data.meta || {};
        if (st) {
          let msg = `Done (${m.source_used || 'imagery'}): ${data.zone.pre_date} vs ${data.zone.post_date} · ${m.candidate_count || 0} changes at ${m.effective_gsd_meters || '?'} m/px.`;
          if (m.warning) msg += ` Notice: ${m.warning}`;
          st.textContent = msg;
        }
      } catch (err) {
        if (st) st.textContent = 'Error: ' + (err.message || String(err));
      } finally {
        btn.disabled = false;
        btn.innerHTML = prevHtml;
      }
    }

    function openUploadModal() {
      const modal = document.getElementById('upload-modal');
      if (modal) {
        modal.style.display = 'flex';
        checkServerHealth();
      }
    }

    function closeUploadModal() {
      const modal = document.getElementById('upload-modal');
      if (modal) modal.style.display = 'none';
    }

    function applyTargetPreset(minArea, thresh, gsd) {
      document.getElementById('up-min-area').value = minArea;
      document.getElementById('up-threshold').value = thresh;
      document.getElementById('up-threshold-val').textContent = String(thresh);
      document.getElementById('up-gsd').value = gsd;
    }

    function _bindImagePicker(inputId, dropId, previewId, infoId, setter) {
      const input = document.getElementById(inputId);
      const drop = document.getElementById(dropId);
      const preview = document.getElementById(previewId);
      const info = document.getElementById(infoId);
      if (!input || !drop) return;

      const handleFile = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          setter(reader.result);
          preview.src = reader.result;
          preview.style.display = 'block';
          const kb = Math.round(file.size / 1024);
          info.textContent = `${file.name} (${kb.toLocaleString()} KB)`;
        };
        reader.readAsDataURL(file);
      };

      input.onchange = () => { if (input.files && input.files[0]) handleFile(input.files[0]); };
      drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('dragover'); };
      drop.ondragleave = () => drop.classList.remove('dragover');
      drop.ondrop = (e) => {
        e.preventDefault();
        drop.classList.remove('dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          handleFile(e.dataTransfer.files[0]);
        }
      };
    }

    function initUploadStudio() {
      _bindImagePicker('file-t1', 'drop-t1', 'preview-t1', 'info-t1', (v) => { uploadedT1DataUrl = v; });
      _bindImagePicker('file-t2', 'drop-t2', 'preview-t2', 'info-t2', (v) => { uploadedT2DataUrl = v; });
      if (window.location.protocol !== 'file:') {
        checkServerHealth();
      }
    }

    async function checkServerHealth() {
      const banner = document.getElementById('server-status-banner');
      const txt = document.getElementById('server-status-text');
      if (!banner || !txt) return;

      if (window.location.protocol === 'file:') {
        liveServerAvailable = false;
        banner.style.background = 'rgba(245, 158, 11, 0.14)';
        banner.style.borderColor = 'rgba(245, 158, 11, 0.45)';
        banner.style.color = '#fde68a';
        txt.innerHTML = 'Opened as local file (<code>file://</code>). Start live engine to analyze uploads: <code>python SatQuery/examples/launch_orbitra_ui.py</code>';
        return;
      }

      try {
        const res = await fetch('/api/health', { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const info = await res.json();
        liveServerAvailable = true;
        banner.style.background = 'rgba(34, 197, 94, 0.14)';
        banner.style.borderColor = 'rgba(34, 197, 94, 0.4)';
        banner.style.color = '#bbf7d0';
        const gpuNote = info.cuda_available ? 'CUDA GPU Ready' : 'CPU Mode';
        txt.innerHTML = `<i class="fa-solid fa-check-circle"></i> Live server connected (${gpuNote}, default: <b>${info.default_model}</b>).`;
        const livePill = document.getElementById('server-live-pill');
        if (livePill) {
          livePill.className = 'badge badge-success';
          livePill.innerHTML = `<i class="fa-solid fa-circle-check"></i> ${info.cuda_available ? 'CUDA Live' : 'CPU Live'}`;
        }
        const devLabel = document.getElementById('models-device-label');
        if (devLabel) devLabel.textContent = info.cuda_available ? 'NVIDIA CUDA' : 'CPU PyTorch';
        const modelSelect = document.getElementById('up-model');
        if (modelSelect && info.default_model) {
          modelSelect.value = info.default_model;
        }
      } catch (err) {
        liveServerAvailable = false;
        banner.style.background = 'rgba(239, 68, 68, 0.14)';
        banner.style.borderColor = 'rgba(239, 68, 68, 0.45)';
        banner.style.color = '#fecaca';
        txt.innerHTML = 'Server unreachable. Run <code>python SatQuery/examples/launch_orbitra_ui.py</code> in <code>E:\\ORBITRA</code>.';
      }
    }

    async function runCustomAnalysis() {
      const errBox = document.getElementById('upload-error-box');
      const btn = document.getElementById('btn-run-analysis');
      errBox.style.display = 'none';

      if (!uploadedT1DataUrl || !uploadedT2DataUrl) {
        errBox.textContent = 'Please select both a Past (T1) image and a Present (T2) image before running.';
        errBox.style.display = 'block';
        return;
      }
      if (window.location.protocol === 'file:' && !liveServerAvailable) {
        errBox.innerHTML = 'Cannot invoke Python neural network from <code>file://</code>. Run <code>python SatQuery/examples/launch_orbitra_ui.py</code> and open <code>http://127.0.0.1:8000</code>.';
        errBox.style.display = 'block';
        return;
      }

      const prevHtml = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Running SatQuery + ARES...';

      try {
        const body = {
          pre_image: uploadedT1DataUrl,
          post_image: uploadedT2DataUrl,
          zone_name: document.getElementById('up-zone-name').value || 'Custom Upload Analysis',
          model: document.getElementById('up-model').value,
          threshold: parseFloat(document.getElementById('up-threshold').value),
          min_pixel_area: parseInt(document.getElementById('up-min-area').value, 10) || 12,
          policy: document.getElementById('up-policy').value,
          battery_wh: parseFloat(document.getElementById('up-battery').value) || 18.0,
          gsd_meters: parseFloat(document.getElementById('up-gsd').value) || 0.5,
          allow_human_review: document.getElementById('up-human-review').checked
        };

        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await res.json();
        if (!res.ok || data.status !== 'ok') {
          throw new Error(data.error || ('Server error HTTP ' + res.status));
        }

        lastZonePayloads[data.zone_key] = data;
        lastCustomPayload = data;
        db.zones[data.zone_key] = data.zone;
        renderCorridorNav();
        renderCorridorsTable();
        switchCorridor(data.zone_key);
        renderCustomAnalysisSummary(data);
        closeUploadModal();
      } catch (err) {
        errBox.textContent = 'Analysis failed: ' + (err.message || String(err));
        errBox.style.display = 'block';
      } finally {
        btn.disabled = false;
        btn.innerHTML = prevHtml;
      }
    }

    function renderCustomAnalysisSummary(data) {
      const box = document.getElementById('custom-ares-summary');
      const metaPill = document.getElementById('live-meta-pill');
      const aresPill = document.getElementById('live-ares-pill');
      const tbody = document.getElementById('live-ares-ledger-body');
      const sensorEl = document.getElementById('sensor-label');
      const gsdBadge = document.getElementById('header-gsd-badge');
      if (!box || !data || !data.zone) return;

      const meta = data.meta || {};
      const rep = data.ares_report || {};
      const shape = meta.processed_shape || [512, 512];
      const routingSuffix = meta.two_stage_routing
        ? ` | Stage1:${meta.stage1_candidate_count || 0}->Stage2:${meta.stage2_escalated_count || 0} crops (${meta.stage2_rejected_count || 0} FP pruned, ${meta.compute_pixel_pct || 0}% px)`
        : '';
      metaPill.textContent = `${meta.model_resolved || 'model'} | ${shape[0]}x${shape[1]} px | ${meta.candidate_count || 0} changes (${meta.changed_area_pct || 0}% area) | shift (${(meta.alignment_shift_px || [0,0]).join(', ')}) px${routingSuffix}`;

      if (rep.policy_id) {
        const sens = rep.sensitivity_summary;
        const sensSuffix = sens
          ? ` | Zone Alerts:${sens.zone_alerts_count || 0} · Clear:${sens.clear_suitable_count || 0} · MapOnly(Veh/Grass):${sens.map_only_count || 0}`
          : '';
        aresPill.textContent = `ARES ${rep.policy_id}: ${rep.candidates_inspected || 0} inspected, ${rep.candidates_deferred || 0} deferred${sensSuffix} | Final Batt: ${Number(rep.final_battery_wh || 0).toFixed(2)}/${Number(rep.initial_battery_wh || 0).toFixed(2)} Wh | Safe Return: ${rep.safe_return_completed ? 'YES' : 'NO'}`;
      } else {
        aresPill.textContent = 'ARES Report Unavailable';
      }

      const warnPill = document.getElementById('live-warning-pill');
      if (warnPill) {
        if (meta.warning) {
          warnPill.textContent = meta.warning;
          warnPill.style.display = 'inline-block';
        } else {
          warnPill.style.display = 'none';
        }
      }
      if (sensorEl && data.zone.sensor) sensorEl.textContent = data.zone.sensor;
      if (gsdBadge && data.zone.gsd_meters) gsdBadge.innerHTML = `<i class="fa-solid fa-crosshairs"></i> ${data.zone.gsd_meters}m GSD (Custom)`;

      const cMap = {};
      (data.zone.candidates || []).forEach(c => { cMap[c.candidate_id] = c; });
      const rows = (data.ledger || []).map(rec => {
        const c = cMap[rec.candidate_id] || {};
        const confStr = c.confidence !== undefined ? `${Number(c.confidence).toFixed(2)} / ${Number(c.uncertainty).toFixed(2)}` : '-';
        return `<tr style="border-top: 1px solid rgba(148, 163, 184, 0.12); cursor: pointer;" onclick="selectCandidate('${rec.candidate_id}')">
          <td style="padding: 5px 8px; color: #38bdf8; font-weight: 600;">${rec.candidate_id}</td>
          <td style="padding: 5px 8px;">${c.predicted_change || '-'}</td>
          <td style="padding: 5px 8px;">${confStr}</td>
          <td style="padding: 5px 8px; font-weight: 700; color: #f8fafc;">${rec.selected_action}</td>
          <td style="padding: 5px 8px;">${Number(rec.action_energy_joules || 0).toFixed(0)} J</td>
          <td style="padding: 5px 8px; color: #cbd5e1;">${rec.reason || ''}</td>
        </tr>`;
      });
      tbody.innerHTML = rows.length ? rows.join('') : '<tr><td colspan="6" style="padding: 8px; color: #94a3b8;">No changed regions detected at the selected threshold. Try lowering Change Threshold or Min Region Area.</td></tr>';
      box.style.display = 'block';
    }

    function downloadCustomJson(kind) {
      if (!lastCustomPayload) return;
      const obj = kind === 'ares'
        ? { ares_report: lastCustomPayload.ares_report, ledger: lastCustomPayload.ledger, meta: lastCustomPayload.meta }
        : { meta: lastCustomPayload.meta, candidates: lastCustomPayload.candidates_raw };
      const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = kind === 'ares' ? 'orbitra_custom_ares_report.json' : 'orbitra_custom_candidates.json';
      a.click();
      URL.revokeObjectURL(a.href);
    }

    function renderCorridorNav() {
      const nav = document.getElementById('corridor-nav');
      nav.innerHTML = '';
      for (const [key, z] of Object.entries(db.zones)) {
        const btn = document.createElement('button');
        btn.className = `corridor-btn ${key === activeZoneKey ? 'active' : ''}`;
        btn.dataset.zoneKey = key;
        btn.innerHTML = `<i class="fa-solid fa-location-dot"></i> ${z.name.split('/')[0].trim()}`;
        btn.onclick = () => switchCorridor(key);
        nav.appendChild(btn);
      }
    }

    function switchCorridor(key) {
      activeZoneKey = key;
      const z = db.zones[key];

      document.querySelectorAll('.corridor-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.zoneKey === key);
      });

      preLayer.src = z.pre_img_url;
      postLayer.src = z.post_img_url;
      heatLayer.src = z.heatmap_url;
      maskLayer.src = z.mask_url;

      document.getElementById('interval-label').textContent = `Epoch: ${z.pre_date} -> ${z.post_date}`;
      document.getElementById('coords-label').textContent = `Home Base: ${z.home_coordinates.lat}°N, ${z.home_coordinates.lon}°E`;
      document.getElementById('cand-count').textContent = z.candidates.length;

      const sensorEl = document.getElementById('sensor-label');
      const gsdBadge = document.getElementById('header-gsd-badge');
      const liveSummary = document.getElementById('custom-ares-summary');
      const payloadForZone = lastZonePayloads[key];
      if ((key === 'custom_upload' || key === 'live_map_aoi') && payloadForZone) {
        lastCustomPayload = payloadForZone;
        renderCustomAnalysisSummary(payloadForZone);
      } else {
        if (sensorEl) sensorEl.textContent = 'Sensor: ESA Sentinel-2 Level-2A';
        if (gsdBadge) gsdBadge.innerHTML = '<i class="fa-solid fa-crosshairs"></i> 10m GSD (Sentinel-2)';
        if (liveSummary) liveSummary.style.display = 'none';
      }

      const filteredCands = (z.candidates || []).filter(c => matchesChangeFilter(c));
      document.getElementById('cand-count').textContent = filteredCands.length;
      renderCandidatesList(filteredCands);

      if (filteredCands.length > 0) {
        selectCandidate(filteredCands[0].candidate_id);
      } else {
        activeCandidateId = null;
        document.getElementById('sel-cand-id').textContent = 'No changes detected';
        document.getElementById('sel-cand-area').textContent = '0 m²';
        const zpEl = document.getElementById('sel-zone-pill');
        const zdEl = document.getElementById('sel-zone-detail');
        if (zpEl) { zpEl.textContent = 'NONE'; zpEl.className = 'badge badge-info'; }
        if (zdEl) { zdEl.textContent = 'No candidates under active filter.'; }
        document.getElementById('sel-conf-val').textContent = '0.000';
        document.getElementById('sel-conf-bar').style.width = '0%';
        document.getElementById('sel-unc-val').textContent = '0.000';
        document.getElementById('sel-unc-bar').style.width = '0%';
        document.getElementById('sel-local-xy').textContent = '-';
        document.getElementById('sel-dist').textContent = '-';
        document.getElementById('sel-geodetic').textContent = '-';
        document.getElementById('sel-m2').textContent = '0 m²';
        document.getElementById('sel-ares-act').textContent = 'NONE (NO CHANGE)';
        document.getElementById('sel-ares-cost').textContent = '0 J (0.00 Wh)';
        document.getElementById('sel-ares-cost').className = 'badge badge-success';
        drawOverlay();
      }

      updateView();
      refreshMultiPagePanels();
    }

    function renderCandidatesList(candidates) {
      const list = document.getElementById('cand-list');
      list.innerHTML = '';
      candidates.forEach(c => {
        const cat = getCategoryStyle(c.predicted_change);
        let zoneMini = '';
        if (c.zone_alert) {
          zoneMini = `<span style="padding:1px 5px;border-radius:4px;font-size:9px;font-weight:700;background:rgba(249,115,22,0.2);color:#fdba74;border:1px solid rgba(249,115,22,0.5);">ALERT</span>`;
        } else if (c.legal_status === 'CLEAR_SUITABLE_CONSTRUCTION') {
          zoneMini = `<span style="padding:1px 5px;border-radius:4px;font-size:9px;font-weight:700;background:rgba(16,185,129,0.18);color:#6ee7b7;border:1px solid rgba(16,185,129,0.45);">CLEAR</span>`;
        } else if (c.legal_status === 'MAP_ONLY_NON_STRUCTURAL') {
          zoneMini = `<span style="padding:1px 5px;border-radius:4px;font-size:9px;font-weight:600;background:rgba(56,189,248,0.14);color:#7dd3fc;border:1px solid rgba(56,189,248,0.35);">MAP</span>`;
        }
        const row = document.createElement('div');
        row.className = `cand-item ${c.candidate_id === activeCandidateId ? 'active' : ''}`;
        row.dataset.id = c.candidate_id;
        row.innerHTML = `
          <div>
            <strong>${c.candidate_id}</strong> <span style="padding:1px 5px;border-radius:4px;font-size:9px;font-weight:700;${cat.badgeStyle}">${cat.shortLabel}</span> ${zoneMini}
            <div style="font-size: 10px; color: var(--text-muted);">${c.area_ha} ha | ${c.transit_distance_m}m</div>
          </div>
          <span class="badge ${c.ares_badge}">${c.ares_recommendation.split(' ')[0]}</span>
        `;
        row.onclick = () => selectCandidate(c.candidate_id);
        list.appendChild(row);
      });
    }

    function selectCandidate(candId) {
      activeCandidateId = candId;
      const z = db.zones[activeZoneKey];
      const cand = z.candidates.find(c => c.candidate_id === candId);
      if (!cand) return;

      document.querySelectorAll('.cand-item').forEach(el => {
        el.classList.toggle('active', el.dataset.id === candId);
      });

      const cat = getCategoryStyle(cand.predicted_change);
      const catEl = document.getElementById('sel-cand-cat');
      if (catEl) {
        catEl.textContent = cat.label;
        catEl.setAttribute('style', `font-size: 10px; ${cat.badgeStyle}`);
      }
      const zpEl = document.getElementById('sel-zone-pill');
      const zdEl = document.getElementById('sel-zone-detail');
      if (zpEl && zdEl) {
        if (cand.zone_alert) {
          zpEl.textContent = `${cand.restriction_level || 'RESTRICTED'} ALERT`;
          zpEl.className = 'badge badge-danger';
          const zname = cand.primary_zone_name || cand.primary_zone_type || 'Restricted Zone';
          zdEl.textContent = `Falls inside ${zname} (${Number(cand.zone_multiplier || 2.0).toFixed(1)}× priority) — ARES drone dispatch / triage active.`;
        } else if (cand.legal_status === 'CLEAR_SUITABLE_CONSTRUCTION') {
          zpEl.textContent = 'CLEAR · SUITABLE AREA';
          zpEl.className = 'badge badge-success';
          zdEl.textContent = 'Outside Kanpur sensitivity zones — permitted area; UAV sortie skipped to conserve battery.';
        } else if (cand.legal_status === 'MAP_ONLY_NON_STRUCTURAL') {
          zpEl.textContent = 'MAP ONLY (NO ZONE ALERT)';
          zpEl.className = 'badge badge-info';
          zdEl.textContent = cand.spatial_in_zone
            ? `Non-structural (${cat.label}) inside ${cand.primary_zone_name || 'zone'} — shown on map, excluded from sensitivity alerts.`
            : `Non-structural (${cat.label}) — shown & filterable on map; does not trigger sensitivity alerts.`;
        } else {
          zpEl.textContent = 'OUTSIDE KANPUR DATASET';
          zpEl.className = 'badge badge-warning';
          zdEl.textContent = 'Coordinates outside Kanpur sensitivity dataset extent; standard ARES fallback triage applied.';
        }
      }
      document.getElementById('sel-cand-id').textContent = cand.candidate_id;
      document.getElementById('sel-cand-area').textContent = `${cand.area_ha} ha (${cand.area_m2.toLocaleString()} m²)`;
      document.getElementById('sel-conf-val').textContent = cand.confidence.toFixed(3);
      document.getElementById('sel-conf-bar').style.width = `${cand.confidence * 100}%`;
      document.getElementById('sel-unc-val').textContent = cand.uncertainty.toFixed(3);
      document.getElementById('sel-unc-bar').style.width = `${cand.uncertainty * 100}%`;

      document.getElementById('sel-local-xy').textContent = `${cand.local_grid.x_meters}m, ${cand.local_grid.y_meters}m`;
      document.getElementById('sel-dist').textContent = `${cand.transit_distance_m.toLocaleString()} m`;
      if (cand.coordinates && cand.coordinates.center_lat) {
        document.getElementById('sel-geodetic').textContent = `${cand.coordinates.center_lat.toFixed(4)}°, ${cand.coordinates.center_lon.toFixed(4)}°`;
      } else {
        document.getElementById('sel-geodetic').textContent = 'N/A';
      }
      document.getElementById('sel-m2').textContent = `${cand.area_m2.toLocaleString()} m²`;

      document.getElementById('sel-ares-act').textContent = cand.ares_recommendation;
      document.getElementById('sel-ares-cost').textContent = cand.ares_cost;
      document.getElementById('sel-ares-cost').className = `badge ${cand.ares_badge}`;
      const impEl = document.getElementById('sel-cand-imp');
      if (impEl) {
        const wGuess = cand.importance_weight !== undefined
          ? Number(cand.importance_weight).toFixed(1)
          : (cat.shortLabel === 'BLD' ? '4.0' : (cat.shortLabel === 'VEH' ? '2.0' : '1.0'));
        impEl.textContent = `w = ${wGuess}`;
      }
      const reasonEl = document.getElementById('sel-ares-reason');
      if (reasonEl) {
        reasonEl.textContent = cand.ares_reason || '';
      }

      drawOverlay();
      if (viewMode === 'map') {
        renderMapDetections();
        if (mapCandidateRects[candId] && liveMap) {
          mapCandidateRects[candId].openPopup();
        }
      }
    }

    function drawOverlay() {
      ctx.clearRect(0, 0, 512, 512);
      const z = db.zones[activeZoneKey];
      const visible = (z.candidates || []).filter(c => matchesChangeFilter(c));
      const denseScene = visible.length > 15;

      visible.forEach((c, idx) => {
        const sx = 512 / (z.image_width || 512);
        const sy = 512 / (z.image_height || 512);
        const [rawXmin, rawYmin, rawXmax, rawYmax] = c.bbox_pixels;
        const xmin = rawXmin * sx;
        const ymin = rawYmin * sy;
        const xmax = rawXmax * sx;
        const ymax = rawYmax * sy;
        const w = xmax - xmin;
        const h = ymax - ymin;
        const isSelected = c.candidate_id === activeCandidateId;
        const cat = getCategoryStyle(c.predicted_change);

        if (isSelected) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 4;
          ctx.strokeRect(xmin, ymin, w, h);
          ctx.fillStyle = cat.fill;
          ctx.fillRect(xmin, ymin, w, h);
        }

        ctx.strokeStyle = c.zone_alert ? '#f97316' : cat.color;
        ctx.lineWidth = isSelected ? 2.4 : (c.zone_alert ? 2.1 : 1.5);
        ctx.strokeRect(xmin, ymin, w, h);

        ctx.fillStyle = c.zone_alert ? '#fdba74' : cat.color;
        ctx.font = isSelected ? 'bold 10px sans-serif' : '10px sans-serif';
        const baseLbl = (!denseScene || isSelected) ? c.candidate_id : `${cat.shortLabel}#${idx + 1}`;
        const lbl = c.zone_alert ? `⚠ ${baseLbl}` : baseLbl;
        ctx.fillText(lbl, xmin, Math.max(ymin - 3, 10));
      });
    }

    function updateView() {
      const swipeCtrl = document.getElementById('swipe-control');
      const heatCtrl = document.getElementById('heat-control');
      const mapStage = document.getElementById('map-stage');
      const viewerStage = document.getElementById('viewer-stage');
      const container = document.getElementById('viewport-canvas-container');

      if (viewMode === 'map') {
        swipeCtrl.style.display = 'none';
        heatCtrl.style.display = 'none';
        if (viewerStage) viewerStage.style.display = 'none';
        if (mapStage) mapStage.style.display = 'block';
        if (container) container.style.height = '600px';
        initLiveMap();
        if (liveMap) {
          setTimeout(() => {
            liveMap.invalidateSize();
            renderMapDetections();
          }, 50);
        }
        return;
      }

      if (mapStage) mapStage.style.display = 'none';
      if (viewerStage) viewerStage.style.display = 'block';
      if (container) container.style.height = '540px';

      const t1Tag = document.getElementById('stage-t1-tag');
      const t2Tag = document.getElementById('stage-t2-tag');
      const zCurStage = db.zones[activeZoneKey];
      if (t1Tag) t1Tag.textContent = `PAST (T1): ${zCurStage ? zCurStage.pre_date : ''}`;
      if (t2Tag) t2Tag.textContent = `PRESENT (T2): ${zCurStage ? zCurStage.post_date : ''}`;

      if (viewMode === 'swipe') {
        swipeCtrl.style.display = 'flex';
        heatCtrl.style.display = 'none';
        divider.style.display = 'block';
        if (t1Tag) t1Tag.style.display = (swipePercent > 8) ? 'block' : 'none';
        if (t2Tag) t2Tag.style.display = (swipePercent < 92) ? 'block' : 'none';

        preLayer.style.display = 'block';
        postLayer.style.display = 'block';
        heatLayer.style.display = 'none';
        maskLayer.style.display = 'none';

        const cut = swipePercent * 5.12;
        postLayer.style.clipPath = `polygon(${cut}px 0, 512px 0, 512px 512px, ${cut}px 512px)`;
        divider.style.left = `${swipePercent}%`;
      } else if (viewMode === 'heatmap') {
        swipeCtrl.style.display = 'none';
        heatCtrl.style.display = 'flex';
        divider.style.display = 'none';
        if (t1Tag) t1Tag.style.display = 'none';
        if (t2Tag) t2Tag.style.display = 'block';

        preLayer.style.display = 'none';
        postLayer.style.display = 'block';
        postLayer.style.clipPath = 'none';
        heatLayer.style.display = 'block';
        heatLayer.style.opacity = heatOpacity;
        maskLayer.style.display = 'none';
      } else if (viewMode === 'detections') {
        swipeCtrl.style.display = 'none';
        heatCtrl.style.display = 'none';
        divider.style.display = 'none';
        if (t1Tag) t1Tag.style.display = 'none';
        if (t2Tag) t2Tag.style.display = 'block';

        preLayer.style.display = 'none';
        postLayer.style.display = 'block';
        postLayer.style.clipPath = 'none';
        heatLayer.style.display = 'none';
        maskLayer.style.display = 'none';
      } else if (viewMode === 't1') {
        swipeCtrl.style.display = 'none';
        heatCtrl.style.display = 'none';
        divider.style.display = 'none';
        if (t1Tag) t1Tag.style.display = 'block';
        if (t2Tag) t2Tag.style.display = 'none';

        preLayer.style.display = 'block';
        postLayer.style.display = 'none';
        heatLayer.style.display = 'none';
        maskLayer.style.display = 'none';
      } else if (viewMode === 't2') {
        swipeCtrl.style.display = 'none';
        heatCtrl.style.display = 'none';
        divider.style.display = 'none';
        if (t1Tag) t1Tag.style.display = 'none';
        if (t2Tag) t2Tag.style.display = 'block';

        preLayer.style.display = 'none';
        postLayer.style.display = 'block';
        postLayer.style.clipPath = 'none';
        heatLayer.style.display = 'none';
        maskLayer.style.display = 'none';
      }

      drawOverlay();
    }

    function setupEventListeners() {
      document.querySelectorAll('.mode-tab').forEach(btn => {
        btn.onclick = () => {
          setViewMode(btn.dataset.mode);
        };
      });

      const swipeRange = document.getElementById('swipe-range');
      swipeRange.oninput = (e) => {
        swipePercent = e.target.value;
        document.getElementById('swipe-val').textContent = `${swipePercent}%`;
        updateView();
      };

      const heatRange = document.getElementById('heat-range');
      heatRange.oninput = (e) => {
        heatOpacity = e.target.value / 100.0;
        document.getElementById('heat-val').textContent = `${e.target.value}%`;
        heatLayer.style.opacity = heatOpacity;
      };

      overlayCanvas.onclick = (e) => {
        const rect = overlayCanvas.getBoundingClientRect();
        const zClick = db.zones[activeZoneKey];
        const imgW = (zClick && zClick.image_width) ? zClick.image_width : 512;
        const imgH = (zClick && zClick.image_height) ? zClick.image_height : 512;
        const x = (e.clientX - rect.left) * (imgW / rect.width);
        const y = (e.clientY - rect.top) * (imgH / rect.height);

        const z = db.zones[activeZoneKey];
        for (const c of z.candidates) {
          const [xmin, ymin, xmax, ymax] = c.bbox_pixels;
          if (x >= xmin && x <= xmax && y >= ymin && y <= ymax) {
            selectCandidate(c.candidate_id);
            break;
          }
        }
      };

      document.getElementById('cand-search').oninput = (e) => {
        const term = e.target.value.toLowerCase();
        const z = db.zones[activeZoneKey];
        const filtered = (z.candidates || []).filter(c =>
          matchesChangeFilter(c) && c.candidate_id.toLowerCase().includes(term)
        );
        renderCandidatesList(filtered);
        const countEl = document.getElementById('cand-count');
        if (countEl) countEl.textContent = filtered.length;
      };
    }

    function _inferWeightLabel(c) {
      if (c.importance_weight !== undefined) return Number(c.importance_weight).toFixed(1);
      const cat = getCategoryStyle(c.predicted_change);
      return cat.shortLabel === 'BLD' ? '4.0' : (cat.shortLabel === 'VEH' ? '2.0' : '1.0');
    }

    function filterAresPageLedger() {
      const z = db.zones[activeZoneKey];
      const tbody = document.getElementById('ares-page-ledger-tbody');
      const filterEl = document.getElementById('ares-filter-action');
      if (!z || !tbody) return;
      const wanted = filterEl ? filterEl.value : 'ALL';

      const rows = [];
      (z.candidates || []).forEach(c => {
        const actKey = String(c.ares_recommendation || 'NONE').split(' ')[0];
        if (wanted !== 'ALL' && actKey !== wanted) return;
        const cat = getCategoryStyle(c.predicted_change);
        rows.push(`
          <tr style="cursor: pointer;" onclick="selectCandidate('${c.candidate_id}'); switchPage('page-operations');">
            <td><strong style="color: var(--accent-blue);">${c.candidate_id}</strong></td>
            <td><span class="badge" style="font-size:10px;${cat.badgeStyle}">${cat.shortLabel}</span> ${c.predicted_change || 'change'}</td>
            <td>${Number(c.area_m2 || 0).toLocaleString()} m²</td>
            <td>${Number(c.confidence || 0).toFixed(3)}</td>
            <td>${Number(c.uncertainty || 0).toFixed(3)}</td>
            <td>w = ${_inferWeightLabel(c)}</td>
            <td><span class="badge ${c.ares_badge}">${c.ares_recommendation}</span></td>
            <td>${c.ares_cost}</td>
            <td style="color: var(--text-muted); max-width: 340px;">${c.ares_reason || 'Evaluated by ARES return-reserve policy.'}</td>
          </tr>
        `);
      });
      tbody.innerHTML = rows.length
        ? rows.join('')
        : '<tr><td colspan="9" style="color: var(--text-muted); padding: 14px;">No candidates match the selected action filter.</td></tr>';
    }

    function refreshMultiPagePanels() {
      const z = db.zones[activeZoneKey];
      if (!z) return;
      const cands = z.candidates || [];
      const payload = lastZonePayloads[activeZoneKey];
      const rep = (payload && payload.ares_report) ? payload.ares_report : (z.mission_summary || {});

      const totalHa = cands.reduce((s, c) => s + Number(c.area_ha || 0), 0);
      const meanConf = cands.length ? (cands.reduce((s, c) => s + Number(c.confidence || 0), 0) / cands.length) : 0;
      const policyStr = rep.policy_id || 'B2';

      const kpiCnt = document.getElementById('kpi-ops-count');
      const kpiHa = document.getElementById('kpi-ops-ha');
      const kpiConf = document.getElementById('kpi-ops-conf');
      const kpiPol = document.getElementById('kpi-ops-policy');
      if (kpiCnt) kpiCnt.textContent = String(cands.length);
      if (kpiHa) kpiHa.textContent = `${totalHa.toFixed(2)} ha`;
      if (kpiConf) kpiConf.textContent = meanConf.toFixed(2);
      if (kpiPol) kpiPol.textContent = policyStr;

      const zTitle = document.getElementById('ares-page-zone-name');
      if (zTitle) zTitle.textContent = `${z.name} (${z.pre_date} -> ${z.post_date})`;

      const aPol = document.getElementById('ares-kpi-policy');
      const aSafe = document.getElementById('ares-kpi-safe');
      const aBatt = document.getElementById('ares-kpi-batt');
      const aEng = document.getElementById('ares-kpi-energy');
      const aInsp = document.getElementById('ares-kpi-inspected');
      const aDef = document.getElementById('ares-kpi-deferred');
      const aCls = document.getElementById('ares-kpi-classes');

      if (aPol) aPol.textContent = policyStr;
      if (aSafe) aSafe.textContent = `Safe Return: ${(rep.safe_return_completed === false) ? 'NO' : 'YES'}`;
      if (aBatt) {
        aBatt.textContent = rep.final_battery_wh !== undefined
          ? `${Number(rep.final_battery_wh).toFixed(2)} / ${Number(rep.initial_battery_wh || 18).toFixed(2)} Wh`
          : '18.00 Wh Budget';
      }
      if (aEng) {
        const spent = rep.total_energy_spent_actions_joules !== undefined ? Number(rep.total_energy_spent_actions_joules).toLocaleString() : '—';
        aEng.textContent = `${spent} J spent on verification`;
      }

      let nRec = 0, nStr = 0, nHum = 0, nNon = 0, nDef = 0;
      let nVeh = 0, nBld = 0, nOth = 0;
      cands.forEach(c => {
        const act = String(c.ares_recommendation || 'NONE').split(' ')[0];
        if (act === 'RECAPTURE') nRec++;
        else if (act === 'STRONGER_MODEL') nStr++;
        else if (act === 'HUMAN_REVIEW') nHum++;
        else if (act === 'DEFERRED') nDef++;
        else nNon++;

        const sl = getCategoryStyle(c.predicted_change).shortLabel;
        if (sl === 'VEH') nVeh++;
        else if (sl === 'BLD') nBld++;
        else nOth++;
      });

      if (aInsp) aInsp.textContent = `${cands.length - nDef} / ${cands.length}`;
      if (aDef) aDef.textContent = `${nDef} deferred to preserve reserve`;
      if (aCls) aCls.textContent = `${nVeh} / ${nBld} / ${nOth}`;

      const barsBox = document.getElementById('ares-action-bars');
      if (barsBox) {
        const denom = Math.max(1, cands.length);
        const mkBar = (label, count, color) => {
          const pct = Math.round((100 * count) / denom);
          return `
            <div>
              <div style="display:flex; justify-content:space-between; margin-bottom:3px; font-size:11px;">
                <span>${label}</span><span><b>${count}</b> (${pct}%)</span>
              </div>
              <div style="height:7px; background:#091020; border-radius:4px; overflow:hidden;">
                <div style="height:100%; width:${pct}%; background:${color}; border-radius:4px;"></div>
              </div>
            </div>
          `;
        };
        barsBox.innerHTML = [
          mkBar('RECAPTURE (UAV Flight)', nRec, '#f43f5e'),
          mkBar('STRONGER_MODEL (Compute)', nStr, '#fbbf24'),
          mkBar('HUMAN_REVIEW (Analyst)', nHum, '#38bdf8'),
          mkBar('NONE (Low Uncertainty)', nNon, '#34d399'),
          mkBar('DEFERRED (Reserve Guard)', nDef, '#94a3b8')
        ].join('');
      }

      filterAresPageLedger();
    }

    function renderCorridorsTable() {
      const tbody = document.getElementById('corridors-tbody');
      tbody.innerHTML = '';
      for (const [key, z] of Object.entries(db.zones)) {
        const totalHa = z.candidates.reduce((sum, c) => sum + c.area_ha, 0).toFixed(2);
        const ares = z.mission_summary || {};
        const tr = document.createElement('tr');
        tr.style.cursor = 'pointer';
        tr.onclick = () => { switchCorridor(key); switchPage('page-operations'); };
        tr.innerHTML = `
          <td><strong style="color: var(--accent-blue);">${key}</strong></td>
          <td>${z.name}</td>
          <td>${z.pre_date} -> ${z.post_date}</td>
          <td><span class="badge badge-info">${z.candidates.length} targets</span></td>
          <td>${totalHa} ha</td>
          <td>${ares.policy_id || 'B2'}</td>
          <td><span class="badge badge-success"><i class="fa-solid fa-shield"></i> Yes</span></td>
        `;
        tbody.appendChild(tr);
      }
    }

    window.onload = init;
  </script>
</body>
</html>"""
