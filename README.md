# 🛰️ ORBITRA ⚡

<div align="center">

## **THE ENERGY-AWARE SATELLITE-TO-DRONE CHANGE VERIFICATION ENGINE**

### *See the change. Match the zone. Size the uncertainty. Spend energy like it matters.*

![Status](https://img.shields.io/badge/STATUS-END--TO--END%20INTEGRATED-00a878?style=for-the-badge)
![Schema](https://img.shields.io/badge/CONTRACT-SCHEMA%20v1.0.0-0284c7?style=for-the-badge)
![Tests](https://img.shields.io/badge/TESTS-144%2F144%20PASSING-10b981?style=for-the-badge)
![Simulation](https://img.shields.io/badge/UAV%20FLIGHT-SIMULATED-7857ff?style=for-the-badge)

**ORBITRA couples multi-model orbital change detection (`SatQuery`) and real Indian geospatial sensitivity-zone matching with battery-constrained autonomous UAV decision scheduling (`ARES`).**

### *When UAV battery is limited, what deserves a physical flight—and can the drone still get home safely?*

</div>

---

## 🌍 SYSTEM OVERVIEW & COMPLETE WORKFLOW

Wide-area satellite imagery can detect ground changes across entire cities, but raw detections contain seasonal vegetation shifts, shadow artifacts, and permitted urban construction. Sending a drone (`UAV`) everywhere wastes battery and violates airspace limits.

ORBITRA solves this in a **5-stage pipeline**:

```mermaid
flowchart LR
    A["🛰️ Imagery Input<br/>Esri Wayback 0.5m / Sentinel-2 10m / Upload"] --> B["🔎 SatQuery Vision Engine<br/>Hybrid VHR / Two-Stage / Siamese U-Net"]
    B --> C["📐 Calibration & Georeferencing<br/>Platt ECE 0.0557 · Entropy · WGS-84"]
    C --> D["🛡️ Kanpur Sensitivity Zones<br/>441 Real OSM / Esri India Polygons"]
    D -->|"Vehicle / Grass"| E1["🗺️ Map View Only<br/>0 J · No Zone Alert"]
    D -->|"Building Outside Zones"| E2["✅ Clear / Suitable Area<br/>0 J · Flight Skipped"]
    D -->|"Building Inside Restricted Zone"| F["⚡ ARES Policy Engine<br/>Policies B0-B4 · Importance 2.0x-2.5x"]
    F -->|"Battery + Return Reserve OK"| G["🚁 RECAPTURE<br/>Simulated UAV Sortie"]
    F -->|"Battery Tight"| H["🧠 STRONGER_MODEL / HUMAN_REVIEW / DEFERRED"]
    G -.->|"Strict Reserve Guardrail"| I["🏠 Safe Return Home"]
```

- **SatQuery asks:** *Where did structural change occur, how certain is it, and does it overlap a restricted sensitivity zone?*
- **ARES asks:** *Given the legal zone priority, uncertainty, action energy costs, and protected return reserve, should we fly the drone, run heavier compute, escalate for review, clear it at `0 J`, or defer?*

---

## 🏗️ DUAL-ENGINE ARCHITECTURE

### 1. 🔎 `SatQuery` — Vision, Calibration & Spatial Sensitivity Engine
- **Live & Offline Imagery Acquisition:**
  - **Esri World Imagery Wayback (`0.5m–1.2m` sub-meter):** Historical orthophoto pairs cropped to any user-drawn AOI (with 24h local catalog cache & tile retry).
  - **ESA Sentinel-2 L2A (`10m` native):** Automatic Planetary Computer STAC fallback under cloud-cover filtering, plus 4 cached Indian corridors (`Kanpur`, `Delhi NCR`, `Bengaluru`, `Chennai`) and custom `T1`/`T2` browser uploads.
- **5 Vision Detection Modes:** `hybrid_enhanced` *(default)*, `two_stage_routing`, `finetuned_vhr`, `deep_siamese`, and `baseline`.
- **Calibrated Confidence & Uncertainty:** L2-regularized Newton-Raphson IRLS Platt scaling (`ECE = 0.0557`, `Brier = 0.1767`) + binary Shannon entropy $u_i \in [0, 1]$.
- **Georeferencing & GIS Exports:** Sub-pixel co-registration, WGS-84 ellipsoidal projection, OGC GeoTIFF, and RFC 7946 GeoJSON exports.

### 2. 🛡️ Real Kanpur Sensitivity Zones (`SatQuery/data/sensitivity_zones_kanpur.geojson`)
Loaded from genuine **OpenStreetMap (ODbL) / Esri India Living Atlas** boundaries (**441 real polygons**, zero synthetic geometry):

| Zone Category | Polygons in Kanpur | Restriction Level | Importance Multiplier | Examples in Dataset |
| :--- | :---: | :--- | :---: | :--- |
| `defence_buffer` | 36 | `PROHIBITED` | `2.5×` | *Central Ordnance Depot Kanpur*, *Kanpur Chakeri Airport*, Cantonment |
| `government_land` | 180 | `PROHIBITED` / `RESTRICTED` | `2.2×` / `1.6×` | Government offices, courts, police, municipal reserves |
| `river_floodplain` | 161 | `PROHIBITED` | `2.0×` | Ganga river corridor, lakes, reservoirs, waterbodies |
| `forest_ecosensitive` | 56 | `PROHIBITED` | `2.0×` | Forest & woodland reserves |
| `protected_reserve` | 8 | `PROHIBITED` | `2.0×` *(1.5× default)* | Protected conservation & wetland zones |

**Zone Separation Rules:**
- **Vehicles & Grass/Vegetation (`MAP_ONLY_NON_STRUCTURAL`):** Displayed and filterable on the map (`All Changes | Buildings | Vehicles | Grass / Veg | Zone Alerts`), **never** trigger sensitivity-zone alerts (`0 J`).
- **Buildings Outside Kanpur Zones (`CLEAR_SUITABLE_CONSTRUCTION`):** Cleared as permitted construction (`0 J`), preserving drone battery.
- **Buildings Inside Restricted Zones (`ILLEGAL_ZONE_ALERT` / `RESTRICTED_ZONE_ALERT`):** Boosted importance (`w = 4.0 × multiplier`) and routed to ARES.

### 3. ⚡ `ARES` — Energy Modelling & Policy Engine
- **Internal Joules Accounting (`1 Wh = 3,600 J`):** Default modeled kinematics (`DroneEnergyParameters`, tagged `ASSUMED`): `12.0 m/s` cruise speed, `180 W` cruise power, `220 W` hover power, `450 J` capture, `350 J` onboard compute, `120 J` comms.
- **Protected Return-Reserve Guardrail:** Evaluates post-action return energy to home base plus a `20%` uncertainty allowance ($k=2, 10\%$ CoV) and `1,200 J` wind margin (`ReturnReserveConfig`).
- **5 Decision Policies (`B0–B4`):**

| Policy | Strategy | Selection Rule | Best For |
| :--- | :--- | :--- | :--- |
| **`B0` · Fixed Pass** | Sequential baseline | Processes candidates in input order | Baseline benchmark |
| **`B1` · Uncertainty First** | Highest ambiguity | Prioritizes highest Shannon entropy $u_i$ | Clearing most uncertain targets |
| **`B2` · Adaptive Computation** *(Default)* | Rule-based multi-action | Ranks by $w \cdot u$; picks `NONE`, `STRONGER_MODEL`, `RECAPTURE`, or `HUMAN_REVIEW` | Balanced live triage & compute savings |
| **`B3` · Joint Policy** | Global 2D optimizer | Maximizes $(w \cdot u \cdot r_a) / E_a$ over all `(candidate, action)` pairs | Global multi-modal utility optimization |
| **`B4` · Greedy Benefit/Energy** | Pure UAV spatial dispatch | `RECAPTURE` only; maximizes benefit per Joule from current UAV position | Physical drone routing & reserve demos |

---

## 🔗 THE HANDOFF CONTRACT (`v1.0.0`)

`SatQuery` and `ARES` communicate through a strict Pydantic `v1.0.0` schema (`extra='forbid'`, UTC ISO-8601 timestamps, mandatory `local_grid` ENU coordinates, and Shannon entropy consistency validation):

| `SatQuery` supplies | `ARES` validates and adds |
| :--- | :--- |
| `candidate_id`, `image_pair_id`, `timestamp` (`UTC`) | Decoupled `importance_weight` (`ImportanceScorer` + zone multiplier) |
| `predicted_change`, `confidence` ($p_i$), `uncertainty` ($u_i$) | `status` (`PENDING`, `INSPECTED`, `DEFERRED`, `SKIPPED`) |
| `region.local_grid` (`x_meters`, `y_meters`, `z_meters`) & `WGS-84` | `assigned_action`, `estimated_benefit`, `estimated_energy_joules` |
| Spatial sensitivity match (`zone_alert`, `legal_status`, `matched_zones`) | `reserve_feasible` check & explainable `DecisionLedger` audit log |

---

## 📊 VISION MODELS & CALIBRATION PERFORMANCE

| Model Mode | Description | Strengths |
| :--- | :--- | :--- |
| **`hybrid_enhanced`** *(Best Overall)* | Dual-checkpoint ResNet-34 CBAM Siamese (`best_siamese_finetuned_vhr.pth` + `best_siamese_model.pth`) + 4-TTA + structural/vehicle salience | Highest accuracy on buildings, vehicles & roof changes; resists lighting/grass shifts |
| **`two_stage_routing`** | Fast Stage-1 `baseline` scan -> ARES escalation -> Stage-2 `hybrid_enhanced` on uncertain crops only | Saves compute (`< 100%` pixels evaluated) |
| **`finetuned_vhr`** | Single fine-tuned VHR ResNet-34 CBAM Siamese (`CDD_Real`) | High-resolution real aerial/satellite textures |
| **`deep_siamese`** | Base ResNet-34 CBAM Siamese (`LEVIR-CD` building checkpoint) | Large structural building footprints |
| **`baseline`** | Spectral difference + Sobel gradient (no neural network) | Ultra-fast (`~3–20 ms`), zero GPU needed |

**Measured Evaluation Benchmarks (`evaluate_vision_pipeline.py`):**
- **Classical Baseline:** `68.0%` Pixel F1 · `51.5%` Pixel IoU · `50.0%` Region F1
- **Deep Siamese ResNet-34:** **`87.2%` Pixel F1** · **`77.2%` Pixel IoU** · **`75.0%` Region F1**
- **Confidence Calibration (Held-Out Split, N=600):** **`ECE = 0.0557`** (`< 0.10` PASS) · **`Brier = 0.1767`**

---

## 🚀 QUICK START

### 1. Install Dependencies
```powershell
pip install -r SatQuery/requirements.txt
```

### 2. Launch the Live 4-Page Mission Control Dashboard
```powershell
python SatQuery/examples/launch_orbitra_ui.py
```
Opens **`http://127.0.0.1:8000/SatQuery/exports/visualizations/orbitra_mission_dashboard.html`** featuring:
- **Operations & Live Map:** Pan anywhere, draw AOI, compare historical Esri Wayback (`0.5–1m`) vs Sentinel-2 (`10m`), toggle **Kanpur Sensitivity Zones**, and filter by **`All Changes` | `Buildings` | `Vehicles` | `Grass / Veg` | `Zone Alerts`**.
- **ARES Triage & Energy:** Interactive policy ledger, energy breakdown, and sensitivity separation counts.
- **Models & Calibration:** Reliability diagram (`ECE = 0.0557`) and dual-checkpoint architecture breakdown.
- **Upload & GIS Hub:** Custom `T1`/`T2` image upload, GeoJSON/GeoTIFF exports, and policy controls.

### 3. Run Automated Test Suites
```powershell
python -m unittest discover -s ARES/tests -t ARES -v
python -m unittest discover -s SatQuery/tests -t SatQuery -v
```
*(Verified: `ARES/tests` **74/74 passing**, `SatQuery/tests` **70/70 passing**).*

---

## 📁 REPOSITORY MAP

- [`SatQuery/`](SatQuery/README.md) — imagery fetchers, vision detectors, Platt calibration, georeferencing, Kanpur sensitivity zones, live HTTP server, and dashboard generator.
- [`ARES/`](ARES/README.md) — Joules energy model, return-reserve guardrail, decoupled importance scoring, policies `B0–B4`, discrete-event simulator, and matched-budget benchmarks.
- [`README.md`](README.md) — this system overview and architecture reference.

## 🧪 SCIENTIFIC INTEGRITY & BOUNDARIES

- **Real / Measured:** Sentinel-2 L2A & Esri Wayback imagery, Kanpur OpenStreetMap (ODbL) sensitivity polygons, PyTorch neural inference, calibration ECE/Brier metrics, and WGS-84 georeferencing.
- **Simulated / Assumed:** UAV flight power (`180 W` / `220 W`), speed (`12 m/s`), `RECAPTURE` / `STRONGER_MODEL` / `HUMAN_REVIEW` energy costs and uncertainty reductions, and return-reserve wind margins are software simulation models tagged `ASSUMED` / `SIMULATED` — no physical drone is flown by this software.

---

<div align="center">

### **ORBITRA**
#### *From orbital clues to energy-smart decisions.*

**Find the signal. Match the zone. Spend with intent. Keep the way home in reserve.**

</div>
