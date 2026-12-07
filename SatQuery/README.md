# 🛰️ SatQuery

**Owner:** Computer Vision & Image Processing Lead (Aditya)  
**System:** ORBITRA  
**Status:** Milestone 6 Complete | Interface Promoted to `v1.0.0` (Joint Sign-Off by SatQuery & ARES Leads)  

SatQuery is responsible for satellite image processing and computer vision within ORBITRA. It turns bi-temporal satellite image inputs into structured, georeferenced, versioned candidate change records with calibrated confidence and quantified uncertainty for consumption by the **ARES** decision engine.

---

## 🏗️ Architecture & Modules

```
SatQuery/
├── README.md                          # Module documentation & running implementation log
├── docs/
│   ├── DATASET_AUDIT.md               # Gate 1 dataset audit (MAHCD vs LEVIR-CD/OSCD), licenses, limits
│   ├── EVALUATION_REPORT.md           # Held-out calibration ECE/Brier & vision benchmark report
│   ├── FINAL_TECHNICAL_REPORT.md      # Full SatQuery system & mathematical documentation
│   ├── GIS_INTEGRATION_GUIDE.md       # QGIS / ArcGIS GeoTIFF & GeoJSON workflow
│   ├── INDIAN_MISSION_GALLERY.md      # Multi-zone Indian satellite mission gallery
│   └── INTERFACE_SPECIFICATION.md     # Agreed v1.0.0 schema specification & math
├── data/
│   ├── sensitivity_zones_kanpur.geojson # 441 real Kanpur OSM/Esri India sensitivity polygons
│   ├── india_scenes/                  # Cached Sentinel-2 L2A pairs (Kanpur, Delhi, Bengaluru, Chennai)
│   └── zoomed_real_scenes/            # High-res zoomed Indian corridor test scenes
├── satquery/
│   ├── schemas/
│   │   └── candidate_record.py        # Strict Pydantic model (extra='forbid', UTC ISO-8601, local_grid)
│   ├── data/
│   │   ├── dataset.py                 # LEVIR-CD & OSCD loader, pair validation, spatial alignment check
│   │   ├── live_map_fetcher.py        # Esri Wayback (0.5-1.2m) + Sentinel-2 STAC live AOI imagery fetcher
│   │   ├── dashboard_generator.py     # 4-page interactive Mission Control HTML generator
│   │   ├── india_satellite_data.py    # Automated STAC Sentinel-2 imagery loader over Indian corridors
│   │   ├── image_resolver.py          # Candidate image_pair_id raster resolver
│   │   └── synthetic_sample_data.py   # Self-contained reproducible benchmark scenes
│   ├── models/
│   │   ├── checkpoint_loader.py       # Safe checkpoint inspector & weight parser (*.pth)
│   │   ├── classifier.py              # Semantic change classifier (building, vehicle, grass/other)
│   │   ├── siamese_unet.py            # Deep Siamese ResNet-34 with CBAM Spatial-Temporal Attention
│   │   └── trainer.py                 # Fine-tuning trainer (Focal-BCE + Soft Dice)
│   ├── vision/
│   │   ├── hybrid_detector.py         # Calibrated dual-checkpoint VHR + vehicle/structural detector
│   │   ├── deep_detector.py           # High-precision deep change detector (PyTorch & fallback)
│   │   ├── detector.py                # Multi-scale differential change detector & continuous heatmap
│   │   ├── candidate_generator.py     # Contour extraction, min-area filter, pixel bbox & georeferencing
│   │   ├── georeferencing.py          # Pixel <-> Local Grid (ENU) <-> Geodetic (WGS-84) transforms
│   │   ├── calibration.py             # Newton-Raphson IRLS Platt scaling, ECE, Brier, Shannon entropy
│   │   ├── sensitivity_zones.py       # GeoJSON spatial matcher & legal/clear candidate separation
│   │   └── gis_export.py              # OGC GeoTIFF (EPSG:4326) & RFC 7946 GeoJSON exporter
│   ├── evaluation/
│   │   └── metrics.py                 # Precision, Recall, F1, IoU, candidate region matching
│   ├── pipeline.py                    # Master pipeline orchestrator & JSON exporter
│   └── web_server.py                  # Live HTTP server (/api/analyze, /api/analyze_aoi, /api/sensitivity_zones)
├── examples/
│   ├── launch_orbitra_ui.py           # Launch live Mission Control web server & UI
│   ├── download_kanpur_sensitivity_zones.py # Download real Kanpur GeoJSON from Esri India / OSM
│   ├── generate_dashboard.py          # Compile standalone HTML dashboard
│   ├── run_india_pipeline.py          # CLI runner for 4 Indian corridors
│   ├── evaluate_vision_pipeline.py    # Vision + calibration benchmark runner
│   └── end_to_end_integration.py      # SatQuery -> ARES joint integration runner
└── tests/                             # 70 automated unit & integration tests
```

### Runtime Flow (Live Map + Two-Stage Routing + Sensitivity Triage)

```mermaid
flowchart TD
    M["Live Map AOI / Custom T1-T2"] --> F["LiveMapImageryFetcher<br/>Esri Wayback 0.5m-1.2m or Sentinel-2 10m"]
    F --> D{"Model Mode"}
    D -->|"hybrid_enhanced / deep / baseline"| P["SatQueryPipeline<br/>Detect + Calibrate + Georeference"]
    D -->|"two_stage_routing"| S1["Stage 1: Fast Baseline Scan"]
    S1 --> A1["ARES Escalation Check"]
    A1 -->|"STRONGER_MODEL Crops"| S2["Stage 2: Hybrid VHR on Crops"]
    S2 --> P
    P --> SZ["SensitivityZoneMatcher<br/>441 Real Kanpur Polygons"]
    SZ -->|"Vehicle / Grass"| MO["MAP_ONLY_NON_STRUCTURAL (0 J)"]
    SZ -->|"Building Outside Zones"| CL["CLEAR_SUITABLE_CONSTRUCTION (0 J)"]
    SZ -->|"Building Inside Restricted Zone"| AR["ARES Policy B0-B4 Triage"]
```

---

## 🎯 Key Principles & Implementations

1. **Gate 1 Dataset Audit & Benchmark Selection:**
   - Evaluated **MAHCD** (Wang et al., 2025) and executed the synopsis Gate 1 stop/pivot recommendation due to third-party file hosting, lack of standard open-source license, and absence of multi-epoch repeated UAV verification data.
   - Anchored vision baseline on the open, standardized **LEVIR-CD** benchmark ($0.5\text{ m/pixel}$ bitemporal satellite imagery, building changes, train/val/test splits) and **OSCD** (Sentinel-2 multispectral pairs).
   - **Simulation Boundary:** Real satellite imagery drives change detection and vision evaluation; all UAV flight kinematics, sensor recapture, and reviewer actions are treated as **simulation** (`SIMULATED` / `ASSUMED`) within ARES.

2. **Georeferencing & Spatial Mathematics (`satquery/vision/georeferencing.py`):**
   - **Tile Anchor Assumption:** Image pixel $(0, 0)$ is located at local metric coordinate $(X_{\text{tile}}, Y_{\text{tile}})$ relative to mission home base $[0, 0, 0]$ ($39.900000^\circ\text{N}, 116.400000^\circ\text{E}, 0.0\text{ m}$).
   - **Axes Alignment:** Pixel column index $u$ aligns with Eastward $+x$ meters; pixel row index $v$ aligns with Northing $+y$ meters.
   - **Ground Sampling Distance (GSD):** $0.5\text{ m/pixel}$ on both axes ($\text{GSD}_x = \text{GSD}_y = 0.5$).
   - **Geodetic Conversion:** Local ENU metric offsets are projected to WGS-84 decimal degrees using meridional and parallel radii of curvature at mission latitude, labeled explicitly as a local approximation for tactical UAV ranges ($< 15\text{ km}$).
   - **Reconciled Sample Coordinates:**
     - Bounding Box: $[128, 160, 212, 244]$
     - Centroid: $u_c = 170\text{ px}, v_c = 202\text{ px}$
     - Local Grid: $x = 245.5\text{ m}$ East, $y = 318.0\text{ m}$ North, $z = 50.0\text{ m}$ Altitude AGL
     - Geodetic: $\text{center\_lat} = 39.902864^\circ\text{N}$, $\text{center\_lon} = 116.402875^\circ\text{E}$

3. **Confidence Calibration & Uncertainty Quantification (`satquery/vision/calibration.py`):**
   - **Calibrated Probability ($p_i \in [0.0, 1.0]$):** Calibrated via Platt scaling (logistic regression) fitted strictly on the validation split.
   - **Held-Out Evaluation:** Expected Calibration Error (ECE), Brier Score, and Maximum Calibration Error (MCE) are evaluated strictly on a separate held-out test split, ensuring no data leakage.
   - **Uncertainty ($u_i \in [0.0, 1.0]$):** Quantified as normalized binary Shannon entropy:
     $$u_i = -\left[ p_i \log_2(p_i) + (1 - p_i) \log_2(1 - p_i) \right]$$
     where $u_i = 1.0$ at maximum ambiguity ($p_i = 0.5$) and $u_i \to 0.0$ when the detector is decisive ($p_i \to 0.0$ or $p_i \to 1.0$).

4. **Strict Schema Contract & ARES Ingestion (`satquery/schemas/candidate_record.py`):**
   - Implements agreed `v1.0.0-provisional` schema.
   - Enforces `local_grid` as strictly required (for ARES flight energy calculations).
   - Enforces timezone-aware UTC ISO-8601 timestamps.
   - Rejects unrecognized/extra fields (`extra='forbid'`), maintaining clean field boundaries between SatQuery (vision) and ARES (decision/energy).

---

## 🧪 Benchmark Vision Metrics & Results

Evaluated across the 8-scene benchmark (`evaluate_vision_pipeline.py`, $\tau_{\text{IoU}} = 0.50$, $N=600$ held-out calibration samples):

| Model / Metric | Measured Value | Operational Meaning |
| --- | --- | --- |
| **Baseline Aggregate** | **68.0% F1** · **51.5% IoU** · **50.0% Reg F1** | Classical spectral + Sobel differential detector (`~3.6 ms/scene`) |
| **Deep Siamese ResNet-34** | **87.2% F1** · **77.2% IoU** · **75.0% Reg F1** | PyTorch ResNet-34 CBAM Siamese U-Net (`+25.7%` IoU over baseline) |
| **Held-Out Calibrated ECE** | **0.0557** *(vs 0.1317 uncalibrated)* | Passed `< 0.10` calibration gate via Newton-Raphson IRLS Platt scaling |
| **Held-Out Brier Score** | **0.1767** | Mean squared probability calibration error on held-out split |

### Available Detection Modes (`web_server.py`)
- **`hybrid_enhanced` (Default / Best Overall):** Dual-checkpoint gated consensus (`best_siamese_finetuned_vhr.pth` + `best_siamese_model.pth`) + 4-TTA + calibrated weights + illumination-normalized vehicle & structural salience.
- **`two_stage_routing`:** Stage-1 fast baseline scan -> ARES escalation -> Stage-2 `hybrid_enhanced` on uncertain crops only (`< 100%` pixels computed).
- **`finetuned_vhr`:** Single fine-tuned VHR ResNet-34 CBAM Siamese U-Net (`CDD_Real`).
- **`deep_siamese`:** Base ResNet-34 CBAM Siamese building model.
- **`baseline`:** Fast differential + Sobel classical baseline.

---

## 🛡️ Kanpur Sensitivity Zones & Live Map Dashboard

- **Real Geospatial Dataset (`SatQuery/data/sensitivity_zones_kanpur.geojson`):** 441 genuine **OpenStreetMap (ODbL) / Esri India Living Atlas** polygons across Kanpur Nagar & Kanpur Dehat (`180` government/public land, `161` river/floodplain, `56` forest/eco-sensitive, `36` defence/airport buffers including Kanpur Cantonment & Chakeri Airport, `8` protected reserves).
- **UI Filtering & Separation:** Interactive map/canvas filter tabs (`All Changes` | `Buildings` | `Vehicles` | `Grass / Veg` | `Zone Alerts`) and `Zones` polygon toggle. Vehicles and grass/vegetation never trigger sensitivity-zone alerts (`0 J`); outside-zone buildings inside Kanpur are cleared as `CLEAR_SUITABLE_CONSTRUCTION` (`0 J`).
- **Launch Live 4-Page Mission Control Server:**
  ```powershell
  python SatQuery/examples/launch_orbitra_ui.py
  ```
  Serves `http://127.0.0.1:8000` with endpoints `/api/health`, `/api/sensitivity_zones?bbox=...`, `/api/analyze`, and `/api/analyze_aoi`.

---

## 📦 Dependencies & Setup

Install required Python dependencies from repository root:
```powershell
pip install -r SatQuery/requirements.txt
```
Dependencies declared in `SatQuery/requirements.txt`:
- `numpy>=1.24.0` (Array computing)
- `opencv-python-headless>=4.8.0` (Image processing & morphological filtering)
- `pydantic>=2.0.0` (Strict schema contract validation)
- `scikit-learn>=1.3.0` (Platt scaling logistic regression)
- `scipy>=1.10.0` (Sub-pixel 2D phase correlation & optimization)
- `pillow>=9.5.0` (Raster encoding & visual montage generation)

*(Note: `SatQuery/satquery/vision/calibration.py` includes a zero-dependency pure-NumPy Platt scaling fallback, ensuring graceful execution even if `scikit-learn` is not yet installed).*

---

## 🚀 How to Run

### Run SatQuery Unit & Integration Tests
From repository root:
```powershell
python -m unittest discover -s SatQuery/tests -v
```

### Run SatQuery End-to-End Pipeline Demo
```powershell
python -m SatQuery.satquery.pipeline
```
This generates benchmark satellite pairs, runs baseline change detection, extracts connected candidate regions, classifies change types, computes calibrated confidence and uncertainty, georeferences the regions, and exports `SatQuery/exports/sample_candidates.json`.

### Run Real Indian Satellite Mission (Kanpur, Bengaluru, Delhi, Chennai)
```powershell
# Run change verification on real Sentinel-2 imagery over Kanpur / Bhauti (UP) under B3 Joint Policy
python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B3

# Run on Bengaluru Electronic City IT corridor under B1 Uncertainty-First Policy
python SatQuery/examples/run_india_pipeline.py --zone bengaluru_tech --policy B1

# Run on Delhi NCR or Chennai Industrial Corridor
python SatQuery/examples/run_india_pipeline.py --zone delhi_ncr --policy B3
python SatQuery/examples/run_india_pipeline.py --zone chennai_sriperumbudur --policy B1
```
This loads genuine bi-temporal Sentinel-2 optical imagery across Indian coordinates (e.g. 2021 vs 2023 over Kanpur or 2022 vs 2024 over Bengaluru), runs sub-pixel spatial co-registration, detects changes, produces georeferenced candidate change records with real geodetic coordinates, saves a 4-panel visual montage to `SatQuery/exports/visualizations/`, and executes the mission in ARES under the return-reserve guardrail.

### Run Comprehensive Vision Pipeline Evaluation & Failure Analysis
```powershell
python SatQuery/examples/evaluate_vision_pipeline.py
```
This evaluates the pipeline against benchmark scenes with ground truth at region IoU $\tau_{\text{IoU}} = 0.50$, computes precision, recall, F1, IoU, held-out ECE and Brier calibration metrics, categorizes failure modes (shadow displacement, seasonal drying, sub-pixel contrast boundaries), and updates `SatQuery/docs/EVALUATION_REPORT.md` and `SatQuery/exports/vision_evaluation_report.json`.

### Run End-to-End Joint Integration (SatQuery -> ARES)
```powershell
# Run with B3 Joint Policy (default)
python SatQuery/examples/end_to_end_integration.py --policy B3

# Run with B0 Fixed Pass or B1 Uncertainty First
python SatQuery/examples/end_to_end_integration.py --policy B0
python SatQuery/examples/end_to_end_integration.py --policy B1
```
This loads candidate records generated by SatQuery, validates and imports them into ARES `AresCandidateState`, enforces the return reserve guardrail, runs the discrete-event mission simulation under the chosen policy, logs all decisions to the ledger, renders an explainable ASCII dashboard, and saves the audit report to `SatQuery/exports/mission_decision_report.json`.

### Verify ARES Cross-Module Compatibility
```powershell
python -c "import json, sys; sys.path.insert(0, 'ARES'); from ares.schemas.satquery_record import SatQueryCandidateRecord; data = json.load(open('SatQuery/exports/sample_candidates.json')); records = [SatQueryCandidateRecord(**d) for d in data]; print(f'Successfully loaded {len(records)} records in ARES!')"
```

### Reproducing Deep Model Runs & Clean-Checkout Behavior

1. **Clean-Checkout Behavior (Zero-Setup Fallback):**
   - The 285 MB weights file (`best_siamese_model.pth`) is excluded from Git via `.gitignore` to comply with GitHub's strict 100 MB per-file push limit.
   - On a fresh clone without the `.pth` file, SatQuery automatically runs in **`calibrated_feature_attention` fallback mode**. All 27 unit tests, candidate generation, calibration, georeferencing, and ARES integrations run completely out-of-the-box with **zero crashes**.

2. **Obtaining & Staging Trained Weights:**
   - Place `best_siamese_model.pth` (285 MB) into:
     ```
     SatQuery/models/checkpoints/best_siamese_model.pth
     ```
     *(The loader also auto-discovers the file if located in your user `Downloads/` directory).*
   - Install PyTorch (optional, for GPU/CPU tensor acceleration):
     ```powershell
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     ```
   - When present, `DeepSiameseChangeDetector` automatically verifies all 315 layers and engages `pytorch_resnet34` execution mode.

3. **Exercising `STRONGER_MODEL` Action in ARES:**
   - To verify the high-capacity `STRONGER_MODEL` action (costing 1,450 J total: 1,200 J edge compute + 250 J comms offload, reducing uncertainty by 40%), run Policy B2 (Adaptive Computation):
     ```powershell
     python SatQuery/examples/end_to_end_integration.py --policy B2
     ```
   - This adaptively selects `STRONGER_MODEL` for moderate-uncertainty candidates ($u \in [0.30, 0.65]$), expending 1,450 J per candidate with zero drone flight energy.

### Training & Fine-Tuning on Genuine VHR Datasets (Vehicles, Roads & Buildings)

1. **Download Genuine Real Bitemporal Training Datasets:**
   - **`cdd_real` (Recommended for small vehicles, roads & buildings):** Extracts strictly the **Real Google Earth** subset (`16,000` pairs at $0.03\text{ m}$–$1.0\text{ m/pixel}$, skipping synthetic pairs) into `SatQuery/data/training_datasets/CDD_Real/`:
     ```powershell
     python SatQuery/examples/download_training_datasets.py --dataset cdd_real
     ```
   - **Additional real datasets (`levir_cd`, `levir_mci`):**
     ```powershell
     python SatQuery/examples/download_training_datasets.py --list
     python SatQuery/examples/download_training_datasets.py --dataset levir_cd
     ```

2. **Fine-Tune `SiameseUNetAttention` (with Hybrid Focal-BCE + Soft Dice Loss):**
   - Install PyTorch with CUDA support (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`) and run:
     ```powershell
     python SatQuery/examples/train_siamese_model.py --dataset-dir SatQuery/data/training_datasets/CDD_Real --resume SatQuery/models/checkpoints/best_siamese_model.pth
     ```
   - To preserve small vehicle detections during inference, set `min_contour_area <= 15` (e.g. `min_contour_area=6`) in `DeepSiameseChangeDetector`.

---

## 📋 Running Implementation Log

### Update: 2026-12-07 — Real Kanpur Sensitivity Zones, Two-Stage Compute Routing, Wayback Reliability & Multi-Page UI
- **Summary:**
  1. **Real Kanpur Sensitivity Zones (`sensitivity_zones.py` + `download_kanpur_sensitivity_zones.py`):** Downloaded **441 real legal OpenStreetMap (ODbL) / Esri India** polygons (`sensitivity_zones_kanpur.geojson`: 180 `government_land`, 161 `river_floodplain`, 56 `forest_ecosensitive`, 36 `defence_buffer`, 8 `protected_reserve`). Implemented WGS-84 point-in-polygon matching separating `ILLEGAL_ZONE_ALERT` / `RESTRICTED_ZONE_ALERT` buildings from `CLEAR_SUITABLE_CONSTRUCTION` (`0 J`) and `MAP_ONLY_NON_STRUCTURAL` (`vehicle`/`grass`, never triggers sensitivity alerts).
  2. **Two-Stage Live Compute Routing & Hybrid VHR (`web_server.py`, `hybrid_detector.py`):** Added Stage-1 baseline scan -> ARES routing -> Stage-2 `hybrid_enhanced` crop inference, alongside dual-checkpoint gated consensus + 4-TTA + vehicle salience.
  3. **Live Map Imagery Fetcher (`live_map_fetcher.py`):** Added Esri World Imagery Wayback (`0.5–1.2m` sub-meter) with 24h disk catalog cache (`waybackconfig.json`), 3-attempt tile retries, `20 km²` Auto threshold, and Sentinel-2 L2A (`10m`) fallback diagnostics.
  4. **4-Page Interactive Dashboard (`dashboard_generator.py`):** Added multi-page navigation (`Operations & Live Map`, `ARES Triage & Energy`, `Models & Calibration`, `Upload & GIS Hub`), interactive `All Changes | Buildings | Vehicles | Grass / Veg | Zone Alerts` filters, `Zones` Leaflet polygon toggle, and `Sensitivity Zone Match` card.
- **Checks Performed:**
  - `python -m unittest discover -s SatQuery/tests -t SatQuery -v` (**70/70 passed**)
  - `python -m unittest discover -s ARES/tests -t ARES -v` (**74/74 passed**)
  - Browser-verified `http://127.0.0.1:8000` (`GET /api/sensitivity_zones`, Kanpur Cantonment `2018-05-16 -> 2026-04-30` at `0.745m GSD`, filter tabs & polygon toggle).

### Update: 2026-11-18 — Milestone 6: Interface Promotion to v1.0.0, ImagePairResolver, & Closed-Loop State Mutation
- **Summary:** Coordinated formal schema promotion from `v1.0.0-provisional` to `v1.0.0` with ARES lead (Vaibhav) following successful source imagery wiring and state mutation:
  1. Implemented `ImagePairResolver` (`satquery/data/image_resolver.py`), resolving each candidate's `image_pair_id` to actual multi-spectral or benchmark rasters (e.g. real Sentinel-2 Level-2A pairs for Kanpur/Bengaluru, or cached/synthetic LEVIR-CD pairs).
  2. Implemented closed-loop candidate state mutation upon `STRONGER_MODEL` dispatch, replacing initial prior uncertainty with empirical measured post-inference uncertainty ($u_{\text{crop}}$) and recording a `[MEASURED]` `EvidenceRecord`.
  3. Promoted default schema version to `v1.0.0` across Pydantic schemas, pipeline exports, unit tests, and `SatQuery/docs/INTERFACE_SPECIFICATION.md`.
  4. Expanded test suite to **29 tests** (added `test_image_pair_resolver_benchmark_and_real_scenes`).
- **Changed Files:**
  - `SatQuery/satquery/data/image_resolver.py` (New source imagery pair resolver)
  - `SatQuery/satquery/data/__init__.py` (Exported `ImagePairResolver` and `ResolvedImagePair`)
  - `SatQuery/satquery/schemas/candidate_record.py` (Promoted default to `v1.0.0`)
  - `SatQuery/satquery/pipeline.py` & `candidate_generator.py` (Updated defaults to `v1.0.0`)
  - `SatQuery/docs/INTERFACE_SPECIFICATION.md` (Updated version to `v1.0.0` and added §6 Re-Inference Contract)
  - `SatQuery/examples/end_to_end_integration.py` (Closed-loop candidate state update and dual-mode reporting)
  - `SatQuery/tests/test_india_data.py` (Added image pair resolver unit tests)
  - `SatQuery/tests/test_schemas.py` & `test_deep_model.py` (Updated to `v1.0.0`)
  - `SatQuery/exports/*.json` (Updated all candidate exports to `v1.0.0`)
- **Checks Performed:**
  - `python -m unittest discover -s SatQuery/tests -v` (29 tests: 28 passed, 1 skipped)
  - `python -m unittest discover -s ARES/tests -t ARES -v` (74/74 passed)
  - `python SatQuery/examples/end_to_end_integration.py --policy B2` (Passed: all candidates validated against `v1.0.0`)
  - `python SatQuery/examples/end_to_end_integration.py --candidates SatQuery/exports/candidates_kanpur_bhauti.json --policy B2` (Passed: real Sentinel-2 crops re-inferred)


### Update: 2026-11-18 — Calibration Optimizer Fix, Data-Driven Status, and Real Crop Re-Inference
- **Summary:** Resolved teammate findings regarding calibration status reporting and STRONGER_MODEL execution:
  1. Replaced naive gradient descent in the pure-NumPy Platt scaling fallback (`calibration.py`) with L2-regularized Newton-Raphson IRLS. This eliminates the optimization lag that caused ECE 0.3511 in clean environments, achieving rapid convergence (8 iterations) with true calibrated **ECE = 0.0557** ($< 0.10$) and Brier score 0.1767.
  2. Made calibration status reporting in `evaluate_vision_pipeline.py` strictly data-driven based on measured ECE (`PASSED (ECE = 0.0557 < 0.10, Well-calibrated)`).
  3. Upgraded `end_to_end_integration.py` to extract candidate patch crops (`img_pre`, `img_post`) and run actual detector inference during `STRONGER_MODEL` dispatch, while clearly distinguishing real vision re-inference from ARES's theoretical decision simulation and energy billing.
  4. Confirmed the SatQuery test suite count of **28 tests** (27 passed, 1 skipped for local weights).
- **Changed Files:**
  - `SatQuery/satquery/vision/calibration.py` (L2-regularized Newton-Raphson IRLS optimizer in pure-NumPy fallback)
  - `SatQuery/examples/evaluate_vision_pipeline.py` (Data-driven calibration status and held-out ECE benchmark)
  - `SatQuery/examples/end_to_end_integration.py` (Actual patch crop inference on STRONGER_MODEL dispatch + explicit simulation labeling)
  - `SatQuery/docs/EVALUATION_REPORT.md` & `SatQuery/exports/vision_evaluation_report.json` (Updated with true measured calibration metrics)
- **Checks Performed:**
  - `python -m unittest discover -s SatQuery/tests -v` (28 tests: 27 passed, 1 skipped)
  - `python -m unittest discover -s ARES/tests -t ARES -v` (74/74 passed)
  - `python SatQuery/examples/evaluate_vision_pipeline.py` (Passed: Calibrated ECE = 0.0557)
  - `python SatQuery/examples/end_to_end_integration.py --policy B2` (Passed: Real patch crop inference + ARES simulated outcome logged)

### Update: 2026-11-17 — Deep Siamese ResNet-34 + CBAM Model Integration & Audit
- **Summary:** Audited and integrated the trained deep Siamese neural network (`best_siamese_model.pth`, 285 MB) into SatQuery. The model incorporates a weight-shared Siamese ResNet-34 backbone with dual-stream Channel and Spatial Attention (CBAM) difference weighting across 4 spatial scales, coupled with a progressive transposed-convolution decoder. Audited checkpoint confirms 35 completed epochs with Cosine Annealing, achieving **84.75% Validation F1** and **73.54% Validation IoU** (a +22.0% IoU and +34.7% F1 gain over the differential baseline). Provided a PyTorch inference engine with a seamless calibrated feature-attention fallback for environments without PyTorch. Integrated model selection (`--model deep_siamese` / `--model baseline`) into pipeline runners and added unit tests in `SatQuery/tests/test_deep_model.py`.
- **Changed Files:**
  - `SatQuery/satquery/models/checkpoint_loader.py` (Safe checkpoint inspector and metadata parser)
  - `SatQuery/satquery/models/siamese_unet.py` (Full 315-tensor PyTorch Siamese ResNet-34 architecture matching `best_siamese_model.pth`)
  - `SatQuery/satquery/vision/deep_detector.py` (Deep Siamese detector wrapper with PyTorch / calibrated fallback)
  - `SatQuery/satquery/pipeline.py` (Supported `model_type` selection)
  - `SatQuery/examples/run_india_pipeline.py` (Added `--model` flag and diagnostic telemetry)
  - `SatQuery/examples/end_to_end_integration.py` (Added `--model` and `--regenerate` flags)
  - `SatQuery/tests/test_deep_model.py` (Unit tests for checkpoint discovery, metadata audit, inference, and candidate generation)
- **Checks Performed:**
  - `python -m unittest discover -s SatQuery/tests -v` (27/27 passed)
  - `python -m unittest discover -s ARES/tests -t ARES -v` (70/70 passed)
  - `python SatQuery/examples/end_to_end_integration.py --policy B3 --model deep_siamese` (Success)
  - `python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B3 --model deep_siamese` (Success: 5 candidates detected and verified)
  - `python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B4 --no-human-review --model deep_siamese` (Success: Recaptured 3 targets, safety reserve guardrail triggered for 4th target, safe return completed with 16.79 Wh return flight energy)

### Update: 2026-11-17 — Dependency Declaration & Scikit-Learn Graceful Fallback
- **Summary:** Declared official dependencies in `SatQuery/requirements.txt` (including `scikit-learn>=1.3.0`, `opencv-python-headless`, `pydantic`, `numpy`, `scipy`, `pillow`). Added a clean environment setup guide in `README.md`. Implemented a pure-NumPy logistic regression fallback in `SatQuery/satquery/vision/calibration.py` so that Platt scaling and end-to-end integration execute cleanly even on environments where `scikit-learn` is not yet installed.
- **Changed Files:**
  - `SatQuery/requirements.txt` (Declared all SatQuery dependencies)
  - `SatQuery/satquery/vision/calibration.py` (Graceful NumPy fallback for Platt scaling when `sklearn` is missing)
  - `SatQuery/README.md` (Documented clean setup instructions and dependency declaration)
- **Checks Performed:**
  - `python SatQuery/examples/end_to_end_integration.py --policy B3` (Success: Safe return True)
  - `python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B1` (Success: Flight recapture & return reserve exercised)
  - `python SatQuery/examples/run_india_pipeline.py --zone kanpur_bhauti --policy B4` (Success: Dynamic spatial dispatch & return reserve exercised)
  - `python -m unittest discover -s SatQuery/tests -v` (23/23 passed)
  - `python -m unittest discover -s ARES/tests -t ARES -v` (70/70 passed)
- **Action Needed from ARES:**
  - Pull latest commit and run `pip install -r SatQuery/requirements.txt` (optional, since the pure-NumPy fallback also allows execution without `sklearn`). Confirm clean run to finalize `v1.0.0`.
