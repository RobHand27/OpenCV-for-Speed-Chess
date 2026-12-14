# Blitz Chess CV Tracker & Anomaly Engine

Real-time computer vision system for tracking over-the-board blitz chess from a static or moving angled camera, detecting illegal or physical board anomalies, and streaming live Stockfish analysis.

## Purpose — Fixing Faults of Existing Chess CV Models

Most existing over-the-board chess recognition models struggle in real tournament and casual blitz settings because they treat each frame in isolation or assume a fixed tripod overhead camera:

- **Perspective distortion on tall pieces:** Naive center-of-box mapping projects tall Kings and Queens onto behind-rank squares on low-angle feeds.
- **Camera shake & Rank-1 drift:** Manual bounding quads drift off the board when the camera moves, and unconstrained corner estimators frequently clip White's Rank 1 off the bottom edge, producing corrupted FENs.
- **Hand/arm occlusions & dropped pieces:** Moving or slow/resting hands cause detectors to register and then unregister pieces or halt on spurious illegal-move alerts.
- **Frozen digital boards after missed moves:** If a fast blitz sequence slips past during an occlusion, single-ply trackers stay permanently stuck on an outdated position.
- **Low contrast on tournament vinyl sets:** Bright white pieces over white square skirts and dark black pieces in shadow confuse detectors trained on clean wood boards.

This project addresses each of those failure modes by combining **base-anchor homography projection**, **4-DOF camera motion tracking + Sobel grid locking**, **optical-flow and visual-occupancy occlusion gating**, **contrast dual-pass inference**, and **rule-validated 1/2/3-ply catch-up with guarded forced resync**.

---

## How the Model & Pipeline Work

1. **4-Corner Calibration & Moving-Camera Grid Lock (`modules/homography.py`)**
   - On startup, `--auto-calibrate` runs a custom **YOLOv8n-pose** 4-keypoint corner detector (`models/corners_best.pt`) refined by OpenCV `findChessboardCornersSB` (`(7, 7)` and `(7, 3)`) using piece-free interior square brightness parity so external pawns cannot shift rank alignment.
   - Across moving video, `track_camera_motion` estimates **4-DOF similarity transforms** (`cv2.estimateAffinePartial2D`: translation, rotation, uniform scale) from Lucas-Kanade optical flow so foreground hand outliers cannot shear Rank 1 off-board, while `refine_local_grid` snaps minor midgame drift back onto internal Sobel checkerboard lines.

2. **Hand-Occlusion, Motion & Square-Change Gating (`modules/motion_gate.py`, `modules/state_validator.py`)**
   - Downscaled (`200x200`, 400px-normalized) Farneback dense optical flow, frame differencing, 98th-percentile fingertip patch flow, Laplacian blur checks, and `MORPH_OPEN` border-blob static occlusion checks pause state updates during hand movement (`MOVING / HAND OCCLUSION`).
   - Normalized per-square appearance-change tracking (`compute_square_change_map`) and interior visual occupancy (`compute_square_occupancy`) catch stationary arms (`Rule 1b`) and distinguish physical moves from sensor noise.

3. **Cross-Platform YOLOv8s Detection, ROI Cropping & Async Worker (`modules/detector.py`)**
   - A fine-tuned **YOLOv8s** 12-class piece detector (`models/best.pt`) runs on a tightly padded **board-quad ROI crop** at `640x640`. On Apple Silicon macOS, it automatically exports and runs `models/best.mlpackage` (`half=True`) on the **Apple Neural Engine** via CoreML; Windows/Linux systems seamlessly use CUDA/TensorRT, ONNX, or PyTorch CPU.
   - `AsyncPieceDetector` offloads inference to a single-slot epoch-guarded background worker thread so display tracking stays smooth at ~30 FPS, with static-frame throttling and adaptive gamma dual-pass contrast recovery when pieces are missing.
   - Each piece's circular **base anchor** (`80%` down box height, width-clamped) projects through the homography onto an 8x8 grid while recording soft border-neighbor candidates (`square_candidates`) and flagging knocked-over tall pieces and square-line straddles.

4. **Temporal Consensus, Anti-Hallucination & Recovery (`modules/state_validator.py`)**
   - A 3-frame majority buffer filters single-frame YOLO flicker, and static-square visual reconciliation blocks phantom legal moves (e.g. `e1->f1`), same-color class swaps, and King teleports while suppressing false illegal-move alarms on pure piece dropouts.
   - Transitions are checked in tiers against `python-chess` legal moves (exact match, confusion disambiguation, edge-rank occlusion fallback, 2/3-ply blitz catch-up, and conservative post-occlusion forced resync with per-file unattacked home-piece conservation).

5. **Stockfish UCI Engine & Cached Dashboard (`modules/engine_wrapper.py`, `modules/dashboard.py`)**
   - Validated FEN updates asynchronously query Stockfish (`200 ms` limit, with alpha-beta fallback) and render a `1280x720` split-screen dashboard (caching unchanged digital board/eval-bar renders) with live best-move arrow, evaluation bar, SAN principal variation, FEN, and alert banners.

---

## Dataset

Training and corner-pose fine-tuning used the **ChessReD / ChessReD2K** (*Chess Recognition Dataset*) introduced by Athanasios Masouris and Jan C. van Gemert (*End-to-End Chess Recognition*, VISAPP 2024):

- **Dataset Download (4TU.ResearchData):** <https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f>
- **Official Repository:** <https://github.com/ThanosM97/end-to-end-chess-recognition>
- **Paper (arXiv):** <https://arxiv.org/abs/2310.04086>

To prepare ChessReD2K locally (place downloaded `annotations.json` and `images/` under `data/`):

```bash
python scripts/prepare_chessred.py --copy
python scripts/prepare_corners_pose.py --copy
```

*(Note: `data/`, generated YOLO splits, and local training `runs/` are excluded in `.gitignore`.)*

---

## Quick Startup Guide

### 1. Environment Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the Stockfish UCI binary so engine evaluations run at full strength:
- **macOS:** `brew install stockfish`
- **Ubuntu/Debian:** `sudo apt-get install stockfish`

### 2. Run on the Included Test Video
```bash
python main.py --source samples/videoplayback2.mp4 --auto-calibrate
```

### 3. Run on a Live Webcam
```bash
python main.py --source 0 --auto-calibrate
```

**Interactive Keyboard Controls:**
- `q` — Quit
- `c` — Manually recalibrate 4 board corners (`a8 -> h8 -> h1 -> a1`)
- `u` — Force manual resync to the current consensus observation
- `r` — Reset digital board to the standard starting position
- `f` — Rotate board orientation 90°
- `s` — Save a dashboard screenshot to `screenshots/`

### 4. Run Automated Tests & Benchmarks
```bash
python -m unittest discover -s tests -v
python scripts/evaluate_pipeline.py --synthetic
```

*(Pass `--sync` to `main.py` to force synchronous main-thread YOLO instead of the async worker.)*

---

## Repository Layout

```text
.
├── .gitignore                  # Excludes ChessReD2K data, base weights, .mlpackage/, runs/, .venv/
├── README.md                   # Overview, architecture, dataset links, and startup guide
├── handoff.md                  # Timestamped engineering handoff notes & open limitations
├── requirements.txt            # Python dependencies (with macOS MPS/CoreML pins)
├── config.py                   # Global constants, thresholds, class mappings, and model paths
├── main.py                     # Real-time webcam / video execution loop (`--sync` optional)
├── models/
│   ├── best.pt                 # Trained YOLOv8s 12-class piece detector (ChessReD2K)
│   └── corners_best.pt         # Trained YOLOv8n-pose 4-keypoint corner detector
├── modules/
│   ├── homography.py           # Pose/SB calibration, 4-DOF LK tracking, Sobel local grid lock
│   ├── motion_gate.py          # 200px Farneback flow, static occlusion & square-change map
│   ├── detector.py             # CoreML/PT ROI-crop YOLOv8, async worker, dual-pass, anchors
│   ├── state_validator.py      # Consensus, visual reconciliation, anti-teleport, 1/2/3-ply sync
│   ├── engine_wrapper.py       # Non-blocking Stockfish UCI wrapper + alpha-beta fallback
│   └── dashboard.py            # Cached 1280x720 split-screen OpenCV UI with evaluation bar
├── samples/
│   └── videoplayback2.mp4      # Moving chest-cam blitz chess test video (640x360, 15 MB)
├── scripts/
│   ├── prepare_chessred.py     # Convert ChessReD2K annotations to YOLO piece detection format
│   ├── prepare_corners_pose.py # Convert ChessReD2K corners to 4-keypoint YOLO-pose format
│   ├── train_yolo.py           # Train YOLOv8 piece detector
│   ├── train_corners_pose.py   # Train YOLOv8-pose corner detector
│   └── evaluate_pipeline.py    # Frame-by-frame vs temporal ablation & anomaly/false-alarm eval
└── tests/
    └── test_pipeline.py        # Unit & integration test suite (11 tests)
```
