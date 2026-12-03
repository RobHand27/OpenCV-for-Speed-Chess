# Project Handoff — Blitz Chess CV Tracker & Anomaly Engine

**Timestamp:** `2026-12-03T02:56:45-06:00` (`2026-12-03 02:56 CST`)  
**Repository Root:** `/Users/roberthand/Documents/CS445 Final Proj`  
**Target Environment:** Python 3.11 (`.venv`), Apple Silicon M1 (`mps` / `torch==2.5.1` + `torchvision==0.20.1`), Stockfish 19 UCI (`/opt/homebrew/bin/stockfish`)

---

## 1. What Has Been Built

A real-time (webcam or recorded video) chess tracking and anomaly-detection pipeline designed to track blitz games from static or moving chest/angled cameras:

- **Board Calibration & Moving-Camera Tracking (`modules/homography.py`):**
  - Automatic 4-corner initialization (`auto_detect_corners`) combining a custom-trained **YOLOv8n-pose** 4-keypoint corner detector (`models/corners_best.pt`, `6.1 MB`) with exact OpenCV `findChessboardCornersSB` (`(7, 7)` and `(7, 3)`) refinement and Canny contour fallback.
  - Frame-to-frame camera stabilization (`track_camera_motion`) using Lucas-Kanade optical flow + RANSAC **4-DOF similarity transforms** (`cv2.estimateAffinePartial2D` — tx, ty, rotation, uniform scale) instead of full 8-DOF homography so moving-arm outliers cannot shear Rank 1 off-board.
  - Midgame drift correction (`refine_local_grid`) fitting robust 1D median Sobel edge peaks (`±22 px`) along internal `k*100` square lines with checkerboard color-parity verification.
  - Alignment quality & visual occupancy heuristics (`compute_grid_alignment_score` with harmonic X/Y `±8 px` edge scoring; `compute_square_occupancy` on inner `[26:74]` square ROIs).
- **Hand Occlusion & Motion Gating (`modules/motion_gate.py`):**
  - Downscaled (`400x400`) Farneback dense optical flow, normalized pixel diff, 98th-percentile fingertip patch flow, camera-motion prev-gray reprojection (`reproject_prev_gray`), static foreground blob check, and Laplacian sharpness blur rejection.
- **Piece Detection & Anomaly Detection (`modules/detector.py`):**
  - **YOLOv8s** 12-class piece detector (`models/best.pt`, `22 MB`, trained at `1024x1024` on ChessReD2K) with circular base-anchor projection (`extract_base_anchor`), per-square candidate confidence lists, knocked-over tall-piece detection, straddling detection, and optional dual-pass gamma contrast recovery (`YOLO_DUAL_PASS_CONTRAST=True` when Pass 1 finds `< 22` pieces).
- **Temporal Chess State Machine & Post-Occlusion Recovery (`modules/state_validator.py`):**
  - 3-frame majority consensus (`CONSENSUS_BUFFER_SIZE=3`, `SQUARE_CONSENSUS_MIN_VOTES=2`).
  - Multi-tier legal move matcher (`find_matching_legal_move`): exact FEN, 1-square missing tolerance, confusion disambiguation (`CONFUSION_HIGH_CONF_CUTOFF=0.80`), static occlusion fallback (`MAX_OCCLUDED_MISSING_SQUARES=8`), edge-rank occlusion fallback with piece conservation, and transition-delta matching against `_last_stable_obs_grid`.
  - Post-occlusion catch-up & recovery: 2-ply and 3-ply legal sequence search (`find_matching_legal_sequence`), stationary arm suppression (`_enter_occlusion_state`), sustained post-occlusion forced resync (`_should_force_resync`, `_build_patched_grid_for_resync`, `_force_resync_board`), and manual hotkey `u` (`force_resync`).
- **Engine & Dashboard (`modules/engine_wrapper.py`, `modules/dashboard.py`, `main.py`):**
  - Asynchronous Stockfish UCI integration returning SAN best move, centipawn/mate score, search depth, and 4-ply SAN PV (`pv_san`), with alpha-beta Python fallback.
  - `1280x720` split-screen OpenCV dashboard featuring raw anchors, warped 2D flow overlay, rendered vector chessboard with green best-move arrow, vertical Stockfish Evaluation Bar, and alert banner.
- **Included Test Video:** `samples/videoplayback2.mp4` (`15 MB`, `640x360`, 7,418 frames @ 29.97 FPS moving chest-cam blitz game).

---

## 2. Main Milestones in Chronological Order

1. **Core Pipeline, Engine & UI Setup:** Built all 6 `modules/`, `config.py`, `main.py`, `scripts/evaluate_pipeline.py`, and `tests/test_pipeline.py`; upgraded `ChessEngineWrapper` to Stockfish 19 with SAN/PV/depth and added the vertical eval bar to `DashboardUI`.
2. **Model Training & MPS Fix:** Resolved macOS 14 Sonoma Apple Silicon MPS crash by pinning `.venv` to `torch==2.5.1` + `torchvision==0.20.1`. Trained/integrated `models/best.pt` (`99.79%` per-square accuracy on 30 unseen ChessReD2K test images) and `models/corners_best.pt` (`10/10` test boards detected).
3. **Moving-Camera & Vinyl-Board Fixes:** Upgraded from static 8-DOF LK tracking to 4-DOF similarity tracking + `MotionGate.reproject_prev_gray`; added `SB (7,3)` checkerboard refinement (`_refine_warped_checkerboard`) and dual-pass contrast passes (`detector.py`).
4. **Post-Occlusion Sync Recovery:** Added 2-ply/3-ply catch-up, sustained divergence forced resync (`ENABLE_FORCED_RESYNC=True`, `RESYNC_STABLE_FRAMES=4`), and manual `u` resync so missed blitz moves no longer leave the board permanently frozen.
5. **Rank-1 Clipping & Occlusion Disjointness Diagnostics/Fixes:** Diagnosed and fixed piece unregistration and random/truncated post-occlusion FENs (`7k/...`, `R1BKB3/RNBQ4`) caused by pose Rank-1 cutoffs, slow resting hands, and `c6`-pawn parity flips.
6. **Repo Organization:** Cleaned aborted local `runs/`, loose `yolov8s.pt`, `.DS_Store`, stale `calibration_points.json`, and `__pycache__`; added `samples/videoplayback2.mp4`, `.gitignore`, updated `requirements.txt`, `README.md`, and this `handoff.md`.

---

## 3. Issues Encountered and Fixed

- **macOS 14 MPS Crash with PyTorch 2.6+:** `ultralytics` inference crashed on M1 `mps` under newer `torch`; fixed by pinning `torch==2.5.1` and `torchvision==0.20.1` (`requirements.txt` now encodes this via `sys_platform == "darwin"` markers).
- **Green Bounding Quad Drifting/Shrinking Off Rank 1:**
  - *Cause A:* Full 8-DOF homography in LK optical flow allowed moving-hand feature outliers to skew Rank 1 downward/inward. Switched to 4-DOF `cv2.estimateAffinePartial2D` + convexity/area/scale sanity bounds.
  - *Cause B:* `corners_best.pt` systematically cuts off White's Rank 1 (predicting bottom corners near Rank 2 when white pieces sit on `a1..h1`). In midgame, center pawns blocked `SB (7,3)` so `reanchor_with_pose` previously accepted raw `pose_corners` or ran local Sobel snapping on already 1-rank-off `pose_corners`, shifting the board vertically/horizontally (`npqkbnr1` or `/8` bottom rank). Fixed by separating local Sobel drift correction (`refine_local_grid`, gated on `<= 35 px` and only run from already-calibrated LK corners) and gating `reanchor_with_pose` to strict alignment failure (`grid_score < 8.0`, `occ_count <= 40`, `old_score < 5.0` fallback).
  - *Cause C:* `_refine_warped_checkerboard` previously measured `(b_above, c_above)` outside the `7x3` grid, so a single black pawn on `c6` flipped rank parity and shifted the entire grid up/down 1 rank (`f=593` on `videoplayback2.mp4`). Fixed by computing rank parity exclusively across all 12 piece-free interior squares inside the detected `7x3` grid.
- **Disjoint Post-Occlusion Resyncs & Piece Unregistration:**
  - *Cause A:* Slow/resting arms passing optical flow produced `10–16` visible pieces (`occ=46–62`). Added `Rule 1b` (`_enter_occlusion_state`) in `ChessStateValidator.update_state` to pause consensus updates without polluting `observation_buffer`.
  - *Cause B:* Narrow `±4 px` Sobel alignment score collapsed during `1–2 px` jitter and `20:80` occupancy sampled borders during small drift (`occ=61` false alarms). Switched to harmonic `±8 px` `compute_grid_alignment_score` and `[26:74]` interior `compute_square_occupancy`.
  - *Cause C:* Blocking raw piece drops (`curr_total - raw_obs > 5`) without accounting for undetected white-on-white Rank-1 pieces starved valid resyncs (`raw_pc=17–24`), while backfilling Rank 1 *before* checking rank-1 shifts defeated the empty-rank check (`obs_grid[7]` empty while `obs_grid[6]` held `K/Q/R`). Fixed via `_build_patched_grid_for_resync` + checking raw `obs_total >= max(16, 0.55 * curr_total)` and raw `obs_grid[0/7]` shifts first, plus resolving illegal back-rank pawns and duplicate `'K'` detections.
- **2-Ply / 3-Ply Phantom Pawn Swallowing:** Unchecked edge-rank `None` tolerance on `r in (1, 6)` let `3-ply` match `e4 c6 d4` over a 5-ply position by ignoring genuinely empty `d7`/`f2`. Blocked `ov is None` on pawn ranks `r in (1, 6)` whenever `visual_occupancy` confirms the square is empty.

---

## 4. Issues Still Open / Remaining Limitations

1. **White-on-White Rank-1 Piece Classification on Vinyl Boards:**
   `models/best.pt` was trained exclusively on ChessReD2K (mostly wooden sets/boards). On low-contrast `640x360` green/white vinyl tournament footage (`samples/videoplayback2.mp4`), white pieces standing over the bright white Rank-1 skirt still experience intermittent missed detections or class confusion (`N`/`K`/`B`/`Q` swaps such as `RKBQB1NR` at `f=1089`, or `c1='P'`/`g7='b'` misreads). **Next fix:** Fine-tune `best.pt` on synthetic or labeled vinyl-board / low-angle chest-cam crops.
2. **`corners_best.pt` Bottom-Edge Rank-1 Bias:**
   `models/corners_best.pt` predicts `BL`/`BR` ~1 rank above the bottom edge whenever white pieces sit along Rank 1. Runtime guards prevent it from corrupting an initialized/LK-tracked board, but recovering cleanly from a total multi-second camera black-out in midgame still depends on either improving `corners_best.pt` training data (including vinyl borders with Rank-1 pieces) or adding full-board outer border edge fitting.
3. **Forced-Resync Latency & Real-Time FPS Ceiling:**
   Forced resync requires `CONSENSUS_BUFFER_SIZE=3` + `RESYNC_STABLE_FRAMES=4` consecutive stable frames (`grid_score >= 12.0`). Rapid back-and-forth hand entries late in a clip (e.g., `c2c3` around `f=1450–1600`) can reset `_divergent_streak` before resync triggers. Additionally, `1024px` YOLOv8s inference (plus dual-pass contrast when `< 22` pieces are detected) runs at **~12–13 FPS** on Apple M1 `mps` rather than full `30 FPS`. Exporting `best.pt` to CoreML / `640px` or skipping redundant inference on identical frames would raise throughput.
4. **Heuristic Post-Resync Metadata:**
   After a multi-move `BOARD RESYNCED`, castling rights are inferred conservatively from piece placement + prior rights, turn ambiguity relies on the next observed move (`_turn_ambiguous_after_resync`), and en passant target squares are cleared (`-`).

---

## 5. Current Verification Status (`2026-12-03`)

All automated checks were executed on the final code state:
- **Unit & Integration Tests:** `.venv/bin/python -m unittest discover -s tests -v` → **9 / 9 OK** (`1.820s`).
- **Synthetic Benchmark:** `.venv/bin/python scripts/evaluate_pipeline.py --synthetic` → **100.00%** Legal Move FEN Accuracy, **0.00%** Hand Occlusion False-Trigger Rate, **100.00%** Anomaly Catch Rate, **574.2 ms** Mean Engine Latency.
- **Sample Video Check (`samples/videoplayback2.mp4`, first 1,600 frames):** `123.0s` (`13.0 FPS`), `snap_ok=19`, `pose_ok=2`, `events=8` (`3` `MOVE ACCEPTED`, `5` `BOARD RESYNCED`), tracking `1. e4 c6 2. d4 d5 3. f3 dxe4 4. fxe4 f6 5. Bc4 e5` through `f=1089` with live Stockfish 19 evaluations and zero Rank-1 clipping or disjoint partial FENs.
