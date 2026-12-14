"""Global configuration constants, thresholds, paths, and class mappings."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Board Geometry & Calibration ---
WARP_SIZE = 800
SQUARE_SIZE = WARP_SIZE // 8  # 100 px per square
CALIBRATION_FILE = str(BASE_DIR / "calibration_points.json")

# --- YOLOv8 Detector Settings ---
YOLO_WEIGHTS_PATH = str(BASE_DIR / "models" / "best.pt")
CORNER_POSE_WEIGHTS_PATH = str(BASE_DIR / "models" / "corners_best.pt")
CORNER_POSE_CONF_THRESHOLD = 0.45
CORNER_POSE_IMGSZ = 1024
YOLO_CONF_THRESHOLD = 0.25
YOLO_IOU_THRESHOLD = 0.55
YOLO_IMGSZ = 640
YOLO_USE_COREML = True      # Automatically use/export CoreML (.mlpackage) on Apple Silicon
YOLO_ROI_CROP = True        # Crop tightly around calibrated board quad before YOLO inference
YOLO_STATIC_SKIP_DIFF = 5.0 # Skip redundant YOLO when board is VALID/READY and diff_mag < threshold
YOLO_STATIC_REFRESH_FRAMES = 6  # Force periodic YOLO check even when static scene looks unchanged
# Class-agnostic NMS prevents the detector from emitting overlapping boxes
# of different piece classes (e.g. 'Q' and 'K') on the same physical piece.
YOLO_AGNOSTIC_NMS = True
YOLO_APPLY_CLAHE = False  # Enable for low-contrast or harsh lighting environments
# When Pass 1 finds fewer than YOLO_DUAL_PASS_MIN_PIECES (e.g. bright white pieces blending into
# white squares or dark black pieces in shadow), run a second contrast-adjusted pass and merge.
YOLO_DUAL_PASS_CONTRAST = True
YOLO_DUAL_PASS_MIN_PIECES = 22

# Vertical base anchor fraction (80% down the bounding box by default)
BASE_ANCHOR_Y_RATIO = 0.80
# Clamp base offset relative to box width so very tall low-angle pieces
# (Kings/Queens) anchor on their circular base rather than up the stem.
BASE_ANCHOR_MAX_WIDTH_RATIO = 0.35

# Default 12-class mapping (0..11 -> FEN piece characters)
CLASS_ID_TO_FEN = {
    0: "P",
    1: "N",
    2: "B",
    3: "R",
    4: "Q",
    5: "K",
    6: "p",
    7: "n",
    8: "b",
    9: "r",
    10: "q",
    11: "k",
}

# --- Optical Flow & Motion Gate ---
MOTION_DOWNSCALE_SIZE = 200
MOTION_FLOW_THRESHOLD = 1.75  # Mean dense optical flow magnitude (400px-normalized px/frame)
MOTION_DIFF_THRESHOLD = 18.0  # Mean grayscale abs difference
MOTION_MAX_PATCH_FLOW = 6.0   # 98th percentile flow magnitude (400px-normalized, catches fingertips)
COOLDOWN_FRAMES = 1           # Consecutive quiescent frames before stabilizing
# Connected-component area ratio vs last stable frame that flags a stationary hand
STATIC_OCCLUSION_BLOB_RATIO = 0.08
# Minimum Laplacian variance relative to baseline to reject severe motion blur
MIN_SHARPNESS_RATIO = 0.35

# --- Physical Anomaly Thresholds ---
STRADDLE_MARGIN_PX = 5
BORDER_CANDIDATE_MARGIN_PX = 18  # Record soft neighbor square candidate near boundaries
KNOCKED_OVER_ASPECT_RATIO = 1.35
TALL_PIECE_CHARS = ("K", "Q", "R", "B", "k", "q", "r", "b")

# --- Temporal State Machine & Tolerance ---
CONSENSUS_BUFFER_SIZE = 3
# Minimum number of frames in the buffer that must agree on a square's state
# (2 of 3 filters out single-frame YOLO dropout on one piece while remaining responsive)
SQUARE_CONSENSUS_MIN_VOTES = 2
ILLEGAL_CONFIRM_FRAMES = 2  # Ambiguous multi-square noise must persist before flagging illegal
# Allow a 1-square occluded/missed piece match when only 1 legal move fits
ENABLE_ONE_SQUARE_TOLERANCE = True
# Allow accepting a unique legal move when up to N static pieces are occluded (e.g., player's sleeve)
MAX_OCCLUDED_MISSING_SQUARES = 8
ENABLE_TWO_PLY_CATCHUP = True
ENABLE_THREE_PLY_CATCHUP = True
# Automatically resync digital board after occlusion if multi-move divergence persists
# for RESYNC_STABLE_FRAMES consecutive stable consensus checks (never overrides a single illegal move).
ENABLE_FORCED_RESYNC = True
RESYNC_STABLE_FRAMES = 4
# Allow disambiguating a single moved piece whose class was confused with a
# visually similar same-color piece when only 1 legal move explains the transition
ENABLE_CONFUSION_TOLERANCE = True
CONFUSION_HIGH_CONF_CUTOFF = 0.80

# --- Stockfish Engine ---
STOCKFISH_PATH = "stockfish"
STOCKFISH_TIME_LIMIT_MS = 200
STOCKFISH_THREADS = 2
STOCKFISH_HASH_MB = 64

# --- Dashboard UI ---
DASHBOARD_WIDTH = 1280
DASHBOARD_HEIGHT = 720
BOARD_UI_SIZE = 480
BOARD_UI_SQUARE = BOARD_UI_SIZE // 8  # 60 px
