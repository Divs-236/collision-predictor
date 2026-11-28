"""
config.py - constants only. No project imports (pathlib only), no function calls other than Path(...),
no directory creation (that is store.py's job). Additive changes only.
"""
from pathlib import Path

# ---------------------------------------------------------------- Project directories and files
PROJ_DIR = Path(__file__).parent        # the folder holding this file (absolute: a module's __file__ is absolute)

# Original full-length Nexar videos (used only by preprocessing.py to cut the clips below)
TRAIN_DIR = PROJ_DIR / "Training" / "train"
TRAIN_CSV = PROJ_DIR / "Training" / "train.csv"

# Training clips: preprocessing.py cuts each training video into a 10 s clip and rebases the event/alert times
# to the clip start. The "train" split of the pipeline reads these (times in the CSV are CLIP-relative).
TRAIN_CLIPS_DIR = PROJ_DIR / "Train_preprocess"
TRAIN_CLIPS_CSV = PROJ_DIR / "Train_preprocess" / "train.csv"

# Test clips: already 10 s long, no labels.
TEST_DIR = PROJ_DIR / "Testing" / "test"
TEST_CSV = PROJ_DIR / "Testing" / "test.csv"

CACHE_DIR = PROJ_DIR / "cache"          # absolute (was relative to the working directory before rev 2.2)
OUTPUT_DIR = PROJ_DIR / "outputs"       # metrics, OOF predictions, submission, demo videos

# ---------------------------------------------------------------- Raw cache
RAW_VERSION = "v3"      # bump when the raw schema or any extraction setting changes -> re-extract (new cache folder)
                        # v1: yolov8n.pt @640, conf 0.3, default bytetrack.yaml (rev 3.3; Step 0 snapshot parity)
                        # v2: yolov8s OpenVINO FP16 @480x960, conf 0.1, bytetrack_motion.yaml (rev 3.5; night recall)
                        # v3: v2 + boxes.cls + frames.flow_dx / flow_dy / flow_div (rev 3.7; same detector and flow)

# ---------------------------------------------------------------- Video specifications
VIS_WIDTH = 960         # reserved
SRC_FPS = 30            # reserved
PROCESS_FPS = 30
SEGMENT_SEC = 10        # only 10 s segments are processed, to reduce compute
POST_EVENT_SEC = 1.0    # positive segments extend this long past the event
TOLERANCE_FRAMES = 3    # reserved

# The videos carry a blurred strip along the bottom. Its pixels move arbitrarily, so flow and detection must not see it.
BOTTOM_MASK_PX = 100    # strip height in pixels of a MASK_REF_HEIGHT-tall frame (scaled for other heights)
MASK_REF_HEIGHT = 720

# ---------------------------------------------------------------- Object detector
MODEL = PROJ_DIR / "yolov8s_openvino_model"   # absolute. Exported from yolov8s.pt: format=openvino, imgsz=[480, 960], half=True
MODEL_CONF = 0.1        # low on purpose: ByteTrack's second stage uses 0.1-0.3 boxes; new tracks need 0.3 (tracker yaml)
IMG_SIZE = (480, 960)   # (h, w); MUST equal the export size of the fixed-shape OpenVINO model. Masked 1280x620 -> 960x465
DEVICE = "intel:gpu"    # OpenVINO device: "intel:gpu" (Arc iGPU, ~10 ms/frame), "intel:npu", or "intel:cpu"
VEHICLE_IDS = [0, 1, 2, 3, 5, 7]        # COCO: person, bicycle, car, motorcycle, bus, truck ("vehicle" = road user)
TRACKER = PROJ_DIR / "bytetrack_motion.yaml"    # absolute; thresholds documented in the file

# ---------------------------------------------------------------- Optical flow
FLOW_WIDTH = 320
MIN_FLOW_SAMPLES = 3
MIN_TRACK_SAMPLES = 4
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

# ---------------------------------------------------------------- Dataset / labels
STRIDE_SEC = 0.5
LABEL_HORIZON_SEC = 2.0
EVAL_TTES = (0.5, 1.0, 1.5)
WINDOW = 1              # seconds
WARMUP_SEC = 0.5        # first sample time = segment start + WINDOW + WARMUP_SEC: skips the first-frame NaN flow and the
                        # tracker start-up, since test decisions always see a fully running tracker (rev 3.8, M4)

# ---------------------------------------------------------------- Features
ALIVE_SEC = 0.2         # a track yields a row only if seen this recently (keep >= 2 frame intervals)
IOU_SIZE_RATIO = 0.2    # size-similarity filter from detect.py; applied at EXTRACTION (affects raw data -> bump RAW_VERSION)
MIN_PAIR_FRAMES = 3     # min samples with a partner for iou_trend
WINDOW_TOL = 1e-4       # s; window-edge tolerance (t_sec is stored as float32; Section 16 item 18)

# Ego-path corridor (group A features, rev 3.6). Image-space trapezoid around the frame centre: at a box whose lower
# edge sits at bottom_frac = y2 / H, the corridor half-width (fraction of W) is
#     CORRIDOR_MIN + CORRIDOR_SLOPE * max(0, bottom_frac - HORIZON_FRAC)
# Feature-only settings (no re-extraction): changing them requires a FEATURE_VERSION bump.
HORIZON_FRAC = 0.45     # approximate horizon row as a fraction of H (dashcam mounted level)
CORRIDOR_MIN = 0.03     # half-width at the horizon
CORRIDOR_SLOPE = 0.5    # widening per unit of bottom_frac below the horizon (~0.23 half-width at the frame bottom)

# A track that disappeared while CLOSE (lost_close_n): last box reached the bottom of the usable (unmasked) frame or
# was very wide. Lost = last seen inside the window but more than ALIVE_SEC before t_end.
LOST_BOTTOM_FRAC = 0.95 # y2 >= this fraction of the usable height
LOST_WIDTH_FRAC = 0.35  # or box width >= this fraction of W

# ---------------------------------------------------------------- Model
SEED = 42
N_FOLDS = 5
LABEL_RULE = "alert"    # rev 3.12 (M5: mAP 0.759 vs 0.738). "horizon": label 1 when tte <= LABEL_HORIZON_SEC (Section 3.2);
                        # "alert"  : additionally t_end >= t_alert (L1, Section 18). Training-only: no table rebuild
SAMPLE_WEIGHT = "step"  # "step": each (clip, t_end) time step weighs 1 in total (w_step); "none": every row weighs 1
MODEL_PARAMS = dict(max_iter=300, learning_rate=0.05, max_depth=4,
                    l2_regularization=1.0, class_weight="balanced",
                    random_state=SEED)      # must stay below SEED

# ---------------------------------------------------------------- Demo
CRASH_PRED = 0.5        # alert threshold
DEMO_SCORE_EVERY = 3    # score every N processed frames
SCORE_EMA_ALPHA = 0.5   # display smoothing only
RISK_ORANGE = 0.30      # box colour thresholds
RISK_RED = 0.60