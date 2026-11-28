"""
signals.py - per-frame primitives (ARCHITECTURE.md Section 8.3). Imports config only.

The single implementation of "how a frame becomes raw signals", shared by extract.py (batch) and demo.py (live):

    FlowStepper.step   whole-frame Farneback flow -> (magnitude image, frame row)
    track_step         YOLO + ByteTrack on the masked frame -> track rows
    box_step           per-box flow statistics + best overlapping partner -> box rows (Section 6.1)

Everything is stateless per frame apart from FlowStepper.prev and the tracker state held by the YOLO model object.

Whole-frame flow direction (RAW v3): flow_dx / flow_dy = mean signed flow (> 0: image content moves right / down;
e.g. the camera yawing left gives dx > 0, the nose pitching down under hard braking shifts dy), flow_div = mean
divergence du/dx + dv/dy of the flow field (> 0: the image expands, i.e. forward motion / approaching surfaces).

Flow units: magnitudes are multiplied by `scale` = flow_scale(fps, step) = (fps / step) / PROCESS_FPS, i.e. expressed
in "px per 1/PROCESS_FPS s", so 24-31 fps videos look alike. Scaling the magnitude image (not only the whole-frame
statistics) makes per-box flow and scene flow directly comparable (rev 3.3).
"""
import cv2 as cv
import numpy as np

import config

FLOW_STATS = ["flow_mean", "flow_median", "flow_std", "flow_max"]                 # magnitude statistics (>= 0)
FLOW_DIR = ["flow_dx", "flow_dy", "flow_div"]                                      # signed whole-frame direction (RAW v3)
FRAME_ROW_COLS = ["frame", "t_sec"] + FLOW_STATS + FLOW_DIR                        # + n_cars, added by the caller
TRACK_COLS = ["frame", "t_sec", "track_id", "x1", "y1", "x2", "y2", "conf", "cls"]
BOX_ROW_COLS = ["frame", "t_sec", "track_id", "x1", "y1", "x2", "y2"] + FLOW_STATS + ["best_partner", "best_iou", "cls"]

_NAN_STATS = {c: np.nan for c in FLOW_STATS}
_NAN_DIR = {c: np.nan for c in FLOW_DIR}


# ------------------------------------------------------------------ geometry helpers
def usable_height(height: int) -> int:
    """Rows kept after cutting the blurred bottom strip (BOTTOM_MASK_PX is defined for a MASK_REF_HEIGHT-tall frame)."""
    return height - int(round(config.BOTTOM_MASK_PX * height / config.MASK_REF_HEIGHT))


def mask_frame(frame):
    """Crop off the blurred bottom strip. Top-left origin is unchanged, so box coordinates stay valid."""
    return frame[:usable_height(frame.shape[0])]


def flow_size(width: int, masked_height: int) -> tuple[int, int]:
    """(w, h) of the flow image. int() truncation is kept from rev 2 so M2 matches the Step 0 snapshot."""
    return config.FLOW_WIDTH, int(config.FLOW_WIDTH / width * masked_height)


def flow_scale(fps: float, step: int = 1) -> float:
    """Factor turning 'px per processed native step' into 'px per 1/PROCESS_FPS s'."""
    return (float(fps) / step) / float(config.PROCESS_FPS)


def _direction(flow, scale: float) -> dict:
    """Mean signed flow and mean divergence of a (h, w, 2) flow field, in the same time units as the magnitudes."""
    u, v = flow[..., 0], flow[..., 1]
    div = np.gradient(u, axis=1) + np.gradient(v, axis=0)
    return {"flow_dx": float(u.mean()) * scale, "flow_dy": float(v.mean()) * scale, "flow_div": float(div.mean()) * scale}


def _stats(a) -> dict:
    return {"flow_mean": float(a.mean()), "flow_median": float(np.median(a)),
            "flow_std": float(a.std()), "flow_max": float(a.max())}


# ------------------------------------------------------------------ whole-frame flow
class FlowStepper:
    def __init__(self, width: int, height: int, scale: float = 1.0):
        """width, height = ORIGINAL frame size (mask applied inside step). scale = flow_scale(fps, step)."""
        self.size = flow_size(width, usable_height(height))
        self.scale = float(scale)
        self.prev = None

    def step(self, frame, frame_idx: int, fps: float):
        """-> (mag | None, frame_row). mag = scaled flow magnitude image of the masked frame (None on the first call)."""
        grey = cv.resize(cv.cvtColor(mask_frame(frame), cv.COLOR_BGR2GRAY), self.size, interpolation=cv.INTER_AREA)
        row = {"frame": frame_idx, "t_sec": frame_idx / fps, **_NAN_STATS, **_NAN_DIR}
        mag = None
        if self.prev is not None:
            flow = cv.calcOpticalFlowFarneback(self.prev, grey, None, **config.FARNEBACK)
            mag, _ = cv.cartToPolar(flow[..., 0], flow[..., 1])
            if self.scale != 1.0:
                mag = mag * np.float32(self.scale)
            row.update(_stats(mag))
            row.update(_direction(flow, self.scale))
        self.prev = grey
        return mag, row


# ------------------------------------------------------------------ detection + tracking
def track_step(model, frame, frame_idx: int, fps: float, first: bool) -> list[dict]:
    """YOLO + ByteTrack on the masked frame. first=True starts a fresh tracker (one per video)."""
    res = model.track(mask_frame(frame),
                      persist=not first,
                      conf=config.MODEL_CONF,
                      imgsz=list(config.IMG_SIZE) if isinstance(config.IMG_SIZE, tuple) else config.IMG_SIZE,
                      classes=config.VEHICLE_IDS,
                      tracker=str(config.TRACKER),
                      device=config.DEVICE,
                      verbose=False)

    boxes = res[0].boxes
    if boxes is None or boxes.id is None:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    return [{"frame": frame_idx, "t_sec": frame_idx / fps, "track_id": int(i),
             "x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d),
             "conf": float(p), "cls": int(k)}
            for (a, b, c, d), i, p, k in zip(xyxy, ids, conf, cls)]


# ------------------------------------------------------------------ per-box signals
def box_flow_stats(mag, box: dict, sx: float, sy: float) -> dict:
    """Flow-magnitude statistics inside `box` (original-frame pixels). NaN if no flow yet or the box is empty/clipped."""
    if mag is None:
        return dict(_NAN_STATS)
    fh, fw = mag.shape[:2]
    xa = int(np.clip(np.floor(box["x1"] * sx), 0, fw))
    xb = int(np.clip(np.ceil(box["x2"] * sx), 0, fw))
    ya = int(np.clip(np.floor(box["y1"] * sy), 0, fh))
    yb = int(np.clip(np.ceil(box["y2"] * sy), 0, fh))
    if xb <= xa or yb <= ya:
        return dict(_NAN_STATS)
    return _stats(mag[ya:yb, xa:xb])


def _iou(a: dict, b: dict) -> float:
    iw = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    ih = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return float(min(1.0, inter / union)) if union > 0 else 0.0


def best_partners(box_rows: list[dict]) -> dict:
    """
    track_id -> (partner_id, iou): the other box with the highest size-filtered IoU (detect.py S2 filter:
    min/max width < IOU_SIZE_RATIO -> IoU counts as 0). Ties: lowest track_id wins. No overlap -> (-1, 0.0).
    """
    rows = sorted(box_rows, key=lambda r: r["track_id"])
    best = {r["track_id"]: (-1, 0.0) for r in rows}
    for i in range(len(rows)):
        a = rows[i]
        wa = a["x2"] - a["x1"]
        for j in range(i + 1, len(rows)):
            b = rows[j]
            wb = b["x2"] - b["x1"]
            hi = max(wa, wb)
            if hi <= 0 or min(wa, wb) / hi < config.IOU_SIZE_RATIO:
                continue
            u = _iou(a, b)
            if u > best[a["track_id"]][1]:          # strict '>' + sorted order = lowest id wins ties
                best[a["track_id"]] = (b["track_id"], u)
            if u > best[b["track_id"]][1]:
                best[b["track_id"]] = (a["track_id"], u)
    return best


def box_step(track_rows: list[dict], mag, frame_shape) -> list[dict]:
    """
    Track rows of one frame -> box rows (Section 6.1 columns + conf/cls, which the caller drops before storing).
    frame_shape = ORIGINAL frame shape; mag covers the masked area only, so sy uses usable_height.
    """
    h, w = frame_shape[:2]
    if mag is not None:
        fh, fw = mag.shape[:2]
        sx, sy = fw / w, fh / usable_height(h)
    else:
        sx = sy = 0.0
    partners = best_partners(track_rows)
    out = []
    for r in track_rows:
        p, u = partners[r["track_id"]]
        out.append({**r, **box_flow_stats(mag, r, sx, sy), "best_partner": int(p), "best_iou": float(u)})
    return out
