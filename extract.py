"""
extract.py - batch extraction (ARCHITECTURE.md Section 8.4): one video -> (boxes_df, frames_df, meta).

All per-frame maths lives in signals.py (shared with demo.py). This file only handles video IO, choosing the segment,
feeding each decoded frame (decoded ONCE) through the primitives, and putting whole-frame flow on the time grid.
Imports config and signals only. The YOLO model is created by the caller and passed in.

Rates (rev 3.3):
  boxes   one row per tracked road user per NATIVE processed frame (t_sec = frame / fps). Per-box flow is in
          "px per 1/PROCESS_FPS s" (FlowStepper scales the magnitude image).
  frames  whole-frame flow on the PROCESS_FPS grid t = k / PROCESS_FPS inside the processed time range, linearly
          interpolated between real frame pairs (never extrapolated: leading grid points stay NaN). `frame` = nearest
          processed native frame; `n_cars` = number of boxes at that frame. RAW v3 adds the signed whole-frame
          direction columns flow_dx / flow_dy / flow_div (same grid, same interpolation, same units).
          boxes also carry `cls` (COCO class id) from RAW v3.
"""
import cv2 as cv
import numpy as np
import pandas as pd

import config
import signals
from signals import FLOW_DIR, FLOW_STATS

_GRID_VALUES = FLOW_STATS + FLOW_DIR                     # everything put on the time grid by grid_flow
FRAMES_COLS = ["frame", "t_sec"] + FLOW_STATS + ["n_cars"] + FLOW_DIR
BOXES_COLS = signals.BOX_ROW_COLS
MODES = ("auto", "last")


def iter_frames(cap, start_frame, end_frame, step):
    """Yield (absolute_frame_idx, frame) for every `step`-th frame in [start_frame, end_frame)."""
    cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
    actual = cap.get(cv.CAP_PROP_POS_FRAMES)
    if actual != start_frame:
        raise IOError(f"Seek failed: asked for frame {start_frame}, decoder is at {actual}")

    for frame_idx in range(start_frame, end_frame):
        if not cap.grab():
            raise IOError(f"Frame {frame_idx} not grabbed")
        if (frame_idx - start_frame) % step != 0:
            continue
        ret, frame = cap.retrieve()
        if not ret:
            raise IOError(f"Cannot retrieve frame {frame_idx}")
        yield frame_idx, frame


def choose_segment(duration, event_time, rng, mode="auto"):
    """
    -> (start_sec, end_sec), at most SEGMENT_SEC long.
      mode "last": the final SEGMENT_SEC of the video (test clips; deterministic)
      mode "auto": positive (event known) -> segment ending at min(event + POST_EVENT_SEC, duration)
                   otherwise              -> whole video if <= SEGMENT_SEC, else a random SEGMENT_SEC window
    event_time is relative to the start of the file (clip-relative for the training clips).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    seg = float(config.SEGMENT_SEC)

    if mode == "last":
        return max(0.0, duration - seg), float(duration)
    if not pd.isna(event_time):
        end = min(float(event_time) + config.POST_EVENT_SEC, float(duration))
        return max(0.0, end - seg), end
    if duration <= seg:
        return 0.0, float(duration)
    start = float(rng.uniform(0, duration - seg))
    return start, start + seg


GRID_EPS = 1e-6            # grid index rounding tolerance (in grid steps)


def grid_range(t_first, t_last):
    """(k0, k1): indices of the PROCESS_FPS grid points k / PROCESS_FPS inside [t_first, t_last] (with GRID_EPS)."""
    p = float(config.PROCESS_FPS)
    return int(np.ceil(t_first * p - GRID_EPS)), int(np.floor(t_last * p + GRID_EPS))


def grid_rows(native, gt, fps, start_frame, step, first, last, as_frame=True):
    """
    Whole-frame flow at grid times `gt`, linearly interpolated between the finite native rows (NaN outside them).
    `frame` = nearest processed native frame, clipped to [first, last]. Shared by grid_flow (batch) and demo.py
    (one native frame at a time), so both produce the same rows: a value at g only uses the native pair around g.
    `native`: DataFrame or dict of arrays (t_sec + the flow columns); as_frame=False returns a dict of arrays.
    """
    cols = ["frame", "t_sec"] + _GRID_VALUES
    gt = np.asarray(gt, dtype=float)
    t = np.asarray(native["t_sec"], dtype=float)
    near = start_frame + step * np.rint((gt * fps - start_frame) / step)     # snap to frames that were processed
    out = {"frame": np.clip(near, first, last).astype(np.int64), "t_sec": gt}

    ok = np.isfinite(np.asarray(native["flow_median"], dtype=float))
    for c in _GRID_VALUES:
        if ok.any():
            out[c] = np.interp(gt, t[ok], np.asarray(native[c], dtype=float)[ok], left=np.nan, right=np.nan)
        else:
            out[c] = np.full(len(gt), np.nan)
    return pd.DataFrame(out, columns=cols) if as_frame else out


def grid_flow(native, fps, start_frame, step):
    """
    Native-rate whole-frame flow rows -> rows on the PROCESS_FPS grid (k / PROCESS_FPS s, inside the native range).
    Values are already scaled by FlowStepper; this only interpolates. `frame` = nearest PROCESS-ed native frame.
    """
    cols = ["frame", "t_sec"] + _GRID_VALUES
    if len(native) == 0:
        return pd.DataFrame({c: [] for c in cols}, columns=cols)

    t = native["t_sec"].to_numpy(float)
    k0, k1 = grid_range(t[0], t[-1])
    gt = np.arange(k0, k1 + 1) / float(config.PROCESS_FPS)
    first, last = int(native["frame"].iloc[0]), int(native["frame"].iloc[-1])
    return grid_rows(native, gt, fps, start_frame, step, first, last)


def assemble(native_rows, box_rows, fps, start_frame, step):
    """Per-frame signal rows of one video -> (boxes_df, frames_df) in the stored layout (store.save_raw types them)."""
    boxes = pd.DataFrame(box_rows, columns=BOXES_COLS)          # conf dropped (not stored); cls kept (RAW v3)
    frames = grid_flow(pd.DataFrame(native_rows, columns=signals.FRAME_ROW_COLS), fps, start_frame, step)
    counts = boxes.groupby("frame").size()
    frames["n_cars"] = counts.reindex(frames["frame"]).fillna(0).astype(np.int64).to_numpy()
    return boxes, frames[FRAMES_COLS]


def read_video_meta(cap):
    fps = cap.get(cv.CAP_PROP_FPS)
    if not fps > 0:
        raise IOError("FPS = 0")
    return {"width": int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(fps),
            "frame_count": int(cap.get(cv.CAP_PROP_FRAME_COUNT))}


def process_vid(video_id, vid_path, event_time, rng, model, mode="auto"):
    """-> (boxes_df, frames_df, meta) ready for store.save_raw. A fresh tracker is started for this video."""
    cap = cv.VideoCapture(str(vid_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Cannot open {vid_path}")

    try:
        vm = read_video_meta(cap)
        fps, width, height = vm["fps"], vm["width"], vm["height"]
        start, end = choose_segment(vm["frame_count"] / fps, event_time, rng, mode)
        start_frame, end_frame = int(start * fps), int(end * fps)
        step = max(1, round(fps / config.PROCESS_FPS))                    # 1 for every 15-44 fps video

        stepper = signals.FlowStepper(width, height, scale=signals.flow_scale(fps, step))
        native_rows, box_rows = [], []
        for n, (idx, frame) in enumerate(iter_frames(cap, start_frame, end_frame, step)):
            mag, frow = stepper.step(frame, idx, fps)
            tracks = signals.track_step(model, frame, idx, fps, first=(n == 0))
            box_rows += signals.box_step(tracks, mag, frame.shape)
            native_rows.append(frow)
    finally:
        cap.release()

    boxes, frames = assemble(native_rows, box_rows, fps, start_frame, step)

    meta = {"video_id": video_id, **vm,
            "start_sec": float(start), "end_sec": float(end),
            "start_frame": start_frame, "end_frame": end_frame, "step": step,
            "processed_fps": float(config.PROCESS_FPS), "mode": mode,
            "n_native_frames": len(native_rows)}
    return boxes, frames, meta
