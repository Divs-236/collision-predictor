"""
demo.py - streaming demo (ARCHITECTURE.md 8.11, M8): video -> tracked road users + collision-risk probabilities, live.

    python demo.py path/to/video.mp4                      # play with overlays (q / Esc quits, space pauses)
    python demo.py video.mp4 --save outputs/demo/x.mp4    # also write the annotated video
    python demo.py video.mp4 --no-display --save out.mp4  # headless
    python demo.py video.mp4 --start 25 --end 40          # only this part of the video (seconds)
    python demo.py video.mp4 --fast                       # do not throttle playback to the video's frame rate

Every run also writes the risk timeline to outputs/demo/<video>_scores.csv (--scores to change, --scores "" to skip).

Causal and train/serve-identical: each processed frame goes through the SAME primitives as batch extraction
(signals.FlowStepper / track_step / box_step), the SAME flow-grid code (extract.grid_rows) and the SAME store dtypes
into short rolling buffers; rows come from the SAME features.build_rows and are scored by predict.score_rows with the
final model. The decision time is the latest PROCESS_FPS grid time (<= the current frame), so nothing after it is
needed: the rows equal the rows built from a cached clip at that time (test_m8.py checks this to 1e-6).

Scoring starts after WINDOW + WARMUP_SEC (as in training) and runs every DEMO_SCORE_EVERY processed frames. Each row's
probability is smoothed with an EMA (SCORE_EMA_ALPHA, display only); video risk = max over the scene row and the cars
alive now; ALERT when it reaches CRASH_PRED. Boxes: green < RISK_ORANGE <= orange < RISK_RED <= red, grey = not
scored yet. If the file is a labelled training clip (or an original training video), the timeline marks the alert
and event times.

Imports config, store, signals, features, extract, predict, dataset (first_time). The detector is created here.
"""
import argparse
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

import config
import extract
import predict
import signals
import store
from dataset import first_time

KEEP_SEC = config.WINDOW + 0.5          # rolling-buffer length (features look back WINDOW seconds from t_end)
_EPS = 1e-9
BOX_DTYPES = {f.name: f.type.to_pandas_dtype() for f in store.BOX_SCHEMA}
FRAME_DTYPES = {f.name: f.type.to_pandas_dtype() for f in store.FRAME_SCHEMA}
_NATIVE_COLS = ["t_sec"] + signals.FLOW_STATS + signals.FLOW_DIR     # what extract.grid_rows interpolates

# BGR colours
GREEN, ORANGE, RED, GREY = (80, 200, 60), (0, 160, 255), (50, 50, 235), (170, 170, 170)
WHITE, BLACK, DIM = (255, 255, 255), (0, 0, 0), (120, 120, 120)


# ===================================================================== raw rows, one frame at a time
class Streamer:
    """
    One video, one processed frame at a time -> exactly the rows extract.process_vid stores (boxes on native frames,
    whole-frame flow on the PROCESS_FPS grid), kept for the last `keep_sec` seconds and typed like store.load_raw.

    A grid point g is emitted once a native frame at t >= g has arrived: its value interpolates the native pair
    around g (extract.grid_rows), so it never needs a later frame. A point just past the current frame waits for
    the next one; finish() flushes the end exactly as extract.grid_flow does.
    """

    def __init__(self, meta, keep_sec=KEEP_SEC, parallel=False):
        self.fps = float(meta["fps"])
        self.start_frame = int(meta.get("start_frame", 0))
        self.frame_step = int(meta.get("step", 1))
        self.flow = signals.FlowStepper(int(meta["width"]), int(meta["height"]),
                                        scale=signals.flow_scale(self.fps, self.frame_step))
        self.keep = float(keep_sec)
        self.n = 0                  # processed frames so far
        self.first = None           # first processed native frame
        self.last = None            # latest processed native frame
        self.t_now = None           # its time
        self.tail = []              # native flow rows from the last finite one on (enough for the next grid points)
        self.next_k = None          # index of the next grid point to emit
        self.t_grid = None          # time of the latest emitted grid point (= the decision time)
        self.last_frow = None       # latest native flow row (HUD)
        self.boxes = deque()        # box rows, stored columns
        self.grid = deque()         # frames rows, stored columns
        self.counts = deque()       # (native frame, t_sec, number of boxes) -> n_cars of the grid rows
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="flow") if parallel else None

    def step(self, frame_idx, frame, detect):
        """
        Run the signal primitives on one decoded frame. detect(frame, frame_idx, first) -> track rows.
        parallel=True runs the Farneback flow in a worker thread while the detector runs (both release the GIL;
        same calls, same order per stream, so the same results).
        """
        first = self.n == 0
        if self.pool is not None:
            job = self.pool.submit(self.flow.step, frame, frame_idx, self.fps)
            tracks = detect(frame, frame_idx, first)
            mag, frow = job.result()
        else:
            mag, frow = self.flow.step(frame, frame_idx, self.fps)
            tracks = detect(frame, frame_idx, first)
        box_rows = signals.box_step(tracks, mag, frame.shape)
        self.add(frow, box_rows)
        return box_rows

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)

    def add(self, frow, box_rows):
        """Append one native frame's flow row and box rows (signals output)."""
        idx, t = int(frow["frame"]), float(frow["t_sec"])
        if self.first is None:
            self.first = idx
            self.next_k = extract.grid_range(t, t)[0]
        self.n += 1
        self.last, self.t_now, self.last_frow = idx, t, frow
        self.counts.append((idx, t, len(box_rows)))
        self.boxes.extend({c: r[c] for c in store.BOX_COLS} for r in box_rows)
        self.tail.append(frow)
        self._emit(final=False)
        finite = [i for i, r in enumerate(self.tail) if np.isfinite(r["flow_median"])]
        if finite:
            del self.tail[:finite[-1]]
        self._trim()

    def finish(self):
        """End of video: emit the grid points up to the last frame's grid index (NaN past the last frame)."""
        if self.t_now is not None:
            self._emit(final=True)

    def _emit(self, final):
        k1 = extract.grid_range(self.t_now, self.t_now)[1]
        if k1 < self.next_k:
            return
        gt = np.arange(self.next_k, k1 + 1) / float(config.PROCESS_FPS)
        if not final:
            gt = gt[gt <= self.t_now]
        if not len(gt):
            return
        native = {c: np.array([r[c] for r in self.tail], dtype=float) for c in _NATIVE_COLS}
        out = extract.grid_rows(native, gt, self.fps, self.start_frame, self.frame_step, self.first, self.last,
                                as_frame=False)
        n_at = {f: n for f, _, n in self.counts}
        for j in range(len(gt)):
            row = {c: out[c][j] for c in out}
            row["n_cars"] = n_at.get(int(row["frame"]), 0)
            self.grid.append(row)
        self.next_k += len(gt)
        self.t_grid = float(gt[-1])

    def _trim(self):
        lo = self.t_now - self.keep
        while self.boxes and self.boxes[0]["t_sec"] < lo:
            self.boxes.popleft()
        while self.grid and self.grid[0]["t_sec"] < lo:
            self.grid.popleft()
        while len(self.counts) > 1 and self.counts[0][1] < lo - 1.0:
            self.counts.popleft()

    def tables(self):
        """-> (boxes_df, frames_df) of the buffered seconds, same columns and dtypes as store.load_raw."""
        return _typed(self.boxes, BOX_DTYPES), _typed(self.grid, FRAME_DTYPES)


def _typed(rows, dtypes):
    """Row dicts -> DataFrame typed like store does it (via float64, then the stored int32 / float32)."""
    return pd.DataFrame({c: np.array([r[c] for r in rows], dtype=np.float64).astype(t) for c, t in dtypes.items()})


# ===================================================================== risk state (display smoothing)
def ema(prev, x, alpha=config.SCORE_EMA_ALPHA):
    return float(x) if prev is None else float(alpha * x + (1 - alpha) * prev)


class Risk:
    """Per-row EMA of the model's probabilities; rows that disappear are dropped. Display only."""

    def __init__(self, alpha=config.SCORE_EMA_ALPHA):
        self.alpha = alpha
        self.ema = {}               # track_id (-1 = scene row) -> smoothed probability
        self.video = None           # max of ema = video risk
        self.top = None             # track id holding the max
        self.history = []           # one dict per scoring step

    def update(self, t_end, rows):
        p = rows["p"].to_numpy(float)
        ids = rows["track_id"].to_numpy(int)
        self.ema = {int(t): ema(self.ema.get(int(t)), pi, self.alpha) for t, pi in zip(ids, p)}
        self.top = max(self.ema, key=lambda t: (self.ema[t], -t))
        self.video = self.ema[self.top]
        self.history.append({"t_end": float(t_end), "risk": self.video, "raw_max": float(p.max()),
                             "scene": float(p[0]), "top_track": int(self.top), "n_rows": len(rows),
                             "alert": bool(self.video >= config.CRASH_PRED)})

    @property
    def alert(self):
        return self.video is not None and self.video >= config.CRASH_PRED

    def frame(self):
        return pd.DataFrame(self.history, columns=["t_end", "risk", "raw_max", "scene", "top_track", "n_rows",
                                                   "alert"])


def risk_color(p):
    if p is None or not np.isfinite(p):
        return GREY
    return RED if p >= config.RISK_RED else ORANGE if p >= config.RISK_ORANGE else GREEN


# ===================================================================== video IO
def stream_frames(cap, start_frame, end_frame, step):
    """extract.iter_frames for live use: same seek and frame selection, but stops quietly at the end of the stream."""
    cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
    actual = cap.get(cv.CAP_PROP_POS_FRAMES)
    if actual != start_frame:
        raise IOError(f"Seek failed: asked for frame {start_frame}, decoder is at {actual}")
    idx = start_frame
    while end_frame is None or idx < end_frame:
        if not cap.grab():
            return
        if (idx - start_frame) % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                return
            yield idx, frame
        idx += 1


class Prefetch:
    """Iterate a generator in a background thread (decoding overlaps processing). close() stops it."""
    _END = object()

    def __init__(self, gen, size=8):
        self.q = queue.Queue(size)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._work, args=(gen,), daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _work(self, gen):
        try:
            for item in gen:
                if not self._put(item):
                    return
            self._put(self._END)
        except BaseException as e:                      # re-raised in the consumer
            self._put(e)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is self._END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


class AsyncWriter:
    """cv.VideoWriter fed from a background thread (encoding overlaps processing)."""

    def __init__(self, path, fps, size):
        self.vw = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.vw.isOpened():
            raise IOError(f"Cannot write {path}")
        self.q = queue.Queue(32)
        self.error = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        while True:
            img = self.q.get()
            if img is None:
                return
            try:
                self.vw.write(img)
            except Exception as e:
                self.error = e

    def write(self, img):
        if self.error is not None:
            raise self.error
        self.q.put(img)

    def close(self):
        self.q.put(None)
        self.thread.join()
        self.vw.release()


def video_meta(cap, start=0.0, end=None):
    """Same keys as a cached meta.json (extract.process_vid) for the processed part [start, end) of the video."""
    vm = extract.read_video_meta(cap)
    fps = vm["fps"]
    duration = vm["frame_count"] / fps if vm["frame_count"] > 0 else float("inf")
    start = max(0.0, float(start or 0.0))
    end = duration if end is None else min(float(end), duration)
    if not end > start:
        raise ValueError(f"empty range: start {start:.2f} s, end {end:.2f} s (video {duration:.2f} s)")
    return {**vm, "start_sec": start, "end_sec": end, "start_frame": int(start * fps),
            "end_frame": int(end * fps) if np.isfinite(end) else None,
            "step": max(1, round(fps / config.PROCESS_FPS)), "processed_fps": float(config.PROCESS_FPS)}


def yolo_detector(yolo, fps):
    return lambda frame, idx, first: signals.track_step(yolo, frame, idx, fps, first)


def known_events(video_path):
    """(t_alert, t_event) in the file's own time if it is a labelled training clip or original training video."""
    p = Path(video_path).resolve()
    for folder, csv in ((config.TRAIN_CLIPS_DIR, config.TRAIN_CLIPS_CSV), (config.TRAIN_DIR, config.TRAIN_CSV)):
        try:
            if p.parent != Path(folder).resolve() or not Path(csv).is_file():
                continue
            lab = pd.read_csv(csv, dtype=str)
            lab.columns = [c.strip().lower() for c in lab.columns]
            row = lab[lab["id"].map(store.norm_id) == store.norm_id(p.stem)]
            if len(row) and str(row["target"].iloc[0]).strip() == "1":
                return float(row["time_of_alert"].iloc[0]), float(row["time_of_event"].iloc[0])
            return None
        except (OSError, KeyError, ValueError):
            return None
    return None


# ===================================================================== drawing
def _panel(img, x0, y0, x1, y1, alpha=0.55):
    """Darken a rectangle in place (translucent HUD background)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - alpha)).astype(img.dtype)


def _text(img, s, org, scale, color=WHITE, thick=1):
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 2, cv.LINE_AA)
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv.LINE_AA)


def draw(frame, box_rows, risk, hud):
    """Annotated copy of `frame`. hud: t, first, duration, events, proc_fps, flow, warm."""
    img = frame.copy()
    h, w = img.shape[:2]
    s = h / 720.0
    th = max(1, round(2 * s))

    # ---- boxes
    for r in box_rows:
        p = risk.ema.get(int(r["track_id"]))
        col = risk_color(p)
        x1, y1, x2, y2 = (int(round(r[k])) for k in ("x1", "y1", "x2", "y2"))
        cv.rectangle(img, (x1, y1), (x2, y2), col, th + (1 if p is not None and p >= config.RISK_RED else 0),
                     cv.LINE_AA)
        label = f"#{int(r['track_id'])}" + (f" {p:.2f}" if p is not None else "")
        fs = 0.5 * s
        (tw, tth), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y1 - 4 if y1 - tth - 8 > 0 else y2 + tth + 6
        cv.rectangle(img, (x1, ty - tth - 4), (x1 + tw + 6, ty + 3), col, -1)
        cv.putText(img, label, (x1 + 3, ty), cv.FONT_HERSHEY_SIMPLEX, fs, BLACK, 1, cv.LINE_AA)

    # ---- top-left panel: risk bar + numbers
    pw, ph, m = int(360 * s), int(128 * s), int(12 * s)
    _panel(img, m, m, m + pw, m + ph)
    x, y = m + int(12 * s), m + int(30 * s)
    v = risk.video
    _text(img, "RISK " + (f"{v:.2f}" if v is not None else "--"), (x, y), 0.75 * s, risk_color(v), max(1, round(2 * s)))
    bx0, bx1, by0, by1 = x + int(140 * s), m + pw - int(14 * s), y - int(18 * s), y + int(2 * s)
    cv.rectangle(img, (bx0, by0), (bx1, by1), DIM, 1)
    if v is not None:
        cv.rectangle(img, (bx0, by0), (bx0 + int((bx1 - bx0) * min(1.0, v)), by1), risk_color(v), -1)
    tx = bx0 + int((bx1 - bx0) * config.CRASH_PRED)
    cv.line(img, (tx, by0 - int(4 * s)), (tx, by1 + int(4 * s)), WHITE, 1)
    fs = 0.5 * s
    lines = [f"t {hud['t']:6.2f} s    cars {len(box_rows):2d}    flow {hud['flow']:.1f}"]
    if v is None:
        lines.append(f"warming up: scores from {hud['first']:.1f} s")
    else:
        h0 = risk.history[-1]
        top = "scene" if risk.top == -1 else f"#{risk.top}"
        lines.append(f"scene {h0['scene']:.2f}    raw max {h0['raw_max']:.2f}    top {top}")
    lines.append(f"processing {hud['proc_fps']:4.1f} fps")
    for i, line in enumerate(lines):
        _text(img, line, (x, y + int((26 + 24 * i) * s)), fs, WHITE if i < 2 else GREY)

    # ---- alert banner
    if risk.alert:
        msg = f"COLLISION RISK  {v:.2f}"
        (tw, tth), _ = cv.getTextSize(msg, cv.FONT_HERSHEY_SIMPLEX, 1.0 * s, max(1, round(2 * s)))
        cx = w // 2
        bw = tw + int(40 * s)
        cv.rectangle(img, (cx - bw // 2, m), (cx + bw // 2, m + tth + int(24 * s)), RED, -1)
        cv.putText(img, msg, (cx - tw // 2, m + tth + int(12 * s)), cv.FONT_HERSHEY_SIMPLEX, 1.0 * s, WHITE,
                   max(1, round(2 * s)), cv.LINE_AA)

    # ---- timeline (drawn over the blurred bottom strip, which the pipeline never looks at)
    hu = signals.usable_height(h)
    y0, y1 = max(hu, h - int(100 * s)), h
    if y1 - y0 > 20:
        _panel(img, 0, y0, w, y1, 0.6)
        gx0, gx1 = int(16 * s), w - int(16 * s)
        gy0, gy1 = y0 + int(14 * s), y1 - int(22 * s)
        t0 = hud["start"]
        span = max(hud["duration"] - t0, hud["t"] - t0, 1e-6)
        X = lambda t: int(gx0 + (gx1 - gx0) * (t - t0) / span)
        Y = lambda p: int(gy1 - (gy1 - gy0) * min(1.0, max(0.0, p)))
        cv.line(img, (gx0, Y(config.CRASH_PRED)), (gx1, Y(config.CRASH_PRED)), DIM, 1)
        _text(img, f"{config.CRASH_PRED:.1f}", (gx0 + 2, Y(config.CRASH_PRED) - 3), 0.4 * s, DIM)
        if hud["events"]:
            for t_ev, name, col in zip(hud["events"], ("alert", "event"), (ORANGE, RED)):
                if t0 <= t_ev <= t0 + span:
                    cv.line(img, (X(t_ev), gy0), (X(t_ev), gy1), col, 1)
                    _text(img, name, (X(t_ev) + 3, gy0 + int(10 * s)), 0.4 * s, col)
        if len(risk.history) > 1:
            pts = np.array([[X(r["t_end"]), Y(r["risk"])] for r in risk.history], np.int32)
            cv.polylines(img, [pts], False, WHITE, max(1, round(1.5 * s)), cv.LINE_AA)
        cv.line(img, (X(hud["t"]), gy0), (X(hud["t"]), gy1), GREY, 1)
        _text(img, f"{t0:.0f} s", (gx0, y1 - int(6 * s)), 0.4 * s, GREY)
        end_lbl = f"{t0 + span:.0f} s"
        (tw, _), _ = cv.getTextSize(end_lbl, cv.FONT_HERSHEY_SIMPLEX, 0.4 * s, 1)
        _text(img, end_lbl, (gx1 - tw, y1 - int(6 * s)), 0.4 * s, GREY)
        _text(img, "video risk (EMA)", (w // 2 - int(60 * s), y1 - int(6 * s)), 0.4 * s, GREY)
    return img


# ===================================================================== main loop
def run(video_path, save_path=None, show=True, scores_path="auto", start=0.0, end=None, realtime=True,
        model=None, yolo=None, on_score=None, log=print):
    """
    Stream one video. Returns the risk timeline (DataFrame: t_end, risk, raw_max, scene, top_track, n_rows, alert).
    model = (classifier, feature_names) (default: predict.load_model()); yolo = detector object (default: the
    OpenVINO model in config.MODEL). on_score(t_end, boxes_df, frames_df, rows) is called at every scoring step
    (test_m8.py uses it for the parity check).
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    clf, names = model if model is not None else predict.load_model()
    if yolo is None:
        from ultralytics import YOLO                                   # slow import: only when needed
        yolo = YOLO(str(config.MODEL), task="detect")

    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    writer = reader = streamer = None
    try:
        meta = video_meta(cap, start, end)
        fps, step = meta["fps"], meta["step"]
        t_first = first_time(meta)
        duration = meta["end_sec"] if np.isfinite(meta["end_sec"]) else meta["start_sec"]
        events = known_events(video_path)
        streamer, risk = Streamer(meta, parallel=True), Risk()
        detect = yolo_detector(yolo, fps)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            writer = AsyncWriter(save_path, fps / step, (meta["width"], meta["height"]))
        win = "Car Collision Prediction demo"
        if show:
            cv.namedWindow(win, cv.WINDOW_NORMAL)
            cv.resizeWindow(win, min(meta["width"], 1280), int(min(meta["width"], 1280) * meta["height"]
                                                                / meta["width"]))

        log(f"{video_path.name}: {meta['width']}x{meta['height']} @ {fps:.2f} fps, "
            f"{meta['start_sec']:.1f}-{duration:.1f} s; scores from {t_first:.1f} s every "
            f"{config.DEMO_SCORE_EVERY} frames" + (f"; labelled: alert {events[0]:.2f} s, event {events[1]:.2f} s"
                                                   if events else ""))
        t_wall0 = time.perf_counter()
        proc = deque(maxlen=30)
        last_scored = None
        quit_ = False
        reader = Prefetch(stream_frames(cap, meta["start_frame"], meta["end_frame"], step))
        for n, (idx, frame) in enumerate(reader):
            tic = time.perf_counter()
            box_rows = streamer.step(idx, frame, detect)
            t_end = streamer.t_grid
            if (n % config.DEMO_SCORE_EVERY == 0 and t_end is not None and t_end >= t_first - _EPS
                    and t_end != last_scored):
                boxes, frames = streamer.tables()
                rows = predict.score_rows(clf, names, boxes, frames, meta, t_end)
                risk.update(t_end, rows)
                last_scored = t_end
                if on_score is not None:
                    on_score(t_end, boxes, frames, rows)
            proc.append(time.perf_counter() - tic)

            if show or writer is not None:
                fm = streamer.last_frow["flow_median"]
                hud = {"t": idx / fps, "first": t_first, "start": meta["start_sec"], "duration": duration,
                       "events": events, "proc_fps": len(proc) / max(sum(proc), 1e-9),
                       "flow": float(fm) if np.isfinite(fm) else 0.0}
                img = draw(frame, box_rows, risk, hud)
                if writer is not None:
                    writer.write(img)
                if show:
                    cv.imshow(win, img)
                    delay = 1
                    if realtime:
                        target = t_wall0 + (n + 1) * step / fps
                        delay = max(1, int((target - time.perf_counter()) * 1000))
                    key = cv.waitKey(delay) & 0xFF
                    if key == ord(" "):
                        paused = time.perf_counter()
                        while True:
                            key = cv.waitKey(50) & 0xFF
                            if key in (ord(" "), ord("q"), 27) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                                break
                        t_wall0 += time.perf_counter() - paused
                    if key in (ord("q"), 27) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                        quit_ = True
                        break
        streamer.finish()
    finally:
        if reader is not None:
            reader.close()                                  # stop decoding before the capture is released
        cap.release()
        if streamer is not None:
            streamer.close()
        if writer is not None:
            writer.close()
        if show:
            cv.destroyAllWindows()

    df = risk.frame()
    elapsed = time.perf_counter() - t_wall0
    if scores_path:
        path = Path(scores_path) if scores_path != "auto" else store.output_path("demo") / f"{video_path.stem}_scores.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format="%.4f")
        log(f"risk timeline -> {path}")
    if save_path:
        log(f"annotated video -> {save_path}")
    log(summarize(df, events, streamer.n, elapsed, quit_))
    return df


def summarize(df, events, n_frames, elapsed, stopped=False):
    msg = [f"{n_frames} frames in {elapsed:.1f} s ({n_frames / max(elapsed, 1e-9):.1f} fps)"
           + (" - stopped by the user" if stopped else "")]
    if not len(df):
        msg.append("no scores (video shorter than the warm-up)")
        return "\n".join(msg)
    k = int(df["risk"].idxmax())
    msg.append(f"max risk {df['risk'].iloc[k]:.2f} at {df['t_end'].iloc[k]:.2f} s; "
               f"{int(df['alert'].sum())} of {len(df)} scoring steps at or above {config.CRASH_PRED}")
    al = df[df["alert"]]
    if events:
        t_alert, t_event = events
        pre = df[df["t_end"] < t_event]
        first = pre[pre["alert"]]
        msg.append(f"labelled alert {t_alert:.2f} s, event {t_event:.2f} s: max risk before the event "
                   f"{pre['risk'].max() if len(pre) else float('nan'):.2f}; "
                   + (f"first ALERT at {first['t_end'].iloc[0]:.2f} s ({t_event - first['t_end'].iloc[0]:.2f} s "
                      f"before the event)" if len(first) else "no ALERT before the event"))
    elif len(al):
        msg.append(f"first ALERT at {al['t_end'].iloc[0]:.2f} s")
    return "\n".join(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--save", help="write the annotated video here (.mp4)")
    ap.add_argument("--no-display", action="store_true", help="do not open a window")
    ap.add_argument("--start", type=float, default=0.0, help="start at this time (s)")
    ap.add_argument("--end", type=float, help="stop at this time (s)")
    ap.add_argument("--fast", action="store_true", help="do not throttle playback to the video frame rate")
    ap.add_argument("--scores", default="auto", help='risk timeline CSV (default outputs/demo/<video>_scores.csv; '
                                                     '"" = do not write)')
    a = ap.parse_args()
    run(a.video, save_path=a.save, show=not a.no_display, scores_path=a.scores or None, start=a.start, end=a.end,
        realtime=not a.fast)


if __name__ == "__main__":
    main()
