"""
test_m8.py - M8 acceptance for demo.py (ARCHITECTURE.md 8.11, Section 9 parity requirement).

    python test_m8.py           # synthetic (no GPU): the streaming flow grid equals extract.grid_flow at every fps /
                                #   step tried; end to end on generated videos with a scripted detector, the demo's
                                #   rows equal the rows built from extract.process_vid -> store.save_raw -> load_raw at
                                #   every scoring step (1e-6); frame reading, buffers, warm-up, EMA / alert, labels
    python test_m8.py --real    # + the same parity on real clips with the real detector and the final model
                                #   (train clips at several fps and a test clip that starts mid-video)
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

import config
import demo
import extract
import features
import predict
import signals
import store
from dataset import first_time
from features import FEATURE_NAMES

TOL = 1e-6


class StubModel:
    """Deterministic stand-in for the classifier: a squashed sum of the (NaN-filled) features."""

    def predict_proba(self, X):
        v = np.nan_to_num(np.asarray(X, float)).sum(axis=1)
        p = 1 / (1 + np.exp(-np.tanh(v / 50)))
        return np.column_stack([1 - p, p])


# ------------------------------------------------------------------ scripted detector (ultralytics-like results)
class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, rows):
        a = np.array(rows, float).reshape(-1, 7)
        self.xyxy, self.id, self.conf, self.cls = _T(a[:, 1:5]), _T(a[:, 0]), _T(a[:, 5]), _T(a[:, 6])


class _Res:
    def __init__(self, rows):
        self.boxes = _Boxes(rows) if rows else type("B", (), {"id": None})()


class FakeYolo:
    """track() returns scripted boxes for the k-th frame since the last persist=False call (a new video)."""

    def __init__(self, width=640, usable=310):
        self.W, self.H = width, usable
        self.k = -1

    def track(self, frame, persist=False, **kw):
        assert frame.shape[0] == self.H, "the detector must see the masked frame"
        self.k = self.k + 1 if persist else 0
        return [_Res(self.script(self.k))]

    def script(self, k):
        W, H = self.W, self.H
        if k < 3:
            return []                                            # nothing tracked yet (boxes.id is None)
        out = []
        w = 40 + 1.2 * k                                         # 1: lead car in the ego path, approaching
        y2 = min(H - 1, 180 + 0.9 * k)
        out.append((1, W / 2 - w / 2, y2 - 0.7 * w, W / 2 + w / 2, y2, 0.9, 2))
        out.append((4, W / 2 - w / 2 + 0.3 * w, y2 - 0.75 * w, W / 2 + w / 2 + 0.3 * w, y2 - 0.05 * w, 0.6, 2))
        if k >= 20:                                              # 2: cut-in from the left
            x = min(100 + 1.5 * (k - 20), 260)
            out.append((2, x, 160, x + 70, 215, 0.8, 7))
        if k < 100:                                              # 3: close, wide car that vanishes (lost close)
            out.append((3, 20, H - 60, 260, H - 4, 0.7, 2))
        if k % 2 == 0:                                           # 5: pedestrian, seen every other frame
            out.append((5, W - 90, 150, W - 70, 200, 0.4, 0))
        return out


# ------------------------------------------------------------------ helpers
@contextmanager
def sandbox():
    keys = ("CACHE_DIR", "OUTPUT_DIR", "TRAIN_CLIPS_DIR", "TRAIN_CLIPS_CSV", "TRAIN_DIR", "TRAIN_CSV")
    saved = {k: getattr(config, k) for k in keys}
    root = Path(tempfile.mkdtemp(prefix="m8_"))
    try:
        config.CACHE_DIR = root / "cache"
        config.OUTPUT_DIR = root / "out"
        config.TRAIN_CLIPS_DIR = root / "clips"
        config.TRAIN_CLIPS_CSV = root / "clips" / "train.csv"
        config.TRAIN_DIR = root / "orig"
        config.TRAIN_CSV = root / "orig" / "train.csv"
        yield root
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        shutil.rmtree(root, ignore_errors=True)


def write_video(path, fps, n_frames, size=(640, 360), seed=0):
    """Smooth random texture zooming in (forward motion) with a slow pan: gives non-trivial Farneback flow."""
    rng = np.random.RandomState(seed)
    w, h = size
    tex = cv.GaussianBlur(rng.randint(0, 255, (2 * h, 2 * w)).astype(np.uint8), (0, 0), 3)
    tex = cv.cvtColor(cv.normalize(tex, None, 0, 255, cv.NORM_MINMAX), cv.COLOR_GRAY2BGR)
    for fourcc, ext in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        p = Path(path).with_suffix(ext)
        vw = cv.VideoWriter(str(p), cv.VideoWriter_fourcc(*fourcc), fps, size)
        if vw.isOpened():
            break
    else:
        raise IOError("no usable video codec for the synthetic test videos")
    for k in range(n_frames):
        z = 1.0 + 0.004 * k
        m = cv.getRotationMatrix2D((w, h), 0, z)
        m[:, 2] -= (w / 2 - 0.8 * k, h / 2)
        vw.write(cv.warpAffine(tex, m, size, borderMode=cv.BORDER_REFLECT))
    vw.release()
    return p


def compare(rows_a, rows_b, what):
    """Max |diff| of the feature rows (and their probabilities); raises if the structure differs."""
    ta, tb = rows_a["track_id"].tolist(), rows_b["track_id"].tolist()
    assert ta == tb, f"{what}: track ids differ {ta} vs {tb}"
    A, B = rows_a[FEATURE_NAMES].to_numpy(float), rows_b[FEATURE_NAMES].to_numpy(float)
    na, nb = np.isnan(A), np.isnan(B)
    if not np.array_equal(na, nb):
        bad = sorted({FEATURE_NAMES[j] for j in np.where(na != nb)[1]})
        raise AssertionError(f"{what}: NaN pattern differs in {bad}")
    d = float(np.abs(np.where(na, 0, A - B)).max()) if A.size else 0.0
    dp = float(np.abs(rows_a["p"].to_numpy() - rows_b["p"].to_numpy()).max()) if "p" in rows_a and "p" in rows_b \
        else 0.0
    return d, dp


def offline(vid, path, model, mode="last"):
    """The batch path: extract.process_vid -> store.save_raw -> store.load_raw (needs a sandbox CACHE_DIR)."""
    b, f, meta = extract.process_vid(vid, path, np.nan, np.random.RandomState(config.SEED), model, mode)
    store.save_raw("train", vid, b, f, meta)
    return store.load_raw("train", vid)


def run_parity(path, cached, model, names, yolo, **kw):
    """Run demo.run on `path` over the cached clip's range; compare rows at every scoring step."""
    b, f, meta = cached
    worst, worst_p, steps = 0.0, 0.0, []

    def check(t_end, boxes, frames, rows):
        nonlocal worst, worst_p
        assert boxes.dtypes.to_dict() == {c: np.dtype(t) for c, t in demo.BOX_DTYPES.items()}
        assert frames.dtypes.to_dict() == {c: np.dtype(t) for c, t in demo.FRAME_DTYPES.items()}
        want = predict.score_rows(model, names, b, f, meta, t_end)
        d, dp = compare(rows, want, f"{Path(path).name} t={t_end:.3f}")
        worst, worst_p = max(worst, d), max(worst_p, dp)
        steps.append(t_end)

    df = demo.run(path, show=False, scores_path=None, start=meta["start_sec"], end=meta["end_sec"],
                  model=(model, names), yolo=yolo, on_score=check, log=lambda *a: None, **kw)
    return worst, worst_p, steps, df


# ------------------------------------------------------------------ synthetic
def test_grid_streaming_equals_batch():
    """Streamer's grid (one native frame at a time) == extract.assemble's grid (whole video), every column, exactly."""
    rng = np.random.RandomState(1)
    for fps, step, start in [(30.0, 1, 0), (30000 / 1001, 1, 0), (30.6, 1, 0), (29.2, 1, 61), (25.0, 1, 0),
                             (24.0, 1, 7), (44.0, 1, 0), (60.0, 2, 0), (59.94, 2, 33)]:
        native, boxes = [], []
        meta = dict(width=640, height=360, fps=fps, start_frame=start, step=step)
        st = demo.Streamer(meta, keep_sec=np.inf)
        for j in range(200):
            idx = start + j * step
            t = idx / fps
            vals = {c: (np.nan if j == 0 else float(rng.rand() * 5)) for c in signals.FLOW_STATS}
            vals.update({c: (np.nan if j == 0 else float(rng.randn())) for c in signals.FLOW_DIR})
            frow = {"frame": idx, "t_sec": t, **vals}
            brows = [{"frame": idx, "t_sec": t, "track_id": i, "x1": 1.0, "y1": 1.0, "x2": 9.0, "y2": 9.0,
                      **{c: 1.0 for c in signals.FLOW_STATS}, "best_partner": -1, "best_iou": 0.0, "cls": 2,
                      "conf": 0.5} for i in range(rng.randint(0, 4))]
            native.append(frow)
            boxes += brows
            st.add(frow, brows)
            assert st.t_grid is None or st.t_grid <= t, "a grid point was emitted before its frame arrived"
        st.finish()
        _, f_batch = extract.assemble(native, boxes, fps, start, step)
        f_batch = f_batch.astype(demo.FRAME_DTYPES)
        _, f_stream = st.tables()
        assert len(f_stream) == len(f_batch), f"fps {fps}: {len(f_stream)} vs {len(f_batch)} grid rows"
        pd.testing.assert_frame_equal(f_stream.reset_index(drop=True), f_batch.reset_index(drop=True),
                                      check_exact=True, obj=f"grid at fps {fps} step {step}")


def test_buffers_bounded_and_typed():
    meta = dict(width=640, height=360, fps=30.0, start_frame=0, step=1)
    st = demo.Streamer(meta)
    for j in range(30 * 20):                                     # 20 s
        t = j / 30.0
        frow = {"frame": j, "t_sec": t, **{c: 1.0 for c in signals.FLOW_STATS + signals.FLOW_DIR}}
        brows = [{"frame": j, "t_sec": t, "track_id": i, "x1": 1.0, "y1": 1.0, "x2": 9.0, "y2": 9.0,
                  **{c: 1.0 for c in signals.FLOW_STATS}, "best_partner": -1, "best_iou": 0.0, "cls": 2}
                 for i in range(5)]
        st.add(frow, brows)
    b, f = st.tables()
    span = demo.KEEP_SEC + 1 / 30 + 1e-9
    assert b["t_sec"].max() - b["t_sec"].min() <= span and f["t_sec"].max() - f["t_sec"].min() <= span
    assert len(b) <= 5 * (30 * demo.KEEP_SEC + 2) and len(st.counts) <= 30 * (demo.KEEP_SEC + 1) + 2
    assert list(b.columns) == store.BOX_COLS and list(f.columns) == store.FRAME_COLS
    assert b.dtypes.to_dict() == {c: np.dtype(t) for c, t in demo.BOX_DTYPES.items()}
    assert f.dtypes.to_dict() == {c: np.dtype(t) for c, t in demo.FRAME_DTYPES.items()}
    assert (f["n_cars"] == 5).all()


def test_stream_frames_matches_iter_frames():
    with sandbox() as root:
        p = write_video(root / "v", 30.0, 45)
        for start, end, step in [(0, 45, 1), (7, 40, 2)]:
            c1, c2 = cv.VideoCapture(str(p)), cv.VideoCapture(str(p))
            a = list(extract.iter_frames(c1, start, end, step))
            b = list(demo.stream_frames(c2, start, end, step))
            c1.release(), c2.release()
            assert [i for i, _ in a] == [i for i, _ in b]
            assert all(np.array_equal(x, y) for (_, x), (_, y) in zip(a, b))
        cap = cv.VideoCapture(str(p))
        n = sum(1 for _ in demo.stream_frames(cap, 0, None, 1))  # open end: stops quietly at the end of the stream
        cap.release()
        assert n == 45, n


def test_end_to_end_synthetic_videos():
    """Generated videos + scripted detector: demo rows == rows from the stored batch extraction, every scoring step."""
    with sandbox() as root:
        cases = [("00001", 30.0, 200, "auto"), ("00002", 30000 / 1001, 360, "last"), ("00003", 60.0, 300, "last")]
        for vid, fps, n, mode in cases:
            p = write_video(root / vid, fps, n, seed=int(vid))
            cached = offline(vid, p, FakeYolo(), mode)
            b, f, meta = cached
            assert len(b) > 100 and np.isfinite(f["flow_median"].iloc[1:]).all()
            out = root / f"{vid}_demo.mp4"
            worst, worst_p, steps, df = run_parity(p, cached, StubModel(), FEATURE_NAMES, FakeYolo(), save_path=out)
            assert worst <= TOL and worst_p <= TOL, f"{vid}: max |diff| {worst:.2e} (p {worst_p:.2e})"
            t0 = first_time(meta)
            dt = config.DEMO_SCORE_EVERY * meta["step"] / meta["fps"]
            assert steps and t0 - 1e-9 <= min(steps) <= t0 + dt + 1 / config.PROCESS_FPS + 1e-6, (min(steps), t0)
            assert np.all(np.diff(steps) > 0) and np.diff(steps).max() <= dt + 1 / config.PROCESS_FPS + 1e-6
            assert len(df) == len(steps) and df["risk"].between(0, 1).all()
            cap = cv.VideoCapture(str(out))
            n_out = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert n_out == meta["n_native_frames"], (n_out, meta["n_native_frames"])
            if mode == "last" and n / fps > config.SEGMENT_SEC:
                assert meta["start_frame"] > 0                    # the mid-video start was exercised


def test_risk_state_and_colours():
    r = demo.Risk(alpha=0.5)
    assert r.video is None and not r.alert
    r.update(1.5, pd.DataFrame({"track_id": [-1, 3, 7], "p": [0.2, 0.4, 0.9]}))
    assert r.ema == {-1: 0.2, 3: 0.4, 7: 0.9} and r.top == 7 and r.alert
    r.update(1.6, pd.DataFrame({"track_id": [-1, 3, 8], "p": [0.4, 0.0, 0.1]}))
    assert r.ema == {-1: 0.30000000000000004, 3: 0.2, 8: 0.1}, r.ema       # 7 dropped (not alive), 8 starts fresh
    assert r.top == -1 and abs(r.video - 0.3) < 1e-12 and not r.alert
    h = r.frame()
    assert list(h["top_track"]) == [7, -1] and list(h["alert"]) == [True, False] and h["raw_max"].iloc[1] == 0.4
    r2 = demo.Risk()
    r2.update(1.7, pd.DataFrame({"track_id": [-1, 3], "p": [0.5, 0.5]}))
    assert r2.top == -1                                                     # tie -> lowest id
    assert demo.risk_color(None) == demo.GREY and demo.risk_color(0.0) == demo.GREEN
    assert demo.risk_color(config.RISK_ORANGE) == demo.ORANGE and demo.risk_color(config.RISK_RED) == demo.RED


def test_known_events():
    with sandbox() as root:
        for d, rows in ((config.TRAIN_CLIPS_DIR, "id,time_of_event,time_of_alert,target\n00007,5.5,4.0,1\n00008,,,0\n"),
                        (config.TRAIN_DIR, "id,time_of_event,time_of_alert,target\n00007,20.5,19.0,1\n")):
            Path(d).mkdir(parents=True)
            (Path(d) / "train.csv").write_text(rows)
        assert demo.known_events(Path(config.TRAIN_CLIPS_DIR) / "00007.mp4") == (4.0, 5.5)
        assert demo.known_events(Path(config.TRAIN_DIR) / "00007.mp4") == (19.0, 20.5)
        assert demo.known_events(Path(config.TRAIN_CLIPS_DIR) / "00008.mp4") is None      # negative
        assert demo.known_events(root / "00007.mp4") is None                              # not a training file


def test_draw_smoke():
    frame = np.zeros((720, 1280, 3), np.uint8)
    r = demo.Risk()
    hud = {"t": 0.5, "first": 1.5, "start": 0.0, "duration": 10.0, "events": (4.0, 5.5), "proc_fps": 30.0, "flow": 1.0}
    rows = [{"track_id": 3, "x1": 100.0, "y1": 5.0, "x2": 300.0, "y2": 200.0}]
    img = demo.draw(frame, rows, r, hud)                                    # warm-up state
    assert img.shape == frame.shape and img.any() and not frame.any()      # input frame untouched
    for t, p in ((2.0, 0.6), (3.0, 0.9)):                                   # EMA 0.75 >= CRASH_PRED
        r.update(t, pd.DataFrame({"track_id": [-1, 3], "p": [0.1, p]}))
    hud["t"] = 3.0
    img = demo.draw(frame, rows, r, hud)
    assert r.alert
    assert (img[30:70, 600:680] == demo.RED).all(axis=2).any(), "alert banner missing"


SYNTHETIC = [test_grid_streaming_equals_batch, test_buffers_bounded_and_typed, test_stream_frames_matches_iter_frames,
             test_end_to_end_synthetic_videos, test_risk_state_and_colours, test_known_events, test_draw_smoke]


# ------------------------------------------------------------------ real
def pick_real_clips():
    """2 positives + 2 negatives over different frame rates (30.0 / other) + 1 test clip that starts mid-video."""
    lab = store.load_labels("train").set_index("video_id")
    ids = store.cached_ids("train")
    rng = np.random.RandomState(config.SEED)
    rng.shuffle(ids)
    want = {(1, True): 1, (1, False): 1, (0, True): 1, (0, False): 1}           # (label, fps == 30)
    out = []
    for v in ids:
        m = store.load_raw("train", v)[2]
        key = (int(lab.loc[v, "label"]), abs(m["fps"] - 30.0) < 1e-6)
        if want.get(key, 0):
            want[key] -= 1
            out.append(("train", v))
        if not any(want.values()):
            break
    for v in store.cached_ids("test"):
        m = store.load_raw("test", v)[2]
        if m["start_frame"] > 0 and abs(m["fps"] - 30.0) > 1e-6:
            out.append(("test", v))
            break
    return out


def run_real():
    from ultralytics import YOLO
    model, names = predict.load_model()
    yolo = YOLO(str(config.MODEL), task="detect")
    total, worst, worst_p = 0, 0.0, 0.0
    for split, v in pick_real_clips():
        cached = store.load_raw(split, v)
        m = cached[2]
        t0 = time.time()
        w, wp, steps, df = run_parity(store.video_path(split, v), cached, model, names, yolo)
        sec = time.time() - t0
        assert steps, f"{split}/{v}: no scoring steps"
        assert w <= TOL and wp <= TOL, f"{split}/{v}: max |diff| features {w:.2e}, probabilities {wp:.2e}"
        total += len(steps)
        worst, worst_p = max(worst, w), max(worst_p, wp)
        print(f"  PASS parity {split}/{v}: fps {m['fps']:.2f}, start {m['start_sec']:.2f} s, {len(steps)} scoring "
              f"steps, max |diff| {w:.1e} (p {wp:.1e}); max risk {df['risk'].max():.2f}; "
              f"{m['n_native_frames'] / sec:.0f} fps without display")
    print(f"  PASS real parity: {total} scoring steps, demo rows == cached rows (features {worst:.1e}, "
          f"probabilities {worst_p:.1e}, tolerance {TOL:g})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    fails = 0
    for t in SYNTHETIC:
        try:
            t0 = time.time()
            t()
            print(f"  PASS {t.__name__} ({time.time() - t0:.1f} s)")
        except Exception:
            fails += 1
            print(f"  FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"synthetic: {len(SYNTHETIC) - fails}/{len(SYNTHETIC)} passed")
    if a.real:
        print("\nreal clips:")
        try:
            run_real()
        except Exception:
            fails += 1
            print(traceback.format_exc())
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
