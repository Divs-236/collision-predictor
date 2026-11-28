"""
test_m2.py - M2 acceptance (ARCHITECTURE.md Section 8.4 / 19).

    python test_m2.py              # fast synthetic tests of signals/extract helpers (no YOLO, no video)
    python test_m2.py --real       # + re-extract the 3 Step 0 clips and compare with snapshots_rev2/, then
                                   #   save them through store.save_raw (validates the full raw contract)

Real acceptance:
  * boxes geometry (frame, track_id, x1..y2) equals the rev 2 tracks table on the processed range. Track ids are
    matched by geometry (ByteTrack's id counter is global, so absolute ids depend on what ran before)
  * frames whole-frame flow equals the rev 2 flow table (float tolerance)
  * per-box flow non-NaN on all but the first processed frame (except empty/clipped boxes)
  * best_iou in [0, 1]; mutual partners report the same IoU
"""
import argparse
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config
import extract
import signals

SNAP_DIR = Path(__file__).resolve().parent / "snapshots_rev2"
SNAP_IDS = ["00000", "00003", "01040"]
GEOM = ["x1", "y1", "x2", "y2"]
SNAPSHOT_DETECTOR = config.RAW_VERSION == "v1"      # the Step 0 snapshot was made with the v1 detector settings


# ------------------------------------------------------------------ synthetic tests
def box(tid, x1, y1, x2, y2):
    return {"frame": 0, "t_sec": 0.0, "track_id": tid, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def test_best_partners_basic_and_size_filter():
    rows = [box(1, 0, 0, 100, 100), box(2, 50, 0, 150, 100), box(3, 500, 500, 600, 600),
            box(4, 60, 10, 70, 20)]                       # 4 overlaps 1 and 2 but is tiny (width ratio 0.1 < 0.2)
    p = signals.best_partners(rows)
    assert p[1][0] == 2 and p[2][0] == 1
    assert abs(p[1][1] - 1 / 3) < 1e-9 and p[1][1] == p[2][1]
    assert p[3] == (-1, 0.0) and p[4] == (-1, 0.0)


def test_best_partners_tie_lowest_id_and_alone():
    rows = [box(5, 0, 0, 100, 100), box(9, 50, 0, 150, 100), box(7, -50, 0, 50, 100)]   # 9 and 7 tie for 5
    assert signals.best_partners(rows)[5][0] == 7
    assert signals.best_partners([box(1, 0, 0, 10, 10)]) == {1: (-1, 0.0)}
    assert signals.best_partners([]) == {}


def test_box_flow_stats_mapping_and_clipping():
    h, w = 720, 1280
    uh = signals.usable_height(h)
    fw, fh = signals.flow_size(w, uh)
    mag = np.zeros((fh, fw), np.float32)
    mag[: fh // 2, : fw // 2] = 2.0                        # top-left quadrant of the masked area moves
    sx, sy = fw / w, fh / uh
    s = signals.box_flow_stats(mag, box(1, 0, 0, (fw // 2) / sx, (fh // 2) / sy), sx, sy)
    assert abs(s["flow_mean"] - 2.0) < 1e-6 and s["flow_std"] < 1e-6
    s = signals.box_flow_stats(mag, box(1, 0, uh + 10, 100, h), sx, sy)        # entirely inside the masked strip
    assert np.isnan(s["flow_mean"])
    s = signals.box_flow_stats(mag, box(1, 0, uh - 50, 100, h), sx, sy)        # dips into the strip: clipped
    assert np.isfinite(s["flow_mean"])
    assert np.isnan(signals.box_flow_stats(None, box(1, 0, 0, 10, 10), sx, sy)["flow_max"])


def test_box_step_columns():
    rows = [dict(box(1, 0, 0, 100, 100), conf=0.9, cls=2), dict(box(2, 50, 0, 150, 100), conf=0.8, cls=2)]
    out = signals.box_step(rows, np.ones((100, 320), np.float32), (720, 1280, 3))
    assert set(signals.BOX_ROW_COLS) <= set(out[0])
    assert out[0]["best_partner"] == 2 and out[1]["best_partner"] == 1
    assert abs(out[0]["flow_mean"] - 1.0) < 1e-6


def test_flow_stepper_scale_and_first_frame():
    rng = np.random.RandomState(0)
    a = (rng.rand(720, 1280, 3) * 255).astype(np.uint8)
    b = np.roll(a, 3, axis=1)
    s1, s2 = signals.FlowStepper(1280, 720), signals.FlowStepper(1280, 720, scale=2.0)
    m, r = s1.step(a, 0, 30.0)
    assert m is None and np.isnan(r["flow_median"])
    s2.step(a, 0, 30.0)
    m1, r1 = s1.step(b, 1, 30.0)
    m2, r2 = s2.step(b, 1, 30.0)
    assert m1.shape == (signals.flow_size(1280, signals.usable_height(720))[1], 320)
    assert abs(r2["flow_median"] - 2 * r1["flow_median"]) < 1e-4 * max(1.0, r1["flow_median"])


def _texture(seed=0):
    rng = np.random.RandomState(seed)
    img = cv2.resize((rng.rand(90, 160) * 255).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 3), cv2.COLOR_GRAY2BGR)


def test_flow_direction_signs():
    a = _texture()
    st = signals.FlowStepper(1280, 720)
    _, r0 = st.step(a, 0, 30.0)
    assert all(np.isnan(r0[c]) for c in signals.FLOW_DIR)                     # first frame: NaN
    _, r = st.step(np.roll(a, 8, axis=1), 1, 30.0)                             # content moves right
    assert r["flow_dx"] > 0.5 and abs(r["flow_dy"]) < 0.3 * r["flow_dx"] and abs(r["flow_div"]) < 0.05
    st = signals.FlowStepper(1280, 720)
    st.step(a, 0, 30.0)
    _, r = st.step(np.roll(a, -8, axis=0), 1, 30.0)                            # content moves up
    assert r["flow_dy"] < -0.5
    st = signals.FlowStepper(1280, 720)
    st.step(a, 0, 30.0)
    m = signals.mask_frame(a)
    h, w = m.shape[:2]
    zoom = cv2.resize(m, None, fx=1.04, fy=1.04)[(int(h * 1.04) - h) // 2:][:h, (int(w * 1.04) - w) // 2:][:, :w]
    full = a.copy()
    full[:h] = zoom
    _, r = st.step(full, 1, 30.0)                                               # zoom in about the centre = looming
    assert r["flow_div"] > 0.01 and abs(r["flow_dx"]) < 0.3


def test_flow_direction_scaled_like_magnitude():
    a = _texture(1)
    b = np.roll(a, 4, axis=1)
    s1, s2 = signals.FlowStepper(1280, 720), signals.FlowStepper(1280, 720, scale=0.5)
    s1.step(a, 0, 30.0)
    s2.step(a, 0, 30.0)
    _, r1 = s1.step(b, 1, 30.0)
    _, r2 = s2.step(b, 1, 30.0)
    for c in signals.FLOW_DIR:
        assert abs(r2[c] - 0.5 * r1[c]) < 1e-5 + 1e-4 * abs(r1[c])


def test_build_cache_controls():
    import tempfile, shutil, threading, time
    import build_cache
    import store
    old_cache, old_poll = config.CACHE_DIR, build_cache.POLL_SEC
    root = tempfile.mkdtemp(prefix="m2_ctl_")
    try:
        config.CACHE_DIR = root
        build_cache.POLL_SEC = 0.05
        quiet = lambda *a, **k: None
        assert build_cache.control_action(quiet) == "go"
        store.set_flag("stop")
        assert build_cache.control_action(quiet) == "stop"
        store.set_flag("stop", False)
        # pause blocks until the flag is removed
        store.set_flag("pause")
        threading.Timer(0.4, lambda: store.set_flag("pause", False)).start()
        t = time.time()
        assert build_cache.control_action(quiet) == "go" and time.time() - t >= 0.35
        # stop while paused exits the wait
        store.set_flag("pause")
        threading.Timer(0.3, lambda: store.set_flag("stop")).start()
        assert build_cache.control_action(quiet) == "stop"
    finally:
        config.CACHE_DIR, build_cache.POLL_SEC = old_cache, old_poll
        shutil.rmtree(root, ignore_errors=True)


def test_build_cache_processing_order():
    import build_cache
    labels = pd.DataFrame({"video_id": [f"{i:05d}" for i in range(50)], "label": [i % 2 for i in range(50)]})
    a, b = build_cache.processing_order(labels), build_cache.processing_order(labels)
    assert a["video_id"].tolist() == b["video_id"].tolist()                   # seeded: same order every run
    assert sorted(a["video_id"]) == sorted(labels["video_id"])               # a permutation, nothing lost
    assert a["video_id"].tolist() != labels["video_id"].tolist()
    assert build_cache.processing_order(labels, "file")["video_id"].tolist() == labels["video_id"].tolist()
    assert 0.3 < a.head(20)["label"].mean() < 0.7                             # a prefix is a mixed sample


def test_choose_segment():
    rng = np.random.RandomState(0)
    assert extract.choose_segment(10.0, np.nan, rng, "auto") == (0.0, 10.0)
    assert extract.choose_segment(10.0, 5.0, rng, "auto") == (0.0, 6.0)            # positive: cut at event + 1 s
    assert extract.choose_segment(10.0, 9.5, rng, "auto") == (0.0, 10.0)
    assert extract.choose_segment(40.0, 30.0, rng, "auto") == (21.0, 31.0)
    assert extract.choose_segment(40.0, np.nan, rng, "last") == (30.0, 40.0)
    s, e = extract.choose_segment(40.0, np.nan, rng, "auto")
    assert 0 <= s <= 30 and abs(e - s - 10) < 1e-9
    try:
        extract.choose_segment(10.0, np.nan, rng, "random")
        raise AssertionError("bad mode accepted")
    except ValueError:
        pass


def test_grid_flow_29fps_and_step2():
    fps = 29.0
    native = pd.DataFrame({"frame": np.arange(0, 290), "t_sec": np.arange(0, 290) / fps})
    for c in signals.FLOW_STATS + signals.FLOW_DIR:
        native[c] = np.where(native["frame"] == 0, np.nan, 1.0)
    g = extract.grid_flow(native, fps, 0, 1)
    assert (np.diff(g["t_sec"]) > 0).all() and (np.diff(g["frame"]) >= 0).all()
    assert g["frame"].duplicated().any()                          # < 30 fps -> repeated frames
    assert np.isnan(g["flow_median"].iloc[0]) and np.allclose(g["flow_median"].iloc[2:], 1.0)
    assert (np.abs(g["t_sec"] * fps - g["frame"]) <= 1 + 1e-6).all()

    fps = 60.0                                                    # step 2: only even frames processed
    fr = np.arange(0, 600, 2)
    native = pd.DataFrame({"frame": fr, "t_sec": fr / fps, **{c: 1.0 for c in signals.FLOW_STATS + signals.FLOW_DIR}})
    g = extract.grid_flow(native, fps, 0, 2)
    assert (g["frame"] % 2 == 0).all()


SYNTHETIC = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


# ------------------------------------------------------------------ real acceptance
def match_ids(old, new):
    """Map old track ids -> new track ids by identical geometry at the same frame. Must be a bijection."""
    o = old.assign(**{c: old[c].round(1) for c in GEOM})
    n = new.assign(**{c: new[c].astype(float).round(1) for c in GEOM})
    m = o.merge(n, on=["frame"] + GEOM, suffixes=("_old", "_new"))
    pairs = m[["track_id_old", "track_id_new"]].drop_duplicates()
    if pairs["track_id_old"].duplicated().any() or pairs["track_id_new"].duplicated().any():
        raise AssertionError(f"track ids do not map one-to-one:\n{pairs.head(10)}")
    return dict(zip(pairs["track_id_old"], pairs["track_id_new"]))


def compare_geometry(vid, old_t, boxes, meta):
    old_t = old_t[(old_t["frame"] >= meta["start_frame"]) & (old_t["frame"] < meta["end_frame"])]
    idmap = match_ids(old_t, boxes)
    old_t = old_t.assign(track_id=old_t["track_id"].map(idmap))
    if old_t["track_id"].isna().any():
        raise AssertionError(f"{vid}: {int(old_t['track_id'].isna().sum())} old boxes have no identical new box")
    key = ["frame", "track_id"]
    m = old_t.merge(boxes, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    if (m["_merge"] != "both").any():
        raise AssertionError(f"{vid}: box rows differ:\n{m[m['_merge'] != 'both'].head()}")
    for c in GEOM:
        d = np.abs(m[f"{c}_old"].to_numpy(float) - m[f"{c}_new"].to_numpy(float)).max()
        assert d < 1e-2, f"{vid}: {c} differs by {d}"

    return idmap


def compare_one(vid, boxes, frames, meta):
    old_t = pd.read_parquet(SNAP_DIR / f"{vid}_tracks.parquet")
    old_f = pd.read_parquet(SNAP_DIR / f"{vid}_flow.parquet")
    t_end = frames["t_sec"].max() + 1e-6

    # boxes geometry (old run covered the whole clip; positives are now cut at event + POST_EVENT_SEC).
    # Only meaningful with the snapshot's detector (RAW_VERSION v1: yolov8n @640, conf 0.3, default ByteTrack).
    geom_note = "geometry skipped (detector changed since v1)"
    if SNAPSHOT_DETECTOR:
        idmap = compare_geometry(vid, old_t, boxes, meta)
        geom_note = f"{len(boxes)} boxes / {len(idmap)} tracks match"

    # whole-frame flow on the grid
    old_f = old_f[old_f["t_sec"] <= t_end]
    gk = lambda df: df.assign(k=np.rint(df["t_sec"].to_numpy(float) * config.PROCESS_FPS).astype(int))
    mf = gk(old_f).merge(gk(frames), on="k", suffixes=("_old", "_new"))
    assert len(mf) == len(old_f) == len(frames), f"{vid}: grid rows {len(old_f)} old vs {len(frames)} new"
    assert (mf["frame_old"].to_numpy() == mf["frame_new"].to_numpy()).all(), f"{vid}: grid frame numbers differ"
    for c in signals.FLOW_STATS:
        a, b = mf[f"{c}_old"].to_numpy(float), mf[f"{c}_new"].to_numpy(float)
        assert (np.isnan(a) == np.isnan(b)).all(), f"{vid}: NaN pattern of {c} differs"
        ok = ~np.isnan(a)
        assert np.allclose(a[ok], b[ok], rtol=1e-4, atol=1e-4), \
            f"{vid}: {c} max diff {np.abs(a[ok] - b[ok]).max()}"

    # per-box flow sanity
    nan_late = boxes["flow_median"].isna() & (boxes["frame"] != meta["start_frame"])
    assert len(boxes) == 0 or nan_late.mean() < 0.01, f"{vid}: {int(nan_late.sum())} late NaN box flows"

    # class ids (RAW v3) are road-user classes
    assert boxes["cls"].isin(config.VEHICLE_IDS).all(), f"{vid}: unexpected class ids"
    assert frames[signals.FLOW_DIR].iloc[2:].notna().all().all(), f"{vid}: NaN direction after the first frames"

    # best partner sanity + symmetry
    assert boxes["best_iou"].between(0, 1).all()
    p = boxes[boxes["best_partner"] != -1]
    back = p.merge(p, left_on=["frame", "best_partner"], right_on=["frame", "track_id"], suffixes=("", "_b"))
    mutual = back[back["best_partner_b"] == back["track_id"]]
    assert np.allclose(mutual["best_iou"], mutual["best_iou_b"], atol=1e-6), f"{vid}: IoU not symmetric"
    return (f"{vid}: {geom_note}, {len(frames)} grid rows match; "
            f"{int(nan_late.sum())} late NaN box flows; {len(p)} rows with partner ({len(mutual)} mutual)")


def run_real(save):
    from ultralytics import YOLO
    import store
    labels = store.load_labels("train").set_index("video_id")
    model = YOLO(str(config.MODEL), task="detect")
    ok = True
    for vid in SNAP_IDS:
        try:
            rng = np.random.RandomState(config.SEED)
            boxes, frames, meta = extract.process_vid(vid, store.video_path("train", vid),
                                                      labels.loc[vid, "t_event"], rng, model, "auto")
            print("  PASS", compare_one(vid, boxes, frames, meta))
            if save:
                store.save_raw("train", vid, boxes, frames, meta)
                b, f, _ = store.load_raw("train", vid)
                assert len(b) == len(boxes) and len(f) == len(frames)
                print(f"        saved -> {store.raw_dir('train', vid)}")
        except Exception:
            ok = False
            print(f"  FAIL {vid}\n{traceback.format_exc()}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="re-extract the Step 0 clips and compare with the snapshot")
    ap.add_argument("--no-save", action="store_true", help="with --real: do not write the clips to the cache")
    a = ap.parse_args()

    fails = 0
    for t in SYNTHETIC:
        try:
            t()
            print(f"  PASS {t.__name__}")
        except Exception:
            fails += 1
            print(f"  FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"synthetic: {len(SYNTHETIC) - fails}/{len(SYNTHETIC)} passed")

    if a.real:
        print("\nreal (YOLO + Farneback on the Step 0 clips):")
        if not run_real(save=not a.no_save):
            fails += 1
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
