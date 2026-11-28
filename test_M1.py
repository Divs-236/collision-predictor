"""
test_m1.py - acceptance tests for milestone M1 (ARCHITECTURE.md Section 19): config.py change set + store.py.

    python test_m1.py                    # synthetic tests only (uses a temp folder, touches nothing in your project)
    python test_m1.py --real             # also checks YOUR real label CSVs and that every video file exists
    python test_m1.py --train-csv A --test-csv B     # check specific label files (no video check)

Exit code 0 = everything passed.
"""
import argparse
import ast
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config      # noqa: E402
import store       # noqa: E402

NAN = float("nan")
_PATCHED = ["CACHE_DIR", "OUTPUT_DIR", "TRAIN_CLIPS_CSV", "TRAIN_CLIPS_DIR", "TEST_CSV", "TEST_DIR", "RAW_VERSION"]


# ------------------------------------------------------------------ helpers
@contextlib.contextmanager
def sandbox():
    """Point every config path at a fresh temp folder; restore config afterwards."""
    old = {k: getattr(config, k) for k in _PATCHED}
    root = Path(tempfile.mkdtemp(prefix="m1_test_"))
    try:
        use_sandbox_paths(root)
        yield root
    finally:
        for k, v in old.items():
            setattr(config, k, v)
        shutil.rmtree(root, ignore_errors=True)


def use_sandbox_paths(root):
    config.CACHE_DIR = root / "cache"
    config.OUTPUT_DIR = root / "outputs"
    config.TRAIN_CLIPS_DIR = root / "clips"
    config.TRAIN_CLIPS_CSV = root / "clips" / "train.csv"
    config.TEST_DIR = root / "test"
    config.TEST_CSV = root / "test.csv"
    config.RAW_VERSION = "v1"


def dummy_video(n_frames=30, fps=30.0, shift=0.0, grid=False):
    """
    Two cars for the whole clip, a third for frames 10-19; cars 1 and 2 overlap (IoU 0.3) during frames 10-19.
    grid=False: one frames row per native frame (fps = 30).
    grid=True : frames rows sit on a 30 Hz time grid like the real extraction; `frame` = nearest native frame, so it
                repeats when fps < 30 and some native frames are never referenced when fps > 30. The first rows
                (before the first real frame pair exists) carry NaN flow.
    """
    fr, bx = [], []
    for k in range(n_frames):
        t = k / fps
        tracks = [1, 2] + ([3] if 10 <= k < 20 else [])
        for tid in tracks:
            x1 = 100.0 + 10 * tid + k + shift
            overlap = 10 <= k < 20 and tid in (1, 2)
            bx.append(dict(frame=k, t_sec=t, track_id=tid, x1=x1, y1=200.0, x2=x1 + 80 + k, y2=300.0 + tid,
                           flow_mean=NAN if k == 0 else 1.0 + 0.1 * tid,
                           flow_median=NAN if k == 0 else 0.9 + 0.1 * tid,
                           flow_std=NAN if k == 0 else 0.3,
                           flow_max=NAN if k == 0 else 4.0 + tid,
                           best_partner=(2 if tid == 1 else 1) if overlap else -1,
                           best_iou=0.3 if overlap else 0.0,
                           cls=0 if tid == 3 else 2))                  # track 3 is a person, the others cars
        if not grid:
            fr.append(dict(frame=k, t_sec=t, flow_mean=NAN if k == 0 else 0.5, flow_median=NAN if k == 0 else 0.4,
                           flow_std=NAN if k == 0 else 0.2, flow_max=NAN if k == 0 else 3.0, n_cars=len(tracks),
                           flow_dx=NAN if k == 0 else -0.3, flow_dy=NAN if k == 0 else 0.1,
                           flow_div=NAN if k == 0 else -0.05))       # direction columns are signed
    boxes = pd.DataFrame(bx)
    if grid:
        k1 = int(np.floor((n_frames - 1) / fps * 30 + 1e-6))
        for g in range(k1 + 1):
            gt = g / 30.0
            nf = int(np.clip(np.rint(gt * fps), 0, n_frames - 1))
            first = gt < 1.0 / fps - 1e-9                      # no flow before the first real frame pair
            fr.append(dict(frame=nf, t_sec=gt, flow_mean=NAN if first else 0.5, flow_median=NAN if first else 0.4,
                           flow_std=NAN if first else 0.2, flow_max=NAN if first else 3.0,
                           n_cars=int((boxes["frame"] == nf).sum()),
                           flow_dx=NAN if first else -0.3, flow_dy=NAN if first else 0.1,
                           flow_div=NAN if first else -0.05))
    meta = dict(width=1280, height=720, fps=fps, frame_count=n_frames, start_sec=0.0, end_sec=n_frames / fps,
                start_frame=0, end_frame=n_frames, step=1, processed_fps=30.0)
    return boxes, pd.DataFrame(fr), meta


def typed(df, schema, sort):
    out = df[schema.names].copy()
    for f in schema:
        out[f.name] = out[f.name].astype(f.type.to_pandas_dtype())
    return out.sort_values(sort, kind="stable").reset_index(drop=True)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:                                       # wrong exception type
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def leftovers(split="train"):
    base = store.raw_root() / split
    return sorted(p.name for p in base.iterdir()) if base.is_dir() else []


# ------------------------------------------------------------------ config tests
def test_config_import_and_cache_dir_absolute():
    # imported in a fresh interpreter whose cwd is an unrelated folder: CACHE_DIR must not depend on the cwd
    with tempfile.TemporaryDirectory() as other:
        code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import config; print(config.CACHE_DIR)"
        out = subprocess.run([sys.executable, "-c", code], cwd=other, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == str(config.PROJ_DIR / "cache"), out.stdout
        assert os.listdir(other) == [], "importing config must not create files or folders"
    p = str(config.CACHE_DIR)
    assert PureWindowsPath(p).is_absolute() or Path(p).is_absolute(), f"CACHE_DIR is relative: {p}"
    assert config.PROJ_DIR in config.CACHE_DIR.parents


def test_config_constants_only():
    tree = ast.parse((HERE / "config.py").read_text(encoding="utf-8"))
    allowed = {"Path", "dict"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            assert getattr(node.func, "id", None) in allowed, f"function call in config.py: {ast.dump(node.func)}"
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            raise AssertionError("config.py must hold constants only")
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [n.module for n in imports] == ["pathlib"], "config.py may only import pathlib"


def test_config_keys_present():
    need = ["PROJ_DIR", "TRAIN_DIR", "TRAIN_CSV", "TRAIN_CLIPS_DIR", "TRAIN_CLIPS_CSV", "TEST_DIR", "TEST_CSV",
            "CACHE_DIR", "OUTPUT_DIR", "RAW_VERSION", "PROCESS_FPS", "SEGMENT_SEC", "POST_EVENT_SEC", "SEED", "MODEL",
            "MODEL_CONF", "IMG_SIZE", "VEHICLE_IDS", "TRACKER", "FLOW_WIDTH", "MIN_FLOW_SAMPLES", "MIN_TRACK_SAMPLES",
            "FARNEBACK", "WINDOW", "CRASH_PRED", "STRIDE_SEC", "LABEL_HORIZON_SEC", "EVAL_TTES", "ALIVE_SEC",
            "IOU_SIZE_RATIO", "MIN_PAIR_FRAMES", "N_FOLDS", "MODEL_PARAMS", "DEMO_SCORE_EVERY", "SCORE_EMA_ALPHA",
            "RISK_ORANGE", "RISK_RED", "BOTTOM_MASK_PX", "MASK_REF_HEIGHT", "DEVICE",
            "WINDOW_TOL", "HORIZON_FRAC", "CORRIDOR_MIN", "CORRIDOR_SLOPE", "LOST_BOTTOM_FRAC", "LOST_WIDTH_FRAC", "WARMUP_SEC",
            "LABEL_RULE", "SAMPLE_WEIGHT"]
    missing = [k for k in need if not hasattr(config, k)]
    assert not missing, f"missing config keys: {missing}"
    assert isinstance(config.RAW_VERSION, str)
    assert config.MODEL_PARAMS["random_state"] == config.SEED
    src = (HERE / "config.py").read_text(encoding="utf-8")
    assert src.index("SEED =") < src.index("MODEL_PARAMS ="), "MODEL_PARAMS must come after SEED"
    assert config.MODEL.is_absolute() or PureWindowsPath(str(config.MODEL)).is_absolute()


# ------------------------------------------------------------------ label tests
def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_labels_normalised_schema_both_splits():
    with sandbox() as root:
        _write(config.TRAIN_CLIPS_CSV,
               "id,time_of_event,time_of_alert,target\n00012,5.5,3.5,1\n7,,,0\n00020,4.0,3.1,1\n")
        _write(config.TEST_CSV, "id\n00204\n30\n")
        tr, te = store.load_labels("train"), store.load_labels("test")
        for df in (tr, te):
            assert list(df.columns) == ["video_id", "label", "t_event", "t_alert"]
        assert tr["video_id"].tolist() == ["00012", "00007", "00020"]
        assert tr["label"].tolist() == [1.0, 0.0, 1.0]
        assert np.isnan(tr.loc[1, ["t_event", "t_alert"]].to_numpy(float)).all()
        assert tr.loc[0, "t_event"] == 5.5 and tr.loc[0, "t_alert"] == 3.5
        assert te["video_id"].tolist() == ["00204", "00030"]
        assert te[["label", "t_event", "t_alert"]].isna().all().all(), "test.csv has no labels"


def test_labels_case_insensitive_columns():
    with sandbox():
        _write(config.TRAIN_CLIPS_CSV, "ID, Time_Of_Event ,time_of_alert,TARGET\n1,5,4,1\n2,,,0\n")
        assert store.load_labels("train")["video_id"].tolist() == ["00001", "00002"]


def test_labels_reject_bad_files():
    with sandbox():
        _write(config.TRAIN_CLIPS_CSV, "id,time_of_event,time_of_alert,target\n1,5,4,1\n1,,,0\n")
        raises(ValueError, store.load_labels, "train")                          # duplicate ids
        _write(config.TRAIN_CLIPS_CSV, "id,time_of_event,time_of_alert,target\n1,5,4,2\n")
        raises(ValueError, store.load_labels, "train")                          # label not 0/1
        _write(config.TRAIN_CLIPS_CSV, "id,time_of_event,time_of_alert,target\n1,,,1\n")
        raises(ValueError, store.load_labels, "train")                          # positive without event
        _write(config.TRAIN_CLIPS_CSV, "id,time_of_event,time_of_alert\n1,5,4\n")
        raises(KeyError, store.load_labels, "train")                            # no label column
        raises(ValueError, store.load_labels, "val")                            # unknown split


def test_video_path_and_missing_videos():
    with sandbox():
        _write(config.TRAIN_CLIPS_CSV, "id,time_of_event,time_of_alert,target\n1,5,4,1\n2,,,0\n")
        _write(config.TEST_CSV, "id\n9\n")
        assert store.video_path("train", "00001") == config.TRAIN_CLIPS_DIR / "00001.mp4"
        assert store.video_path("test", "00009") == config.TEST_DIR / "00009.mp4"
        (config.TRAIN_CLIPS_DIR / "00001.mp4").write_bytes(b"x")
        assert store.missing_videos("train") == ["00002"]
        raises(ValueError, store.video_path, "train", "../evil")


# ------------------------------------------------------------------ raw layer tests
def test_raw_round_trip_identical_columns_and_dtypes():
    with sandbox():
        boxes, frames, meta = dummy_video()
        shuffled = boxes.sample(frac=1.0, random_state=0).reset_index(drop=True)      # store must sort
        assert not store.has_raw("train", "00001")
        store.save_raw("train", "00001", shuffled, frames, meta)
        assert store.has_raw("train", "00001") and not store.has_raw("test", "00001")
        b, f, m = store.load_raw("train", "00001")

        assert list(b.columns) == store.BOX_COLS and list(f.columns) == store.FRAME_COLS
        pd.testing.assert_frame_equal(b, typed(boxes, store.BOX_SCHEMA, ["t_sec", "track_id"]), check_dtype=True)
        pd.testing.assert_frame_equal(f, typed(frames, store.FRAME_SCHEMA, ["t_sec"]), check_dtype=True)
        assert (f["flow_dx"].dropna() < 0).all() and np.isnan(f["flow_div"].iloc[0])  # signed + first-row NaN kept
        assert set(b["cls"].unique()) == {0, 2}
        for c in ("frame", "track_id", "best_partner", "cls"):
            assert b[c].dtype == np.int32, c
        for c in ("t_sec", "x1", "flow_median", "best_iou"):
            assert b[c].dtype == np.float32, c
        assert b[["flow_mean", "flow_median", "flow_std", "flow_max"]].iloc[0].isna().all()   # first-frame NaN kept
        assert m["status"] == "ok" and m["video_id"] == "00001" and m["split"] == "train"
        assert m["raw_version"] == "v1" and m["n_box_rows"] == len(boxes) and m["fps"] == 30.0
        assert "status" not in meta, "save_raw must not modify the caller's meta"
        assert leftovers() == ["00001"], leftovers()
        assert (store.raw_dir("train", "00001") / "meta.json").is_file()


def test_raw_flow_on_time_grid_with_repeated_and_skipped_frames():
    """Rev 3.3: frames rows are a 30 Hz time grid. A 29 fps video repeats frame numbers, a 31 fps video skips some."""
    with sandbox():
        for vid, fps, n in (("00020", 29.0, 87), ("00021", 31.0, 93)):
            boxes, frames, meta = dummy_video(n_frames=n, fps=fps, grid=True)
            if fps < 30:
                assert frames["frame"].duplicated().any(), "test data should repeat frame numbers"
            else:
                assert len(set(boxes["frame"]) - set(frames["frame"])) > 0, "test data should skip native frames"
            assert frames["flow_median"].isna().sum() >= 1
            store.save_raw("train", vid, boxes, frames, meta)
            b, f, m = store.load_raw("train", vid)
            pd.testing.assert_frame_equal(f, typed(frames, store.FRAME_SCHEMA, ["t_sec"]), check_dtype=True)
            pd.testing.assert_frame_equal(b, typed(boxes, store.BOX_SCHEMA, ["t_sec", "track_id"]), check_dtype=True)
            assert f["t_sec"].is_unique and (np.diff(f["frame"].to_numpy()) >= 0).all()
            assert m["fps"] == fps and m["n_box_rows"] == len(boxes)


def test_raw_video_without_any_cars():
    with sandbox():
        boxes, frames, meta = dummy_video(n_frames=12)
        frames["n_cars"] = 0
        store.save_raw("test", "00002", pd.DataFrame(columns=store.BOX_COLS), frames, meta)
        b, f, _ = store.load_raw("test", "00002")
        assert len(b) == 0 and list(b.columns) == store.BOX_COLS and b["x1"].dtype == np.float32
        assert len(f) == 12 and (f["n_cars"] == 0).all()


def test_overwrite_replaces_old_video():
    with sandbox():
        b1, f1, m1 = dummy_video(n_frames=30)
        b2, f2, m2 = dummy_video(n_frames=45)
        store.save_raw("train", "00003", b1, f1, m1)
        store.save_raw("train", "00003", b2, f2, m2)
        b, f, m = store.load_raw("train", "00003")
        assert len(f) == 45 and m["frame_count"] == 45 and len(b) == len(b2)
        assert leftovers() == ["00003"], f"stray folders after overwrite: {leftovers()}"


def test_has_raw_false_after_crash_in_process():
    with sandbox():
        boxes, frames, meta = dummy_video()
        real = store._publish
        store._publish = lambda tmp, final: (_ for _ in ()).throw(RuntimeError("simulated crash"))
        try:
            raises(RuntimeError, store.save_raw, "train", "00004", boxes, frames, meta)
        finally:
            store._publish = real
        assert not store.has_raw("train", "00004")
        assert leftovers() == [], f"temp folder not cleaned: {leftovers()}"
        assert store.cached_ids("train") == []


def test_has_raw_false_after_hard_kill():
    """A real process death (os._exit) between 'files written' and 'rename': nothing may count as done."""
    with sandbox() as root:
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child-crash", str(root)],
                           capture_output=True, text=True)
        assert r.returncode == 13, f"child did not die as planned: {r.returncode} {r.stderr}"
        assert not store.has_raw("train", "00005")
        left = leftovers()
        assert len(left) == 1 and left[0].startswith(".tmp_00005"), f"expected one temp folder, got {left}"
        assert store.cached_ids("train") == [], "a temp folder must not be listed as a cached video"
        assert store.clean_temp("train", min_age_sec=10_000) == 0, "young temp folders must be left alone"
        assert store.clean_temp("train", min_age_sec=0) == 1
        assert leftovers() == [] and not store.has_raw("train", "00005")


def test_crash_during_overwrite_keeps_old_video():
    with sandbox():
        b1, f1, m1 = dummy_video(n_frames=30)
        b2, f2, m2 = dummy_video(n_frames=45)
        store.save_raw("train", "00006", b1, f1, m1)

        # (a) crash before the swap
        real = store._publish
        store._publish = lambda tmp, final: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            raises(RuntimeError, store.save_raw, "train", "00006", b2, f2, m2)
        finally:
            store._publish = real
        assert store.has_raw("train", "00006") and len(store.load_raw("train", "00006")[1]) == 30

        # (b) the final rename fails after the old folder was parked: the old folder must be restored
        real_rename, calls = os.rename, {"n": 0}

        def flaky(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:                                   # 1st = park old, 2nd = move new into place
                raise OSError("disk says no")
            return real_rename(src, dst)

        os.rename = flaky
        try:
            raises(OSError, store.save_raw, "train", "00006", b2, f2, m2)
        finally:
            os.rename = real_rename
        assert store.has_raw("train", "00006") and len(store.load_raw("train", "00006")[1]) == 30
        assert leftovers() == ["00006"], leftovers()


def test_save_raw_rejects_contract_violations_and_writes_nothing():
    with sandbox():
        boxes, frames, meta = dummy_video(n_frames=15)

        def bad(name, boxes=boxes, frames=frames, meta=meta, vid="00007", exc=ValueError):
            raises(exc, store.save_raw, "train", vid, boxes, frames, meta)
            assert not store.has_raw("train", "00007"), name
            assert leftovers() == [], f"{name}: left {leftovers()}"

        bad("missing column", boxes=boxes.drop(columns=["best_iou"]))
        bad("extra column", boxes=boxes.assign(conf=0.9))
        bad("duplicate rows", boxes=pd.concat([boxes, boxes.iloc[[3]]], ignore_index=True))
        bad("n_cars mismatch", frames=frames.assign(n_cars=frames["n_cars"] + 1))
        bad("duplicate frame time", frames=pd.concat([frames, frames.iloc[[3]]], ignore_index=True))
        swapped = frames.copy()
        swapped.loc[[3, 4], "frame"] = [4, 3]                       # t_sec rises but frame goes backwards
        bad("frame decreases with time", frames=swapped)
        bad("frame far from t_sec * fps", frames=frames.assign(frame=frames["frame"] + 5))
        bad("iou above 1", boxes=boxes.assign(best_iou=np.where(boxes["best_partner"] != -1, 1.5, 0.0)))
        bad("partner -1 but iou > 0", boxes=boxes.assign(best_iou=0.2))
        bad("partner not in frame", boxes=boxes.assign(best_partner=np.where(boxes["best_partner"] != -1, 99, -1)))
        bad("self partner", boxes=boxes.assign(best_partner=np.where(boxes["best_partner"] != -1,
                                                                    boxes["track_id"], -1)))
        bad("inverted box", boxes=boxes.assign(x2=boxes["x1"] - 5))
        bad("NaN geometry", boxes=boxes.assign(x1=np.where(boxes.index == 2, NAN, boxes["x1"])))
        bad("negative flow", boxes=boxes.assign(flow_mean=-1.0))
        bad("negative frame flow magnitude", frames=frames.assign(flow_max=-1.0))
        bad("negative class id", boxes=boxes.assign(cls=-1))
        bad("NaN class id", boxes=boxes.assign(cls=np.where(boxes.index == 2, NAN, boxes["cls"])))
        bad("inf direction", frames=frames.assign(flow_dx=np.inf))
        bad("t_sec disagrees", boxes=boxes.assign(t_sec=boxes["t_sec"] + 0.5))
        bad("no frames", boxes=pd.DataFrame(columns=store.BOX_COLS), frames=pd.DataFrame(columns=store.FRAME_COLS))
        bad("meta missing key", meta={k: v for k, v in meta.items() if k != "fps"})
        bad("meta id mismatch", meta={**meta, "video_id": "99999"})
        bad("unsafe id", vid="../escape")
        raises(ValueError, store.save_raw, "val", "00007", boxes, frames, meta)               # unknown split


def test_raw_version_isolates_caches():
    with sandbox():
        boxes, frames, meta = dummy_video(n_frames=12)
        store.save_raw("train", "00008", boxes, frames, meta)
        assert store.has_raw("train", "00008") and "v1" in str(store.raw_dir("train", "00008"))
        config.RAW_VERSION = "v2"
        assert not store.has_raw("train", "00008") and store.cached_ids("train") == []
        raises(FileNotFoundError, store.load_raw, "train", "00008")
        config.RAW_VERSION = "v1"
        assert store.has_raw("train", "00008")


def test_cached_ids_sorted_per_split():
    with sandbox():
        boxes, frames, meta = dummy_video(n_frames=12)
        for vid in ("00011", "00002", "00007"):
            store.save_raw("train", vid, boxes, frames, meta)
        store.save_raw("test", "00500", boxes, frames, meta)
        assert store.cached_ids("train") == ["00002", "00007", "00011"]
        assert store.cached_ids("test") == ["00500"]


def test_failure_log():
    with sandbox():
        assert len(store.load_failures()) == 0
        store.log_failure("00009", IOError("Seek failed:\nasked for frame 90"), split="train")
        store.log_failure("00010", "plain text")
        fl = store.load_failures()
        assert list(fl.columns) == ["time", "split", "video_id", "error"] and len(fl) == 2
        assert fl.loc[0, "video_id"] == "00009" and fl.loc[0, "split"] == "train"
        assert "OSError: Seek failed: asked for frame 90" in fl.loc[0, "error"]
        assert (store.raw_root() / "failures.txt").read_text(encoding="utf-8").count("\n") == 2


def test_control_flags_and_progress():
    with sandbox():
        assert not store.flag_set("pause") and store.read_progress() is None
        store.set_flag("pause")
        store.set_flag("pause")                                        # idempotent
        assert store.flag_set("pause") and not store.flag_set("stop")
        assert store.control_path("pause").parent == store.raw_root()
        store.set_flag("pause", False)
        store.set_flag("pause", False)                                 # removing twice is fine
        assert not store.flag_set("pause")
        store.write_progress({"split": "train", "status": "running", "position": 3})
        assert store.read_progress()["position"] == 3
        store.control_path("progress.json").write_text("{broken", encoding="utf-8")
        assert store.read_progress() is None                           # never raises on junk
        raises(ValueError, store.control_path, "../evil")
        # control files never look like cached videos
        store.set_flag("stop")
        assert store.cached_ids("train") == [] and store.clean_temp(min_age_sec=0) == 0
        assert store.flag_set("stop")


# ------------------------------------------------------------------ tables / models
def test_table_and_model_round_trip():
    with sandbox():
        df = pd.DataFrame({"a": [1, 2], "b": [0.5, NAN]})
        store.save_table("v1_grid", df)
        pd.testing.assert_frame_equal(store.load_table("v1_grid"), df)
        store.save_table("oof_predictions", df, where="outputs")
        pd.testing.assert_frame_equal(store.load_table("oof_predictions", where="outputs"), df)
        raises(ValueError, store.save_table, "x", df, where="elsewhere")
        store.save_model({"weights": [1, 2, 3]}, ["f1", "f2"], {"max_depth": np.int64(4)}, None, "v1")
        obj, names = store.load_model("v1")
        assert obj == {"weights": [1, 2, 3]} and names == ["f1", "f2"]
        assert not [p for p in (config.CACHE_DIR).rglob("*") if p.name.endswith(".tmp")], "stray .tmp files"


# ------------------------------------------------------------------ real label files
def check_real_labels(train_csv, test_csv, check_videos):
    old = (config.TRAIN_CLIPS_CSV, config.TEST_CSV)
    try:
        config.TRAIN_CLIPS_CSV, config.TEST_CSV = Path(train_csv), Path(test_csv)
        tr, te = store.load_labels("train"), store.load_labels("test")
        pos, neg = tr[tr["label"] == 1], tr[tr["label"] == 0]
        assert len(tr) > 0 and len(te) > 0
        assert tr["video_id"].is_unique and te["video_id"].is_unique
        assert not set(tr["video_id"]) & set(te["video_id"]), "train and test ids overlap"
        assert pos["t_event"].notna().all() and pos["t_alert"].notna().all()
        assert neg[["t_event", "t_alert"]].isna().all().all()
        assert (pos["t_alert"] <= pos["t_event"]).all(), "alert after event"
        limit = config.SEGMENT_SEC + 1e-6
        assert ((pos["t_event"] > 0) & (pos["t_event"] <= limit)).all(), \
            f"event time outside a {config.SEGMENT_SEC}s clip (are these the full-length times?)"
        assert te[["label", "t_event", "t_alert"]].isna().all().all()
        print(f"      train: {len(tr)} clips ({len(pos)} positive, {len(neg)} negative); test: {len(te)} clips; "
              f"event {pos['t_event'].min():.2f}-{pos['t_event'].max():.2f}s, "
              f"alert {pos['t_alert'].min():.2f}-{pos['t_alert'].max():.2f}s")
        if check_videos:
            for split in store.SPLITS:
                miss = store.missing_videos(split)
                assert not miss, f"{split}: {len(miss)} labelled videos missing on disk, e.g. {miss[:5]}"
    finally:
        config.TRAIN_CLIPS_CSV, config.TEST_CSV = old


# ------------------------------------------------------------------ child process for the hard-kill test
def child_crash(root):
    use_sandbox_paths(Path(root))
    boxes, frames, meta = dummy_video()
    store._publish = lambda tmp, final: os._exit(13)          # die exactly between "files written" and "rename"
    store.save_raw("train", "00005", boxes, frames, meta)
    os._exit(0)                                               # not reached


# ------------------------------------------------------------------ runner
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="check the label CSVs and video files named in config.py")
    ap.add_argument("--train-csv"), ap.add_argument("--test-csv")
    ap.add_argument("--child-crash", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child_crash:
        child_crash(a.child_crash)

    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=-3)

    if a.real or a.train_csv or a.test_csv:
        tr = a.train_csv or config.TRAIN_CLIPS_CSV
        te = a.test_csv or config.TEST_CSV
        try:
            check_real_labels(tr, te, check_videos=a.real)
            print("PASS  real label files" + (" + video files on disk" if a.real else ""))
        except Exception as e:
            failed += 1
            print(f"FAIL  real label files: {type(e).__name__}: {e}")

    print(f"\n{len(tests)} synthetic tests, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()