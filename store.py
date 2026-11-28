"""
store.py - the ONLY module that knows file names, id formats and on-disk formats (ARCHITECTURE.md Section 8.2).

Imports config only. Directories are created on demand (never at import time) and every path is computed from
config at CALL time, so tests can point config at a temp folder.

Raw layer (rev 3), one folder per video, written atomically:

    cache/raw/{RAW_VERSION}/{split}/{video_id}/boxes.parquet    one row per tracked road user per native processed frame
                                               frames.parquet   one row per flow sample on the PROCESS_FPS time grid;
                                                                `frame` = nearest native frame (may repeat when the
                                                                video runs below PROCESS_FPS, and some native frames
                                                                are never referenced when it runs above)
                                               meta.json        written last inside the temp folder; status = "ok"
    cache/raw/{RAW_VERSION}/failures.txt                        one line per failed video

A video is DONE iff its folder holds a meta.json with status "ok". Because the folder is renamed into place only after
every file is complete, a crash can never leave a half-written video behind.
"""
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config

SPLITS = ("train", "test")
VIDEO_EXT = ".mp4"
ID_WIDTH = 5                      # video files are 5 digits + ".mp4"

# CSV column names are matched case-insensitively against these candidates.
# If the real files use something else, add it here (and nowhere else).
_CANDIDATES = {
    "video_id": ["id"],
    "label":    ["target"],
    "t_event":  ["time_of_event"],
    "t_alert":  ["time_of_alert"],
}

# ------------------------------------------------------------------ raw schemas (mirror Section 6.1 exactly)
_F32, _I32 = pa.float32(), pa.int32()

BOX_SCHEMA = pa.schema([
    ("frame", _I32), ("t_sec", _F32), ("track_id", _I32),
    ("x1", _F32), ("y1", _F32), ("x2", _F32), ("y2", _F32),
    ("flow_mean", _F32), ("flow_median", _F32), ("flow_std", _F32), ("flow_max", _F32),
    ("best_partner", _I32), ("best_iou", _F32),
    ("cls", _I32),                                              # COCO class id (VEHICLE_IDS), rev 3.7 / RAW v3
])
FRAME_SCHEMA = pa.schema([
    ("frame", _I32), ("t_sec", _F32),
    ("flow_mean", _F32), ("flow_median", _F32), ("flow_std", _F32), ("flow_max", _F32),
    ("n_cars", _I32),
    ("flow_dx", _F32), ("flow_dy", _F32), ("flow_div", _F32),   # signed mean flow + mean divergence, rev 3.7 / RAW v3
])
BOX_COLS = BOX_SCHEMA.names
FRAME_COLS = FRAME_SCHEMA.names

_NAN_OK = {"flow_mean", "flow_median", "flow_std", "flow_max",       # NaN on the first frame / empty box
           "flow_dx", "flow_dy", "flow_div"}                         # signed: may be negative
_META_REQUIRED = ["width", "height", "fps", "frame_count", "start_sec", "end_sec",
                  "start_frame", "end_frame", "step"]

_TMP_PREFIXES = (".tmp_", ".old_")


# ------------------------------------------------------------------ directories
def raw_root():    return Path(config.CACHE_DIR) / "raw" / str(config.RAW_VERSION)
def feature_dir(): return Path(config.CACHE_DIR) / "features"
def model_dir():   return Path(config.CACHE_DIR) / "models"
def output_path(name):
    """Path of a file inside OUTPUT_DIR (the folder is created on demand)."""
    p = Path(config.OUTPUT_DIR) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _check_split(split):
    if split not in SPLITS:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")


def _check_id(video_id):
    s = str(video_id)
    if not s or s != s.strip() or any(c in s for c in "/\\") or s in (".", "..") or s.startswith("."):
        raise ValueError(f"unsafe video id {video_id!r}")
    return s


# ------------------------------------------------------------------ ids and labels
def norm_id(x):
    """'12' / 12 / '00012' / '00012.mp4' -> '00012'. Non-numeric ids are kept as given."""
    s = str(x).strip()
    if s.lower().endswith(VIDEO_EXT):
        s = s[:-len(VIDEO_EXT)]
    return s.zfill(ID_WIDTH) if s.isdigit() else s


def _split_paths(split):
    """-> (label csv, video folder) of a split. 'train' = the 10 s clips cut by preprocessing.py."""
    _check_split(split)
    if split == "train":
        return Path(config.TRAIN_CLIPS_CSV), Path(config.TRAIN_CLIPS_DIR)
    return Path(config.TEST_CSV), Path(config.TEST_DIR)


def load_labels(split):
    """
    -> DataFrame[video_id, label, t_event, t_alert]; NaN where unknown (all of test; negatives' event/alert).
    train times are relative to the start of the 10 s clip. Validates ids (unique) and labels (0/1, positives
    need an event time) so that bad CSV rows fail here, not deep inside the pipeline.
    """
    path, _ = _split_paths(split)
    raw = pd.read_csv(path, dtype=str)                    # strings: keeps leading zeros
    cols = {c.strip().lower(): c for c in raw.columns}

    def find(key, required):
        for cand in _CANDIDATES[key]:
            if cand in cols:
                return cols[cand]
        if required:
            raise KeyError(f"{path.name}: no column for '{key}'. Found columns: {list(raw.columns)}. "
                           f"Add the right name to _CANDIDATES in store.py")
        return None

    c_id = find("video_id", True)
    raw = raw.dropna(subset=[c_id])
    c_label = find("label", split == "train")
    c_event, c_alert = find("t_event", False), find("t_alert", False)

    def num(col):
        if col is None:
            return np.full(len(raw), np.nan)
        return pd.to_numeric(raw[col], errors="coerce").to_numpy(float)

    out = pd.DataFrame({"video_id": raw[c_id].map(norm_id).to_numpy(),
                        "label": num(c_label), "t_event": num(c_event), "t_alert": num(c_alert)})

    if out["video_id"].duplicated().any():
        dup = out.loc[out["video_id"].duplicated(), "video_id"].tolist()[:5]
        raise ValueError(f"{path.name}: duplicate video ids, e.g. {dup}")
    if split == "train":
        bad = out[~out["label"].isin([0.0, 1.0])]
        if len(bad):
            raise ValueError(f"{path.name}: label must be 0 or 1, bad ids: {bad['video_id'].tolist()[:5]}")
        nope = out[(out["label"] == 1.0) & out["t_event"].isna()]
        if len(nope):
            raise ValueError(f"{path.name}: positive videos without time_of_event: {nope['video_id'].tolist()[:5]}")
    return out.reset_index(drop=True)


def video_path(split, video_id):
    _, folder = _split_paths(split)
    return folder / f"{_check_id(video_id)}{VIDEO_EXT}"


def missing_videos(split, ids=None):
    """Ids that have a label row but no video file on disk (a quick sanity check before a long run)."""
    ids = list(load_labels(split)["video_id"]) if ids is None else [norm_id(i) for i in ids]
    return [i for i in ids if not video_path(split, i).is_file()]


# ------------------------------------------------------------------ small IO helpers
def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _write_json(obj, indent=None):
    return lambda p: Path(p).write_text(json.dumps(obj, default=_json_default, indent=indent), encoding="utf-8")


def _retry(fn, attempts=8, delay=0.25):
    """Windows can refuse a rename for a moment (antivirus / indexer holding a file). Retry, then give up."""
    for i in range(attempts):
        try:
            return fn()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay * (i + 1))


def _atomic_write_file(path, writer):
    """writer(tmp_path) writes the whole file; os.replace then swaps it in. A crash leaves the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        writer(tmp)
        _retry(lambda: os.replace(tmp, path))
    finally:
        if tmp.exists():
            tmp.unlink()


# ------------------------------------------------------------------ raw validation and typing
def _to_schema_frame(df, schema, name):
    """Strictly select + type the columns of `df` to match `schema` (no extra / missing columns)."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name}: expected a DataFrame, got {type(df).__name__}")
    missing = [c for c in schema.names if c not in df.columns]
    extra = [c for c in df.columns if c not in schema.names]
    if missing or extra:
        raise ValueError(f"{name}: columns must be exactly {schema.names}; missing {missing}, unexpected {extra}")

    out = {}
    for field in schema:
        col = pd.to_numeric(df[field.name], errors="raise").to_numpy(dtype=np.float64)
        if field.name in _NAN_OK:
            if np.isinf(col).any():
                raise ValueError(f"{name}.{field.name}: contains infinite values")
        elif not np.isfinite(col).all():
            raise ValueError(f"{name}.{field.name}: contains NaN/inf (only flow statistics may be NaN)")
        if pa.types.is_integer(field.type) and not np.all(col == np.round(col)):
            raise ValueError(f"{name}.{field.name}: must hold whole numbers")
        out[field.name] = col.astype(field.type.to_pandas_dtype())
    return pd.DataFrame(out, columns=schema.names)


def _prepare_boxes(boxes):
    b = _to_schema_frame(boxes, BOX_SCHEMA, "boxes")
    b = b.sort_values(["t_sec", "track_id"], kind="stable").reset_index(drop=True)

    if b.duplicated(["frame", "track_id"]).any():
        raise ValueError("boxes: duplicate (frame, track_id) rows")
    if ((b["x2"] < b["x1"]) | (b["y2"] < b["y1"])).any():
        raise ValueError("boxes: found boxes with x2 < x1 or y2 < y1")
    for c in ("flow_mean", "flow_median", "flow_std", "flow_max"):
        if (b[c] < 0).any():
            raise ValueError(f"boxes.{c}: flow magnitudes cannot be negative")

    if ((b["best_iou"] < 0) | (b["best_iou"] > 1 + 1e-6)).any():
        raise ValueError("boxes.best_iou must lie in [0, 1]")
    if (b["cls"] < 0).any():
        raise ValueError("boxes.cls must be a class id >= 0")
    if (b["best_partner"] < -1).any():
        raise ValueError("boxes.best_partner must be a track id or -1")
    if ((b["best_partner"] == -1) != (b["best_iou"] == 0)).any():
        raise ValueError("boxes: best_partner == -1 must coincide with best_iou == 0 (Section 6.1)")
    if (b["best_partner"] == b["track_id"]).any():
        raise ValueError("boxes: a track cannot be its own best_partner")

    has_p = b["best_partner"] != -1
    if has_p.any():
        want = pd.MultiIndex.from_arrays([b.loc[has_p, "frame"], b.loc[has_p, "best_partner"]])
        have = pd.MultiIndex.from_arrays([b["frame"], b["track_id"]])
        if not want.isin(have).all():
            raise ValueError("boxes: best_partner refers to a track that has no box in the same frame")
    return b


def _prepare_frames(frames):
    f = _to_schema_frame(frames, FRAME_SCHEMA, "frames")
    if len(f) == 0:
        raise ValueError("frames: no processed frames (the video produced nothing)")
    f = f.sort_values("t_sec", kind="stable").reset_index(drop=True)

    # Rows are samples on a fixed time grid, so TIME is the key. `frame` is the nearest native frame: it may repeat
    # (video slower than the grid) but never goes backwards.
    if not (np.diff(f["t_sec"].to_numpy(np.float64)) > 0).all():
        raise ValueError("frames: t_sec must be unique and strictly increasing")
    if not (np.diff(f["frame"].to_numpy(np.int64)) >= 0).all():
        raise ValueError("frames: frame numbers must not decrease as t_sec increases")
    if (f["n_cars"] < 0).any():
        raise ValueError("frames.n_cars cannot be negative")
    for c in ("flow_mean", "flow_median", "flow_std", "flow_max"):
        if (f[c] < 0).any():
            raise ValueError(f"frames.{c}: flow magnitudes cannot be negative")
    return f


def _check_consistency(boxes, frames, fps):
    """
    Cross-table integrity. The two tables live on different time bases (boxes: native frames, frames: a fixed time
    grid), so they are tied together through the frame number and the video's fps:
      * frames.n_cars == number of boxes at that row's `frame` (boxes at native frames that no grid row points to
        are legal: a video faster than the grid skips some native frames)
      * boxes.t_sec == frame / fps
      * frames.frame is the nearest native frame: within one frame of t_sec * fps
    """
    counts = boxes.groupby("frame").size().reindex(frames["frame"]).fillna(0).astype(np.int64).to_numpy()
    expected = frames["n_cars"].to_numpy(np.int64)
    if not np.array_equal(counts, expected):
        bad = frames["frame"].to_numpy()[counts != expected][:5]
        raise ValueError(f"frames.n_cars disagrees with the number of boxes at that frame (frames {bad.tolist()} ...)")

    if len(boxes):
        t_expect = boxes["frame"].to_numpy(np.float64) / fps
        if not np.allclose(boxes["t_sec"].to_numpy(np.float64), t_expect, atol=1e-3):
            raise ValueError("boxes.t_sec must equal frame / fps")

    off = np.abs(frames["t_sec"].to_numpy(np.float64) * fps - frames["frame"].to_numpy(np.float64))
    if off.max() > 1.0 + 1e-3:
        raise ValueError("frames.frame must be the nearest native frame (within one frame of t_sec * fps)")


def _prepare_meta(split, video_id, meta, n_box_rows):
    missing = [k for k in _META_REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"meta: missing keys {missing}")
    if meta.get("video_id", video_id) != video_id:
        raise ValueError(f"meta['video_id'] = {meta['video_id']!r} does not match {video_id!r}")
    if not (meta["fps"] > 0 and meta["width"] > 0 and meta["height"] > 0):
        raise ValueError("meta: fps, width and height must be positive")

    out = {"video_id": video_id, "split": split, "raw_version": str(config.RAW_VERSION)}
    out.update({k: v for k, v in meta.items() if k not in ("video_id", "split", "raw_version", "status", "n_box_rows")})
    out["n_box_rows"] = int(n_box_rows)
    out["status"] = "ok"
    return out


# ------------------------------------------------------------------ raw artifacts
def raw_dir(split, video_id):
    """cache/raw/{RAW_VERSION}/{split}/{video_id}"""
    _check_split(split)
    return raw_root() / split / _check_id(video_id)


def has_raw(split, video_id):
    """True iff the video's folder has a meta.json with status 'ok' (and both tables). Never raises on junk."""
    d = raw_dir(split, video_id)
    try:
        if not ((d / "boxes.parquet").is_file() and (d / "frames.parquet").is_file()):
            return False
        return json.loads((d / "meta.json").read_text(encoding="utf-8")).get("status") == "ok"
    except (OSError, ValueError):
        return False


def _publish(tmp, final):
    """
    Move the finished temp folder into place. Directory os.replace() cannot overwrite a non-empty folder on Windows,
    so: park the old folder, rename the new one in, delete the old one. If the rename fails the old folder is restored.
    """
    old = None
    if final.exists():
        old = final.with_name(f".old_{final.name}_{uuid.uuid4().hex[:8]}")
        _retry(lambda: os.rename(final, old))
    try:
        _retry(lambda: os.rename(tmp, final))
    except BaseException:
        if old is not None and not final.exists():
            _retry(lambda: os.rename(old, final))
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def save_raw(split, video_id, boxes, frames, meta):
    """
    Validate, type and write one video's raw tables atomically. `meta` is not modified; the stored copy gains
    video_id, split, raw_version, n_box_rows and status = "ok". Raises ValueError on any contract violation,
    before anything is written.
    """
    final = raw_dir(split, video_id)
    b = _prepare_boxes(boxes)
    f = _prepare_frames(frames)
    meta_out = _prepare_meta(split, video_id, meta, len(b))
    _check_consistency(b, f, float(meta_out["fps"]))

    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f"{_TMP_PREFIXES[0]}{video_id}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        pq.write_table(pa.Table.from_pandas(b, schema=BOX_SCHEMA, preserve_index=False),
                       tmp / "boxes.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(f, schema=FRAME_SCHEMA, preserve_index=False),
                       tmp / "frames.parquet", compression="zstd")
        _write_json(meta_out, indent=2)(tmp / "meta.json")          # last: it is the completion marker
        _publish(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_raw(split, video_id):
    """-> (boxes_df, frames_df, meta). Columns keep their stored dtypes (float32 / int32); features.py casts."""
    if not has_raw(split, video_id):
        raise FileNotFoundError(f"no complete raw cache for {split}/{video_id} under {raw_root()}")
    d = raw_dir(split, video_id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return pd.read_parquet(d / "boxes.parquet"), pd.read_parquet(d / "frames.parquet"), meta


def cached_ids(split):
    """Ids of all complete videos of a split (sorted)."""
    _check_split(split)
    base = raw_root() / split
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and has_raw(split, p.name))


def clean_temp(split=None, min_age_sec=3600):
    """
    Delete temp / parked folders left behind by a crashed save (names start with '.tmp_' or '.old_').
    Only folders older than `min_age_sec` are removed, so a parallel worker's save in progress is never touched.
    Returns the number of folders removed.
    """
    splits = SPLITS if split is None else (split,)
    removed, now = 0, time.time()
    for s in splits:
        _check_split(s)
        base = raw_root() / s
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if p.is_dir() and p.name.startswith(_TMP_PREFIXES) and now - p.stat().st_mtime >= min_age_sec:
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
    return removed


# ------------------------------------------------------------------ batch-run control (build_cache.py pause / stop)
CONTROL_FLAGS = ("pause", "stop")


def control_path(name):
    """cache/raw/{RAW_VERSION}/_{name}: 'pause' / 'stop' flag files and 'progress.json' of a running build_cache."""
    if name not in CONTROL_FLAGS + ("progress.json",):
        raise ValueError(f"unknown control file {name!r}")
    return raw_root() / f"_{name}"


def set_flag(name, on=True):
    """Create (on=True) or remove a control flag. Idempotent."""
    p = control_path(name)
    if on:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    elif p.exists():
        p.unlink()


def flag_set(name):
    return control_path(name).exists()


def write_progress(info):
    _atomic_write_file(control_path("progress.json"), _write_json(info, indent=2))


def read_progress():
    try:
        return json.loads(control_path("progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ failures
def log_failure(video_id, err, split=None):
    """Append one line to cache/raw/{RAW_VERSION}/failures.txt: time <TAB> split <TAB> id <TAB> error."""
    msg = err if isinstance(err, str) else f"{type(err).__name__}: {err}"
    msg = " ".join(str(msg).split())                          # one physical line per failure
    path = raw_root() / "failures.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{split or '-'}\t{video_id}\t{msg}\n")


def load_failures():
    """-> DataFrame[time, split, video_id, error] (empty if nothing failed)."""
    path = raw_root() / "failures.txt"
    cols = ["time", "split", "video_id", "error"]
    if not path.is_file():
        return pd.DataFrame(columns=cols)
    rows = [ln.rstrip("\n").split("\t", 3) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return pd.DataFrame([r + [""] * (4 - len(r)) for r in rows], columns=cols)


# ------------------------------------------------------------------ generic tables
def _table_path(name, where):
    if where == "features":
        base = feature_dir()
    elif where == "outputs":
        base = Path(config.OUTPUT_DIR)
    else:
        raise ValueError(f"where must be 'features' or 'outputs', got {where!r}")
    return base / f"{name}.parquet"


def save_table(name, df, where="features"):
    _atomic_write_file(_table_path(name, where), lambda p: df.to_parquet(p, index=False))


def load_table(name, where="features"):
    return pd.read_parquet(_table_path(name, where))


# ------------------------------------------------------------------ models
def save_model(obj, feature_names, params, metrics, version):
    import joblib
    _atomic_write_file(model_dir() / f"{version}_hgb.joblib", lambda p: joblib.dump(obj, p))
    sidecar = {"version": version, "feature_names": list(feature_names), "params": params, "metrics": metrics}
    _atomic_write_file(model_dir() / f"{version}_hgb.json", _write_json(sidecar, indent=2))


def load_model(version):
    """-> (model, feature_names). predict.py / demo.py align their columns by feature_names."""
    import joblib
    obj = joblib.load(model_dir() / f"{version}_hgb.joblib")
    names = json.loads((model_dir() / f"{version}_hgb.json").read_text(encoding="utf-8"))["feature_names"]
    return obj, names