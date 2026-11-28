"""
features.py - raw tables (boxes, frames, meta) -> one feature row per road user at time t_end (ARCHITECTURE.md 8.6, 10).

Pure functions of raw data: no file IO, no model, no labels, no absolute time. Imports config only.
Window = (t_end - WINDOW, t_end] with a WINDOW_TOL tolerance; float32 inputs are cast to float64 first.

    build_rows(boxes_df, frames_df, meta, t_end) -> DataFrame["track_id"] + FEATURE_NAMES
        row 0  : scene row (track_id = -1; vehicle features NaN)
        rows 1+: one per vehicle alive at t_end (seen within ALIVE_SEC), ascending track_id
        never raises on sparse / empty data (uses NaN)

Adding a feature = a function with @scene_group / @track_group here + bump FEATURE_VERSION. Nothing else changes.
"""
import numpy as np
import pandas as pd

import config

FEATURE_VERSION = "v3"      # v3 = 14 baseline (S1-S4) + 9 ego-path (group A, rev 3.6) + 6 class / ego-motion (rev 3.7)

VRU_CLASSES = (0, 1, 3)     # COCO person, bicycle, motorcycle: vulnerable road users
LARGE_CLASSES = (5, 7)      # COCO bus, truck

_BOX_NUM = ["t_sec", "x1", "y1", "x2", "y2", "flow_median", "best_iou"]
_FRAME_NUM = ["t_sec", "flow_median", "flow_max", "n_cars"]

# ------------------------------------------------------------------ registry
_SCENE_GROUPS = []      # [(keys, fn(ctx) -> dict)]          once per t_end
_TRACK_GROUPS = []      # [(keys, fn(ctx, tid) -> dict)]     once per alive vehicle


def scene_group(keys):
    def register(fn):
        _SCENE_GROUPS.append((list(keys), fn))
        return fn
    return register


def track_group(keys):
    def register(fn):
        _TRACK_GROUPS.append((list(keys), fn))
        return fn
    return register


def _run(groups, ctx, *args):
    out = {}
    for keys, fn in groups:
        res = fn(ctx, *args)
        extra = set(res) - set(keys)
        assert not extra, f"{fn.__name__} returned undeclared keys {sorted(extra)}"
        for k in keys:
            out[k] = res.get(k, np.nan)
    return out


# ------------------------------------------------------------------ helpers
def _slope(t, y, min_n):
    """Least-squares slope of y vs t over finite points; NaN with too few points or no time spread."""
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < max(min_n, 2) or np.ptp(t) == 0:
        return np.nan
    tc = t - t.mean()
    return float((tc * (y - y.mean())).sum() / (tc * tc).sum())


def _slice(df, lo, hi):
    """Rows with lo < t_sec <= hi (t_sec sorted; sorted here if it is not), via searchsorted."""
    if df is None or len(df) == 0:
        return None
    t = df["t_sec"].to_numpy(np.float64)
    if len(t) > 1 and not (np.diff(t) >= 0).all():
        df = df.sort_values("t_sec", kind="stable")
        t = df["t_sec"].to_numpy(np.float64)
    i, j = np.searchsorted(t, lo, side="right"), np.searchsorted(t, hi, side="right")
    return df.iloc[i:j] if j > i else None


class Track:
    """One vehicle's samples inside the window, time-sorted, float64."""
    __slots__ = ("frame", "t", "x1", "y1", "x2", "y2", "fmed", "partner", "iou", "cls")

    def __init__(self, g):
        self.frame = g["frame"].to_numpy(np.int64)
        self.cls = g["cls"].to_numpy(np.int64) if "cls" in g else None              # RAW v3+
        self.partner = g["best_partner"].to_numpy(np.int64)
        for c, a in zip(("t", "x1", "y1", "x2", "y2", "fmed", "iou"), _BOX_NUM):
            setattr(self, c, g[a].to_numpy(np.float64))

    @property
    def w(self):
        return self.x2 - self.x1

    def __len__(self):
        return len(self.t)


# ------------------------------------------------------------------ window context
class WindowContext:
    """Everything a feature may look at: the window (t_end - WINDOW, t_end], nothing later."""

    def __init__(self, boxes_df, frames_df, meta, t_end):
        tol = config.WINDOW_TOL
        self.t_end = float(t_end)
        lo, hi = self.t_end - config.WINDOW + tol, self.t_end + tol
        self.W, self.H = float(meta["width"]), float(meta["height"])
        self.Hu = self.H - round(config.BOTTOM_MASK_PX * self.H / config.MASK_REF_HEIGHT)   # usable (unmasked) height

        f = _slice(frames_df, lo, hi)
        self.f_t = f["t_sec"].to_numpy(np.float64) if f is not None else np.empty(0)
        self.f_med = f["flow_median"].to_numpy(np.float64) if f is not None else np.empty(0)
        self.f_max = f["flow_max"].to_numpy(np.float64) if f is not None else np.empty(0)
        self.f_ncars = f["n_cars"].to_numpy(np.float64) if f is not None else np.empty(0)
        n = len(self.f_t)
        for c in ("flow_dx", "flow_dy", "flow_div"):                                  # RAW v3+; NaN on older caches
            setattr(self, "f_" + c[5:], f[c].to_numpy(np.float64) if f is not None and c in f else np.full(n, np.nan))

        b = _slice(boxes_df, lo, hi)
        self.by_track = {}
        self.boxes_per_frame = {}
        if b is not None:
            for tid, g in b.groupby("track_id", sort=True):
                self.by_track[int(tid)] = Track(g.sort_values("t_sec", kind="stable"))
            self.boxes_per_frame = b.groupby("frame").size().to_dict()

        cut = self.t_end - config.ALIVE_SEC - tol
        self.alive_ids = [tid for tid, s in self.by_track.items() if s.t[-1] >= cut]
        self.lost_ids = [tid for tid, s in self.by_track.items() if s.t[-1] < cut]
        self._memo = {}

    def _m(self, key, fn):
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    # ---- derived per-track quantities (memoised; derived on read, never stored)
    def growth(self, tid):
        """Slope of ln(box_width / W) vs time (~ 1 / time-to-contact)."""
        def f():
            s = self.by_track.get(tid)
            if s is None:
                return np.nan
            keep = s.w > 0
            return _slope(s.t[keep], np.log(s.w[keep] / self.W), config.MIN_TRACK_SAMPLES)
        return self._m(("growth", tid), f)

    def lateral_speed(self, tid):
        def f():
            s = self.by_track[tid]
            return _slope(s.t, (s.x1 + s.x2) / 2.0 / self.W, config.MIN_TRACK_SAMPLES)
        return self._m(("lat", tid), f)

    def in_path(self, tid):
        """
        Overlap of the latest box with the ego corridor, in [0, 1]: 1 if the box's horizontal extent covers the frame
        centre, falling linearly to 0 as its nearest edge moves one corridor half-width away. The half-width depends on
        the box's lower edge (perspective): CORRIDOR_MIN + CORRIDOR_SLOPE * max(0, y2/H - HORIZON_FRAC).
        """
        def f():
            s = self.by_track[tid]
            hw = config.CORRIDOR_MIN + config.CORRIDOR_SLOPE * max(0.0, s.y2[-1] / self.H - config.HORIZON_FRAC)
            gap = max(0.0, s.x1[-1] / self.W - 0.5, 0.5 - s.x2[-1] / self.W)
            return float(np.clip(1.0 - gap / hw, 0.0, 1.0))
        return self._m(("path", tid), f)

    def path_looming(self, tid):
        g = self.growth(tid)
        return np.nan if np.isnan(g) else self.in_path(tid) * g

    def area_frac(self, s):
        """Box area / usable frame area, per sample."""
        return s.w * (s.y2 - s.y1) / (self.W * self.Hu)


# ================================================================== SCENE features (13)
@scene_group(["flow_med_mean", "flow_med_max", "flow_med_slope", "flow_peak"])
def flow_feats(ctx):                                                       # S4
    ok = np.isfinite(ctx.f_med)
    if ok.sum() < config.MIN_FLOW_SAMPLES:
        return {}
    return {"flow_med_mean": float(ctx.f_med[ok].mean()),
            "flow_med_max": float(ctx.f_med[ok].max()),
            "flow_med_slope": _slope(ctx.f_t, ctx.f_med, config.MIN_FLOW_SAMPLES),
            "flow_peak": float(np.nanmax(ctx.f_max)) if np.isfinite(ctx.f_max).any() else np.nan}


@scene_group(["n_tracks_mean"])
def scene_counts(ctx):
    return {"n_tracks_mean": float(ctx.f_ncars.mean())} if len(ctx.f_ncars) else {}


@scene_group(["path_looming_max"])
def path_looming_scene(ctx):                                               # A1: fastest-looming car in the ego path
    v = [ctx.path_looming(t) for t in ctx.alive_ids]
    v = [x for x in v if np.isfinite(x)]
    return {"path_looming_max": float(max(v))} if v else {}


@scene_group(["path_area_max", "path_area_growth"])
def nearest_in_path(ctx):                                                  # A5: nearest object in the ego path
    if not ctx.alive_ids:
        return {"path_area_max": 0.0}                                      # nothing in view = nothing in the path
    score = {t: ctx.in_path(t) * ctx.area_frac(ctx.by_track[t])[-1] for t in ctx.alive_ids}
    best = max(score, key=lambda t: (score[t], -t))                        # ties -> lowest id
    out = {"path_area_max": float(score[best])}
    if score[best] > 0:
        s = ctx.by_track[best]
        a = ctx.area_frac(s)
        keep = a > 0
        out["path_area_growth"] = _slope(s.t[keep], np.log(a[keep]), config.MIN_TRACK_SAMPLES)
    return out


@scene_group(["lost_close_n"])
def lost_close(ctx):                                                       # A6: track vanished while close
    n = 0
    for tid in ctx.lost_ids:
        s = ctx.by_track[tid]
        if s.y2[-1] >= config.LOST_BOTTOM_FRAC * ctx.Hu or s.w[-1] / ctx.W >= config.LOST_WIDTH_FRAC:
            n += 1
    return {"lost_close_n": float(n)}


@scene_group(["ego_dx_mean", "ego_dy_mean", "flow_div_mean", "flow_div_slope"])
def ego_motion(ctx):                                                       # whole-frame flow direction (RAW v3)
    """
    ego_dx_mean: mean sideways image motion (camera yaw: turning / swerving; sign = direction).
    ego_dy_mean: mean vertical image motion (camera pitch: e.g. the nose dipping under hard braking).
    flow_div_mean / flow_div_slope: mean expansion of the flow field (forward motion / looming) and its trend
    (a falling expansion = slowing down).
    """
    ok = np.isfinite(ctx.f_dx) & np.isfinite(ctx.f_dy) & np.isfinite(ctx.f_div)
    if ok.sum() < config.MIN_FLOW_SAMPLES:
        return {}
    return {"ego_dx_mean": float(ctx.f_dx[ok].mean()),
            "ego_dy_mean": float(ctx.f_dy[ok].mean()),
            "flow_div_mean": float(ctx.f_div[ok].mean()),
            "flow_div_slope": _slope(ctx.f_t[ok], ctx.f_div[ok], config.MIN_FLOW_SAMPLES)}


# ================================================================== VEHICLE features (16)
@track_group(["width_growth", "width_frac", "bottom_frac"])
def size_feats(ctx, tid):                                                  # S1
    s = ctx.by_track[tid]
    return {"width_growth": ctx.growth(tid),
            "width_frac": float(s.w[-1] / ctx.W),
            "bottom_frac": float(s.y2[-1] / ctx.H)}


@track_group(["center_x_frac", "lateral_speed", "lateral_range"])
def lateral_feats(ctx, tid):                                               # S3
    s = ctx.by_track[tid]
    cx = (s.x1 + s.x2) / 2.0 / ctx.W
    out = {"center_x_frac": float(cx[-1])}
    if len(s) >= config.MIN_TRACK_SAMPLES:
        out["lateral_speed"] = ctx.lateral_speed(tid)
        out["lateral_range"] = float(cx.max() - cx.min())
    return out


@track_group(["iou_max", "iou_trend", "partner_growth"])
def pair_feats(ctx, tid):                                                  # S2 (stored best partner / IoU)
    s = ctx.by_track[tid]
    counts = np.array([ctx.boxes_per_frame.get(int(fr), 0) for fr in s.frame])
    if (counts <= 1).all():
        return {}                                                          # alone at every sample -> NaN
    peak = float(s.iou.max())
    if peak <= 0:
        return {"iou_max": 0.0}                                            # others present, none overlapped
    out = {"iou_max": peak}
    has = s.partner != -1
    if has.sum() >= config.MIN_PAIR_FRAMES:
        out["iou_trend"] = _slope(s.t[has], s.iou[has], config.MIN_PAIR_FRAMES)
    partner = int(s.partner[int(np.argmax(s.iou))])                        # first sample of the peak
    p = ctx.by_track.get(partner)
    if p is not None and len(p) >= config.MIN_TRACK_SAMPLES:
        out["partner_growth"] = ctx.growth(partner)
    return out


@track_group(["in_path", "path_looming"])
def path_feats(ctx, tid):                                                  # A1: in the ego corridor, and looming
    return {"in_path": ctx.in_path(tid), "path_looming": ctx.path_looming(tid)}


@track_group(["bottom_speed"])
def bottom_speed(ctx, tid):                                                # A2: lower edge moving down = closing in
    s = ctx.by_track[tid]
    return {"bottom_speed": _slope(s.t, s.y2 / ctx.H, config.MIN_TRACK_SAMPLES)}


@track_group(["cut_in"])
def cut_in(ctx, tid):                                                      # A3: moving toward the centre, scaled by size
    v = ctx.lateral_speed(tid)
    if np.isnan(v):
        return {}
    s = ctx.by_track[tid]
    cx = (s.x1[-1] + s.x2[-1]) / 2.0 / ctx.W
    toward = -np.sign(cx - 0.5) * v                                        # > 0: heading toward the frame centre
    return {"cut_in": float(toward * s.w[-1] / ctx.W)}


@track_group(["rel_flow"])
def rel_flow(ctx, tid):                                                    # A4: box flow vs scene flow
    s = ctx.by_track[tid]
    ok_f = np.isfinite(ctx.f_med)
    if ok_f.sum() < 2:
        return {}
    scene = np.interp(s.t, ctx.f_t[ok_f], ctx.f_med[ok_f], left=np.nan, right=np.nan)
    d = s.fmed - scene
    d = d[np.isfinite(d)]
    return {"rel_flow": float(d.mean())} if len(d) >= config.MIN_FLOW_SAMPLES else {}


@track_group(["is_vru", "is_large"])
def road_user_class(ctx, tid):                                             # object class (RAW v3)
    """Majority class of the track's window samples: vulnerable road user (person / bicycle / motorcycle), or large."""
    s = ctx.by_track[tid]
    if s.cls is None or len(s.cls) == 0:
        return {}
    vals, counts = np.unique(s.cls, return_counts=True)
    c = int(vals[np.argmax(counts)])                                       # ties -> lowest class id
    return {"is_vru": float(c in VRU_CLASSES), "is_large": float(c in LARGE_CLASSES)}


# ------------------------------------------------------------------ public API
SCENE_KEYS = [k for keys, _ in _SCENE_GROUPS for k in keys]
TRACK_KEYS = [k for keys, _ in _TRACK_GROUPS for k in keys]
FEATURE_NAMES = SCENE_KEYS + TRACK_KEYS
assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES), "duplicate feature name"


def build_rows(boxes_df, frames_df, meta, t_end):
    ctx = WindowContext(boxes_df, frames_df, meta, t_end)
    scene = _run(_SCENE_GROUPS, ctx)
    rows = [{"track_id": -1, **scene}]
    for tid in ctx.alive_ids:
        rows.append({"track_id": tid, **scene, **_run(_TRACK_GROUPS, ctx, tid)})
    out = pd.DataFrame(rows, columns=["track_id"] + FEATURE_NAMES)
    out["track_id"] = out["track_id"].astype("int64")
    out[FEATURE_NAMES] = out[FEATURE_NAMES].astype("float64")
    return out
