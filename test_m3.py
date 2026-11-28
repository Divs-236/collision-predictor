"""
test_m3.py - M3 acceptance for features.py (ARCHITECTURE.md Section 8.6, 10, 19).

    python test_m3.py           # synthetic tests (known answers, sparse/empty data, causality, float32 edges)
    python test_m3.py --real    # + build_rows on every cached train clip at every STRIDE_SEC time: never raises,
                                #   correct columns, value ranges, NaN rates per feature
"""
import argparse
import sys
import traceback

import numpy as np
import pandas as pd

import config
import features
from features import FEATURE_NAMES, SCENE_KEYS, TRACK_KEYS, build_rows

W, H, FPS = 1280, 720, 30.0
META = {"width": W, "height": H, "fps": FPS, "start_sec": 0.0, "end_sec": 10.0}
HU = H - round(config.BOTTOM_MASK_PX * H / config.MASK_REF_HEIGHT)


def make(tracks, n_frames=60, flow=1.0, dtype=np.float32, classes=None, direction=(0.2, -0.1, 0.05)):
    """
    tracks: {tid: fn(k) -> (x1, y1, x2, y2) or None}  for native frame k (30 fps).
    Returns (boxes, frames) in the stored schema, with best_partner / best_iou filled by a simple IoU.
    """
    rows = []
    for k in range(n_frames):
        present = {tid: f(k) for tid, f in tracks.items() if f(k) is not None}
        for tid, (x1, y1, x2, y2) in present.items():
            bp, bi = -1, 0.0
            for o, (a1, b1, a2, b2) in present.items():
                if o == tid:
                    continue
                iw, ih = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
                if iw > 0 and ih > 0:
                    inter = iw * ih
                    u = inter / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - inter)
                    if u > bi:
                        bp, bi = o, u
            rows.append(dict(frame=k, t_sec=k / FPS, track_id=tid, x1=x1, y1=y1, x2=x2, y2=y2,
                             flow_mean=2 * flow, flow_median=2 * flow, flow_std=0.1, flow_max=3 * flow,
                             best_partner=bp, best_iou=bi, cls=(classes or {}).get(tid, 2)))
    boxes = pd.DataFrame(rows, columns=["frame", "t_sec", "track_id", "x1", "y1", "x2", "y2", "flow_mean",
                                        "flow_median", "flow_std", "flow_max", "best_partner", "best_iou", "cls"])
    frames = pd.DataFrame({"frame": np.arange(n_frames), "t_sec": np.arange(n_frames) / FPS,
                           "flow_mean": flow, "flow_median": flow, "flow_std": 0.1, "flow_max": 4 * flow,
                           "flow_dx": direction[0], "flow_dy": direction[1],
                           "flow_div": direction[2] * (1 + np.arange(n_frames) / FPS)})      # expansion rising 1x/s
    frames.loc[0, ["flow_mean", "flow_median", "flow_std", "flow_max", "flow_dx", "flow_dy", "flow_div"]] = np.nan
    frames["n_cars"] = boxes.groupby("frame").size().reindex(frames["frame"]).fillna(0).astype(int).to_numpy()
    boxes = boxes.sort_values(["t_sec", "track_id"]).reset_index(drop=True)
    for df in (boxes, frames):                                  # stored dtypes
        for c in df.columns:
            df[c] = df[c].astype(np.int32 if c in ("frame", "track_id", "best_partner", "n_cars", "cls") else dtype)
    return boxes, frames


def row(df, tid):
    return df[df["track_id"] == tid].iloc[0]


def approaching(k, cx=640.0, w0=100.0, rate=1.05, bottom0=450.0):
    """Centred car whose width grows by `rate` per second (ln-width slope = ln(rate))."""
    w = w0 * rate ** (k / FPS)
    return (cx - w / 2, bottom0 - 0.6 * w, cx + w / 2, bottom0 + 0.2 * (w - w0))


# ------------------------------------------------------------------ tests
def test_columns_and_scene_row():
    b, f = make({1: approaching})
    out = build_rows(b, f, META, 1.5)
    assert list(out.columns) == ["track_id"] + FEATURE_NAMES and len(FEATURE_NAMES) == 29
    assert out["track_id"].tolist() == [-1, 1]
    assert out.loc[0, TRACK_KEYS].isna().all()
    assert (out[SCENE_KEYS].nunique(dropna=False) <= 1).all()          # scene features identical on every row
    assert out.dtypes[FEATURE_NAMES].eq("float64").all()


def test_empty_and_sparse_never_raise():
    b, f = make({})
    for t in (0.0, 0.5, 1.5):
        out = build_rows(b, f, META, t)
        assert len(out) == 1 and out.loc[0, "path_area_max"] == 0.0 and out.loc[0, "lost_close_n"] == 0.0
    out = build_rows(b.iloc[:0], f.iloc[:0], META, 1.0)
    assert len(out) == 1 and np.isnan(out.loc[0, "flow_med_mean"])
    b, f = make({1: lambda k: (600, 300, 700, 400) if k == 40 else None})      # single sample
    r = row(build_rows(b, f, META, 40 / FPS), 1)
    assert np.isnan(r["width_growth"]) and np.isnan(r["lateral_speed"]) and r["width_frac"] > 0


def test_width_growth_and_path_looming():
    b, f = make({1: approaching, 2: lambda k: approaching(k, cx=100.0, w0=80.0)})
    out = build_rows(b, f, META, 1.5)
    r1, r2 = row(out, 1), row(out, 2)
    assert abs(r1["width_growth"] - np.log(1.05)) < 1e-4
    assert r1["in_path"] == 1.0 and r2["in_path"] == 0.0                       # centred vs far left
    assert abs(r1["path_looming"] - r1["width_growth"]) < 1e-12 and r2["path_looming"] == 0.0
    assert abs(out.loc[0, "path_looming_max"] - r1["path_looming"]) < 1e-12
    assert r1["bottom_speed"] > 0                                              # lower edge moves down


def test_in_path_soft_edge():
    # box whose right edge sits half a corridor half-width left of the centre -> in_path = 0.5
    y2 = 600.0
    hw = config.CORRIDOR_MIN + config.CORRIDOR_SLOPE * (y2 / H - config.HORIZON_FRAC)
    x2 = (0.5 - hw / 2) * W
    b, f = make({1: lambda k: (x2 - 200, 400, x2, y2)})
    assert abs(row(build_rows(b, f, META, 1.0), 1)["in_path"] - 0.5) < 1e-3


def test_cut_in_sign():
    left_moving_in = lambda k: (300 + 2 * k, 350, 500 + 2 * k, 500)           # left of centre, moving right
    right_moving_out = lambda k: (900 + 2 * k, 350, 1100 + 2 * k, 500)         # right of centre, moving right
    b, f = make({1: left_moving_in, 2: right_moving_out})
    out = build_rows(b, f, META, 1.5)
    assert row(out, 1)["cut_in"] > 0 > row(out, 2)["cut_in"]
    assert abs(row(out, 1)["cut_in"] - 2 * FPS / W * 200 / W) < 1e-6


def test_rel_flow():
    b, f = make({1: approaching}, flow=1.0)                                    # box median 2.0 vs scene 1.0
    assert abs(row(build_rows(b, f, META, 1.5), 1)["rel_flow"] - 1.0) < 1e-6


def test_nearest_in_path_area():
    b, f = make({1: approaching, 2: lambda k: approaching(k, cx=100.0, w0=300.0)})   # 2 bigger but off-path
    out = build_rows(b, f, META, 1.5)
    s = b[(b.track_id == 1) & (b.frame == 45)].iloc[0]
    want = (s.x2 - s.x1) * (s.y2 - s.y1) / (W * HU)
    assert abs(out.loc[0, "path_area_max"] - want) < 1e-6
    assert abs(out.loc[0, "path_area_growth"] - np.log(1.05) * 2) < 0.02      # area ~ w^2 here (h tied to w)


def test_lost_close():
    near_bottom = lambda k: (500, 400, 800, HU) if k <= 30 else None           # vanishes at the bottom edge
    far_gone = lambda k: (600, 300, 640, 330) if k <= 30 else None             # small, far away
    b, f = make({1: near_bottom, 2: far_gone, 3: approaching})
    out = build_rows(b, f, META, 40 / FPS)
    assert out.loc[0, "lost_close_n"] == 1.0 and out["track_id"].tolist() == [-1, 3]
    assert build_rows(b, f, META, 31 / FPS).loc[0, "lost_close_n"] == 0.0     # still alive -> not lost


def test_iou_feats_alone_none_overlap_and_partner():
    b, f = make({1: approaching})
    assert np.isnan(row(build_rows(b, f, META, 1.5), 1)["iou_max"])           # alone
    b, f = make({1: approaching, 2: lambda k: (50, 50, 150, 150)})
    assert row(build_rows(b, f, META, 1.5), 1)["iou_max"] == 0.0              # others, no overlap
    b, f = make({1: lambda k: (500, 300, 700, 500), 2: lambda k: (600 - 2 * k, 300, 800 - 2 * k, 500)})
    r = row(build_rows(b, f, META, 1.5), 1)
    assert r["iou_max"] > 0.5 and r["iou_trend"] > 0                          # overlap growing
    assert np.isfinite(r["partner_growth"])


def test_class_flags():
    b, f = make({1: approaching, 2: lambda k: (100, 300, 140, 420), 3: lambda k: (900, 300, 1100, 450)},
                classes={1: 2, 2: 0, 3: 7})                                    # car, person, truck
    out = build_rows(b, f, META, 1.5)
    assert (row(out, 1)["is_vru"], row(out, 1)["is_large"]) == (0.0, 0.0)
    assert (row(out, 2)["is_vru"], row(out, 2)["is_large"]) == (1.0, 0.0)
    assert (row(out, 3)["is_vru"], row(out, 3)["is_large"]) == (0.0, 1.0)
    b.loc[(b.track_id == 1) & (b.frame < 40), "cls"] = 3                       # majority vote inside the window
    assert row(build_rows(b, f, META, 1.5), 1)["is_vru"] == 1.0


def test_ego_motion():
    b, f = make({1: approaching}, direction=(0.2, -0.1, 0.05))
    r = build_rows(b, f, META, 1.5).iloc[0]
    assert abs(r["ego_dx_mean"] - 0.2) < 1e-6 and abs(r["ego_dy_mean"] + 0.1) < 1e-6
    assert abs(r["flow_div_mean"] - 0.05 * (1 + np.mean(np.arange(16, 46) / FPS))) < 1e-5
    assert abs(r["flow_div_slope"] - 0.05) < 1e-5


def test_older_cache_without_v3_columns():
    b, f = make({1: approaching})
    out = build_rows(b.drop(columns=["cls"]), f.drop(columns=["flow_dx", "flow_dy", "flow_div"]), META, 1.5)
    assert out[["ego_dx_mean", "flow_div_slope", "is_vru", "is_large"]].isna().all().all()
    assert np.isfinite(row(out, 1)["width_growth"])


def test_causality_future_data_ignored():
    b, f = make({1: approaching, 2: lambda k: (300 + 8 * k, 350, 500 + 8 * k, 500)}, n_frames=90)
    t = 1.5
    full = build_rows(b, f, META, t)
    cut = build_rows(b[b.t_sec <= t + 1e-4], f[f.t_sec <= t + 1e-4], META, t)
    pd.testing.assert_frame_equal(full, cut)


def test_float32_window_edge_kept():
    b, f = make({1: approaching}, n_frames=90)
    t = float(np.float32(41 / FPS))                    # the float32 time of a stored sample, read back as float64
    a = build_rows(b, f, META, 41 / FPS)               # exact float64 grid time
    c = build_rows(b, f, META, t)
    pd.testing.assert_frame_equal(a, c)


def test_unsorted_input_same_result():
    b, f = make({1: approaching, 2: lambda k: (300 + 8 * k, 350, 500 + 8 * k, 500)})
    a = build_rows(b, f, META, 1.5)
    c = build_rows(b.sample(frac=1, random_state=0), f.sample(frac=1, random_state=0), META, 1.5)
    pd.testing.assert_frame_equal(a, c)


SYNTHETIC = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


# ------------------------------------------------------------------ real data
def run_real():
    import store
    ids = store.cached_ids("train")
    if not ids:
        print("  no cached train clips")
        return True
    rows = []
    for v in ids:
        b, f, m = store.load_raw("train", v)
        t = m["start_sec"] + config.WINDOW
        while t <= m["end_sec"] + 1e-9:
            out = build_rows(b, f, m, t)
            assert list(out.columns) == ["track_id"] + FEATURE_NAMES
            assert out["track_id"].iloc[0] == -1 and out["track_id"].is_unique
            rows.append(out.assign(video_id=v))
            t += config.STRIDE_SEC
    d = pd.concat(rows, ignore_index=True)
    veh = d[d.track_id != -1]
    print(f"  {len(ids)} clips, {d.groupby(['video_id']).size().sum()} rows "
          f"({(d.track_id == -1).sum()} scene, {len(veh)} vehicle)")
    assert veh["in_path"].between(0, 1).all() and (d["lost_close_n"] >= 0).all()
    assert d[SCENE_KEYS].notna().any().all() and veh[TRACK_KEYS].notna().any().all()
    nan = pd.concat([d[SCENE_KEYS].isna().mean(), veh[TRACK_KEYS].isna().mean()])
    desc = pd.concat([d[SCENE_KEYS], veh[TRACK_KEYS]], axis=1).describe(percentiles=[.5]).T
    desc["nan_rate"] = nan
    print(desc[["nan_rate", "mean", "50%", "min", "max"]].round(3).to_string())
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true")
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
        print("\nreal (every cached train clip, every STRIDE_SEC):")
        try:
            run_real()
        except Exception:
            fails += 1
            print(traceback.format_exc())
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
