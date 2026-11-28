"""
test_m4.py - M4 acceptance for dataset.py (ARCHITECTURE.md Section 3, 8.7, 19).

    python test_m4.py           # synthetic: labels, sample times, Nexar crop rule, matched negatives, row assembly,
                                #   invariant checker, and an end-to-end build on synthetic clips in a temp cache
    python test_m4.py --real    # + build both tables from the real cache: invariants hold, deterministic, rows equal
                                #   features.build_rows, eval decision times of negatives match the positives
"""
import argparse
import os
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config
import dataset
import features
import store
from dataset import META_COLS

FIRST = config.WINDOW + config.WARMUP_SEC
META = {"start_sec": 0.0, "end_sec": 10.0, "width": 1280, "height": 720, "fps": 30.0}


def rec(vid="00001", label=1, t_event=5.0, t_alert=4.0):
    return SimpleNamespace(video_id=vid, label=label, t_event=t_event if label else np.nan,
                           t_alert=t_alert if label else np.nan)


# ------------------------------------------------------------------ pure functions
def test_window_label():
    lab, tte = dataset.window_label(0, np.nan, 3.0)
    assert lab == 0 and np.isnan(tte)
    assert dataset.window_label(1, 5.0, 5.0) is None and dataset.window_label(1, 5.0, 6.0) is None
    assert dataset.window_label(1, 5.0, 3.0) == (1, 2.0)                      # exactly at the horizon -> 1
    assert dataset.window_label(1, 5.0, 2.5) == (0, 2.5)
    for bad in [(np.nan, 5.0, 3.0), (1, np.nan, 3.0)]:
        try:
            dataset.window_label(*bad)
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass


def test_grid_times_warmup_stride_event():
    t = dataset.grid_times(META, 9.97)
    assert abs(t[0] - FIRST) < 1e-12 and np.allclose(np.diff(t), config.STRIDE_SEC) and t[-1] <= 9.97
    t = dataset.grid_times(META, 6.0, t_event=5.0)
    assert t.max() < 5.0 and abs(t[0] - FIRST) < 1e-12
    assert len(dataset.grid_times(META, FIRST - 0.01)) == 0


def test_positive_decision_crop_rule():
    assert dataset.positive_decision(5.0, 4.9, 0.5) == 4.5                    # smallest delta: always
    assert dataset.positive_decision(5.0, 4.5, 1.0) is None                   # gap 0.5 <= 1.0
    assert dataset.positive_decision(5.0, 3.5, 1.0) == 4.0                    # gap 1.5 > 1.0
    assert dataset.positive_decision(5.0, 3.5, 1.5) is None                   # gap 1.5 is not > 1.5
    assert dataset.positive_decision(5.0, np.nan, 1.0) is None


def _labels_df():
    rows = [("00001", 1, 5.0, 3.0), ("00002", 1, 4.0, 3.8), ("00003", 1, 6.5, 4.0), ("00004", 1, 1.6, 0.2),
            ("00010", 0, np.nan, np.nan), ("00011", 0, np.nan, np.nan)]
    return pd.DataFrame(rows, columns=["video_id", "label", "t_event", "t_alert"])


def test_matched_pool_and_negative_eval_times():
    labels = _labels_df()
    pool = dataset.matched_pool(labels)
    assert np.allclose(pool[0.5], [3.5, 4.5, 6.0])           # 00004 (t_end 1.1) falls inside the warm-up -> excluded
    assert np.allclose(pool[1.0], [4.0, 5.5]) and np.allclose(pool[1.5], [3.5, 5.0])
    neg = rec("00010", 0)
    a = dataset.eval_times(neg, META, 9.97, pool)
    assert [d for d, _ in a] == list(config.EVAL_TTES)
    assert all(any(abs(t - x) < 1e-12 for x in pool[d]) for d, t in a)     # drawn FROM the positive decisions
    assert a == dataset.eval_times(neg, META, 9.97, pool)                     # deterministic per clip
    short = dataset.eval_times(neg, META, 3.6, pool)                          # only decisions that fit the clip
    assert all(t <= 3.6 for _, t in short) and [d for d, _ in short] == [0.5, 1.5]
    draws = {dataset.eval_times(rec(f"{i:05d}", 0), META, 9.97, pool)[0][1] for i in range(100, 160)}
    assert len(draws) == 3                                                     # uses the whole pool


def test_positive_eval_times():
    pool = dataset.matched_pool(_labels_df())
    assert dataset.eval_times(rec(t_event=5.0, t_alert=3.0), META, 6.0, pool) == [(0.5, 4.5), (1.0, 4.0), (1.5, 3.5)]
    assert dataset.eval_times(rec(t_event=4.0, t_alert=3.8), META, 5.0, pool) == [(0.5, 3.5)]
    assert dataset.eval_times(rec(t_event=1.8, t_alert=0.1), META, 2.8, pool) == []     # all inside the warm-up


def test_assemble_meta_columns():
    rows = pd.DataFrame({"track_id": [-1, 3, 7], **{k: 0.0 for k in features.FEATURE_NAMES}})
    out = dataset._assemble(rows, rec(t_event=5.0, t_alert=4.0), 4.5, 1, 0.5, 0.5)
    assert list(out.columns) == META_COLS + features.FEATURE_NAMES
    assert np.allclose(out["w_step"], 1 / 3) and (out["after_alert"] == 1.0).all()
    assert (out["raw_version"] == config.RAW_VERSION).all() and (out["feature_version"] == features.FEATURE_VERSION).all()
    out = dataset._assemble(rows, rec(t_event=5.0, t_alert=4.0), 3.5, 1, 1.5, np.nan)
    assert (out["after_alert"] == 0.0).all()
    out = dataset._assemble(rows, rec("00010", 0), 3.5, 0, np.nan, np.nan)
    assert out["after_alert"].isna().all() and out["t_alert"].isna().all()


def test_table_name_has_both_versions():
    assert dataset.table_name("grid") == f"raw-{config.RAW_VERSION}_feat-{features.FEATURE_VERSION}_grid"


# ------------------------------------------------------------------ end-to-end on synthetic clips
@contextmanager
def sandbox():
    saved = {k: getattr(config, k) for k in ("CACHE_DIR", "TRAIN_CLIPS_CSV", "TRAIN_CLIPS_DIR")}
    root = tempfile.mkdtemp(prefix="m4_")
    try:
        config.CACHE_DIR = os.path.join(root, "cache")
        config.TRAIN_CLIPS_DIR = os.path.join(root, "clips")
        config.TRAIN_CLIPS_CSV = os.path.join(root, "train.csv")
        yield root
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        shutil.rmtree(root, ignore_errors=True)


def _fake_clip(vid, t_end_data):
    import test_m3
    n = int(round(t_end_data * 30))
    b, f = test_m3.make({1: test_m3.approaching, 2: lambda k: (300 + 2 * k, 350, 500 + 2 * k, 500)}, n_frames=n)
    meta = dict(width=1280, height=720, fps=30.0, frame_count=n, start_sec=0.0, end_sec=n / 30, start_frame=0,
                end_frame=n, step=1)
    store.save_raw("train", vid, b, f, meta)


def test_end_to_end_build_and_checker():
    with sandbox():
        lab = _labels_df()
        pd.DataFrame({"id": lab.video_id, "time_of_event": lab.t_event, "time_of_alert": lab.t_alert,
                      "target": lab.label}).to_csv(config.TRAIN_CLIPS_CSV, index=False)
        for vid, te in [("00001", 6.0), ("00002", 5.0), ("00010", 10.0)]:         # others stay "not cached"
            _fake_clip(vid, te)
        grid, gi = dataset.build_grid_table(log=lambda *_: None)
        evalt, ei = dataset.build_eval_table(log=lambda *_: None)
        assert sorted(gi["used"]) == ["00001", "00002", "00010"] and "00003" in gi["missing"]
        assert dataset.check_tables(grid, evalt) == []
        pos = grid[grid.video_id == "00001"]
        assert pos["t_end"].max() < 5.0 and set(pos.loc[pos.t_end >= 3.0, "label"]) == {1}
        assert set(pos.loc[pos.t_end < 3.0, "label"]) == {0}
        assert evalt[evalt.video_id == "00002"]["delta"].unique().tolist() == [0.5]

        # the checker catches broken tables
        def broken(df, fn):
            d = df.copy()
            fn(d)
            return d
        cases = {
            "post-event row": broken(grid, lambda d: d.__setitem__("tte", np.where(d.video_label == 1, -0.1, d["tte"]))),
            "version": broken(grid, lambda d: d.__setitem__("raw_version", "v0")),
            "warm-up": broken(grid, lambda d: d.__setitem__("t_end", np.where(d.index == 0, 0.5, d["t_end"]))),
            "w_step": broken(grid, lambda d: d.__setitem__("w_step", 1.0)),
            "scene row": grid[grid.track_id != -1],
            "columns": grid.drop(columns=[features.FEATURE_NAMES[0]]),
            "label": broken(grid, lambda d: d.__setitem__("label", np.where(d.video_label == 0, 1, d["label"]))),
        }
        for name, df in cases.items():
            assert dataset.check_tables(df, None), f"checker missed: {name}"

        # build_and_save never writes a broken table, and writes good ones under the versioned name
        dataset.build_and_save(log=lambda *_: None)
        assert len(store.load_table(dataset.table_name("grid"))) == len(grid)


SYNTHETIC = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


# ------------------------------------------------------------------ real cache
def run_real():
    q = lambda *_: None
    grid, gi = dataset.build_grid_table(log=q)
    evalt, ei = dataset.build_eval_table(log=q)
    probs = dataset.check_tables(grid, evalt)
    assert not probs, probs
    grid2, _ = dataset.build_grid_table(log=q)
    evalt2, _ = dataset.build_eval_table(log=q)
    pd.testing.assert_frame_equal(grid, grid2)
    pd.testing.assert_frame_equal(evalt, evalt2)

    # a stored row equals features.build_rows at that time (dataset adds labels, never changes features)
    r = grid.iloc[len(grid) // 2]
    b, f, m = store.load_raw("train", r.video_id)
    direct = features.build_rows(b, f, m, r.t_end)
    mine = grid[(grid.video_id == r.video_id) & (grid.t_end == r.t_end)][["track_id"] + features.FEATURE_NAMES]
    pd.testing.assert_frame_equal(mine.reset_index(drop=True), direct, check_dtype=False)

    e = evalt.drop_duplicates(["video_id", "delta"])
    med = e.groupby(["delta", "video_label"])["t_end"].median().unstack()
    print(f"  {len(gi['used'])} clips; grid {len(grid)} rows, eval {len(evalt)} rows; deterministic; "
          f"rows match build_rows")
    print("  median eval decision time (s) by delta, neg vs pos:\n" + med.round(2).to_string())
    assert (abs(med[0] - med[1]) < 1.0).all(), "negative eval times are not matched to the positives"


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
        print("\nreal (cached train clips):")
        try:
            run_real()
        except Exception:
            fails += 1
            print(traceback.format_exc())
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
