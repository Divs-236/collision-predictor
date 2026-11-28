"""
test_m7.py - M7 acceptance for predict.py (ARCHITECTURE.md 8.10).

    python test_m7.py           # synthetic: score = max over rows at the LAST frame, causality, submission order and id
                                #   format, missing-cache and feature-mismatch failures (temp cache, stub model)
    python test_m7.py --real    # + parity: predict.score_clip at an eval decision time reproduces the final model's
                                #   score on the stored eval rows; outputs/submission.csv covers test.csv exactly
"""
import argparse
import os
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config
import features
import predict
import store
import test_m3
from dataset import table_name, version_tag


class StubModel:
    """Deterministic stand-in for the classifier: a squashed sum of the (NaN-filled) features."""

    def predict_proba(self, X):
        v = np.nan_to_num(np.asarray(X, float)).sum(axis=1)
        p = 1 / (1 + np.exp(-np.tanh(v / 50)))
        return np.column_stack([1 - p, p])


class RampModel:
    """Scores rows 0.1, 0.2, ... in order: the max is always the last row."""

    def predict_proba(self, X):
        p = np.linspace(0.1, 0.9, len(X))
        return np.column_stack([1 - p, p])


@contextmanager
def sandbox():
    saved = {k: getattr(config, k) for k in ("CACHE_DIR", "OUTPUT_DIR", "TEST_CSV", "TEST_DIR")}
    root = tempfile.mkdtemp(prefix="m7_")
    try:
        config.CACHE_DIR = os.path.join(root, "cache")
        config.OUTPUT_DIR = os.path.join(root, "out")
        config.TEST_DIR = os.path.join(root, "test")
        config.TEST_CSV = os.path.join(root, "test.csv")
        yield root
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        shutil.rmtree(root, ignore_errors=True)


def clip(n=240, shift=0):
    b, f = test_m3.make({1: test_m3.approaching, 2: lambda k: (300 + 2 * k + shift, 350, 500 + 2 * k + shift, 500)},
                        n_frames=n)
    meta = dict(width=1280, height=720, fps=30.0, frame_count=n, start_sec=0.0, end_sec=n / 30, start_frame=0,
                end_frame=n, step=1)
    return b, f, meta


def put_test_clips(ids, lengths):
    pd.DataFrame({"id": ids}).to_csv(config.TEST_CSV, index=False)
    for i, (vid, n) in enumerate(zip(ids, lengths)):
        b, f, meta = clip(n, shift=10 * i)
        store.save_raw("test", vid, b, f, meta)


def put_model(model, names=None):
    store.save_model(model, names or features.FEATURE_NAMES, {}, {}, version_tag())


# ------------------------------------------------------------------ synthetic
def test_score_is_max_at_last_frame():
    b, f, meta = clip(240)
    r = predict.score_clip(RampModel(), features.FEATURE_NAMES, b, f, meta)
    rows = features.build_rows(b, f, meta, float(f["t_sec"].max()))
    assert abs(r["t_end"] - 239 / 30) < 1e-6                        # last stored frame, not meta end_sec
    assert r["n_rows"] == len(rows) and r["n_rows"] >= 2            # scene row + cars
    assert abs(r["score"] - 0.9) < 1e-12 and abs(r["scene_score"] - 0.1) < 1e-12
    assert r["top_track"] == int(rows["track_id"].iloc[-1])


def test_causal():
    """Scoring the full clip at time t == scoring a clip that ends at t (no data after the decision is used)."""
    b, f, meta = clip(240)
    cut = 180
    t = float(f["t_sec"].iloc[cut - 1])
    full = predict.score_clip(StubModel(), features.FEATURE_NAMES, b, f, meta, t_end=t)
    bs, fs, ms = clip(cut)
    short = predict.score_clip(StubModel(), features.FEATURE_NAMES, bs, fs, ms)
    assert abs(full["score"] - short["score"]) < 1e-12 and full["top_track"] == short["top_track"]


def test_submission_order_ids_and_flags():
    with sandbox():
        ids = ["00042", "00007", "01300"]                          # not sorted: output must keep test.csv order
        put_test_clips(ids, [300, 240, 150])                       # 150 frames = 5 s: short clip
        put_model(StubModel())
        df = predict.predict("test")
        path = predict.write_submission(df)
        sub = pd.read_csv(path, dtype={"id": str})
        assert list(sub.columns) == ["id", "score"] and list(sub["id"]) == ids
        assert sub["score"].between(0, 1).all() and sub["score"].notna().all()
        assert list(df["short"]) == [False, True, True]
        assert bool(df["before_first"].iloc[2]) is False           # 5 s still holds window + warm-up
        assert store.load_table("test_predictions", where="outputs")["id"].tolist() == ids
        part = predict.predict("test", ids=["7"])                  # ids are normalised like everywhere else
        assert part["id"].tolist() == ["00007"]


def test_missing_cache_fails():
    with sandbox():
        put_test_clips(["00001", "00002"], [240, 240])
        pd.DataFrame({"id": ["00001", "00002", "00003"]}).to_csv(config.TEST_CSV, index=False)
        put_model(StubModel())
        try:
            predict.predict("test")
            raise AssertionError("missing clip accepted")
        except FileNotFoundError as e:
            assert "00003" in str(e)


def test_model_checks():
    with sandbox():
        put_test_clips(["00001"], [240])
        try:
            predict.load_model()
            raise AssertionError("missing model accepted")
        except FileNotFoundError:
            pass
        put_model(StubModel(), features.FEATURE_NAMES + ["not_a_feature"])
        try:
            predict.load_model()
            raise AssertionError("unknown feature accepted")
        except ValueError as e:
            assert "not_a_feature" in str(e)


SYNTHETIC = [test_score_is_max_at_last_frame, test_causal, test_submission_order_ids_and_flags,
             test_missing_cache_fails, test_model_checks]


# ------------------------------------------------------------------ real
def run_real(n_parity=25):
    model, names = predict.load_model()
    evalt = store.load_table(table_name("eval"))
    dec = evalt.groupby(["video_id", "delta"], sort=False).size().reset_index()[["video_id", "delta"]]
    pick = dec.sample(n_parity, random_state=config.SEED)
    worst = 0.0
    for r in pick.itertuples(index=False):
        rows = evalt[(evalt["video_id"] == r.video_id) & (evalt["delta"] == r.delta)]
        want = float(model.predict_proba(rows[names])[:, 1].max())
        b, f, meta = store.load_raw("train", r.video_id)
        got = predict.score_clip(model, names, b, f, meta, t_end=float(rows["t_end"].iloc[0]))
        assert got["n_rows"] == len(rows), f"{r.video_id}: {got['n_rows']} rows vs {len(rows)} in the eval table"
        worst = max(worst, abs(got["score"] - want))
    assert worst < 1e-9, f"parity broken: max |diff| {worst:.2e}"
    print(f"  PASS parity: {n_parity} eval decisions re-scored through predict.score_clip, max |diff| {worst:.1e}")

    sub_path = store.output_path("submission.csv")
    if not sub_path.is_file():
        print("  SKIP submission checks: run python predict.py first")
        return
    sub = pd.read_csv(sub_path, dtype={"id": str})
    labels = store.load_labels("test")
    assert list(sub["id"]) == list(labels["video_id"]), "submission ids differ from test.csv (order or content)"
    assert sub["score"].notna().all() and sub["score"].between(0, 1).all()
    print(f"  PASS submission: {len(sub)} rows, ids == test.csv, scores in [0, 1] "
          f"(mean {sub['score'].mean():.3f}, {sub['score'].nunique()} distinct)")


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
        print("\nreal outputs:")
        try:
            run_real()
        except Exception:
            fails += 1
            print(traceback.format_exc())
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
