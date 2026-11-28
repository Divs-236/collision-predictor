"""
predict.py - test clips -> outputs/submission.csv (ARCHITECTURE.md 8.10, M7).

    python predict.py                    # every test clip; fails if any clip has no raw cache
    python predict.py --ids 00204 00030  # a few clips (writes outputs/submission_partial.csv, not the submission)

Imports config, store, features, dataset (version_tag, first_time) only.

Decision rule (same as the eval table, Section 12): the test clips are already cut at the decision moment, so each clip
is scored ONCE, at its last stored frame; the clip score is the max of predict_proba over all rows at that time (the
scene row + one row per car alive in the window). No smoothing (EMA is display-only in the demo).

Outputs:
  outputs/submission.csv          id, score            (test.csv order, ids as 5-digit strings)
  outputs/test_predictions.parquet  per clip: id, score, t_end, duration, short, n_rows, top_track, scene_score
"""
import argparse
import time

import numpy as np
import pandas as pd

import config
import features
import store
from dataset import first_time, version_tag

SHORT_SEC = 9.5            # clips shorter than this lose part of the history the model saw in training (audit D)


def load_model():
    """-> (model, feature_names). Fails if the model was trained on another feature list than features.py builds."""
    tag = version_tag()
    path = store.model_dir() / f"{tag}_hgb.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"no model {path}: run python train.py first")
    model, names = store.load_model(tag)
    missing = [n for n in names if n not in features.FEATURE_NAMES]
    if missing:
        raise ValueError(f"model {tag} expects features that features.py does not build: {missing}")
    return model, names


def decision_time(frames):
    """Last stored frame time = the decision moment of a test clip."""
    if not len(frames):
        raise ValueError("no stored frames")
    return float(frames["t_sec"].max())


def score_rows(model, names, boxes, frames, meta, t_end):
    """-> features.build_rows(...) at t_end + column `p` (predict_proba of each row). Shared with demo.py."""
    rows = features.build_rows(boxes, frames, meta, float(t_end))
    rows["p"] = model.predict_proba(rows[names])[:, 1]
    return rows


def score_clip(model, names, boxes, frames, meta, t_end=None):
    """
    -> dict(score, t_end, n_rows, top_track, scene_score). t_end defaults to the last stored frame; passing it lets the
    tests score a training clip at an eval-table decision time (parity with train.py).
    """
    t_end = decision_time(frames) if t_end is None else float(t_end)
    rows = score_rows(model, names, boxes, frames, meta, t_end)
    p = rows["p"].to_numpy()
    k = int(np.argmax(p))
    return {"score": float(p[k]), "t_end": t_end, "n_rows": len(rows),
            "top_track": int(rows["track_id"].iloc[k]), "scene_score": float(p[0])}


def predict(split="test", ids=None, log=print):
    """-> per-clip DataFrame (label-file order). Raises if any requested clip has no complete raw cache."""
    model, names = load_model()
    labels = store.load_labels(split)
    if ids:
        ids = [store.norm_id(i) for i in ids]
        unknown = sorted(set(ids) - set(labels["video_id"]))
        if unknown:
            raise ValueError(f"ids not in the {split} labels: {unknown}")
        labels = labels[labels["video_id"].isin(ids)]
    missing = [v for v in labels["video_id"] if not store.has_raw(split, v)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {split} clips have no raw cache (run python build_cache.py "
                                f"{split}): {missing[:10]}")
    out, t0, n = [], time.time(), len(labels)
    for k, vid in enumerate(labels["video_id"], 1):
        boxes, frames, meta = store.load_raw(split, vid)
        r = score_clip(model, names, boxes, frames, meta)
        duration = float(meta["end_sec"])
        out.append({"id": vid, **r, "duration": duration, "short": duration < SHORT_SEC,
                    "before_first": r["t_end"] < first_time(meta)})
        if k % 200 == 0 or k == n:
            log(f"  scored {k}/{n} clips ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(out)
    check(df, labels)
    return df


def check(df, labels):
    """Submission invariants: one finite score in [0, 1] per requested id, same order as the label file."""
    assert list(df["id"]) == list(labels["video_id"]), "ids out of order or missing"
    assert df["id"].is_unique, "duplicate ids"
    s = df["score"].to_numpy()
    assert np.isfinite(s).all() and (s >= 0).all() and (s <= 1).all(), "scores must be finite and in [0, 1]"


def write_submission(df, partial=False):
    path = store.output_path("submission_partial.csv" if partial else "submission.csv")
    df[["id", "score"]].to_csv(path, index=False, float_format="%.6f")
    store.save_table("test_predictions_partial" if partial else "test_predictions", df, where="outputs")
    return path


def report(df, log=print):
    s = df["score"]
    log(f"scores: n={len(s)}  mean {s.mean():.3f}  median {s.median():.3f}  "
        f"p10 {s.quantile(.1):.3f}  p90 {s.quantile(.9):.3f}  > 0.5: {(s > 0.5).mean():.0%}")
    sh = df[df["short"]]
    if len(sh):
        log(f"short clips (< {SHORT_SEC} s): {len(sh)}, mean score {sh['score'].mean():.3f} vs "
            f"{df.loc[~df['short'], 'score'].mean():.3f} for the rest; "
            f"{int(df['before_first'].sum())} decided before a full window + warm-up")
    log(f"top row is the scene row in {(df['top_track'] == -1).mean():.0%} of clips")
    try:                                    # compare with cross-validated decision scores on the training clips
        oof = store.load_table("oof_predictions", where="outputs")
        d = oof.groupby(["video_id", "delta"]).agg(score=("score", "max"), y=("video_label", "first"))
        log(f"OOF decisions for reference: positives median {d.loc[d['y'] == 1, 'score'].median():.3f}, "
            f"negatives median {d.loc[d['y'] == 0, 'score'].median():.3f}")
    except (OSError, KeyError):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", help="score only these test clips (writes a partial file)")
    a = ap.parse_args()
    t0 = time.time()
    df = predict("test", a.ids)
    path = write_submission(df, partial=bool(a.ids))
    report(df)
    print(f"wrote {path} ({len(df)} clips, model {version_tag()}, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
