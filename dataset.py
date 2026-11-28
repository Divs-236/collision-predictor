"""
dataset.py - builds the training grid and the Nexar-style evaluation table from the raw cache (ARCHITECTURE.md 3, 8.7).

Knows labels and times; does NOT know feature names (every column not in META_COLS is a feature, whatever
features.py produces). Imports config, store, features only. Reads the "train" split (10 s clips, clip-relative times).

    python dataset.py                       # grid + eval for every cached train clip
    python dataset.py --ids 00082 00461     # only these clips
    python dataset.py --only eval           # rebuild just one table

Tables are saved as table_name("grid") / table_name("eval") = "raw-{RAW_VERSION}_feat-{FEATURE_VERSION}_{kind}"
(cache/features), and every row carries both versions, so a table built from other raw data can never be loaded
silently. Clips without a complete raw cache are skipped and reported, so this works on a partial cache.

Sample times (rev 3.8):
  grid : start + WINDOW + WARMUP_SEC, then every STRIDE_SEC up to the last stored frame; positives stop before t_event
  eval : positives at t_event - delta (Nexar crop rule); negatives at times drawn from the SAME distribution as the
         positive decisions for that delta (matched sampling: removes the clip-position leak from the metric)
"""
import argparse
import time
import zlib

import numpy as np
import pandas as pd

import config
import features
import store

META_COLS = ["video_id", "t_end", "track_id", "label", "tte", "video_label", "delta",
             "t_alert", "after_alert", "w_step", "raw_version", "feature_version"]
# t_end       : decision time, seconds from the start of the clip (= position in clip; used by diagnostic D3 only)
# tte         : t_event - t_end (NaN for negatives)
# t_alert     : clip-relative alert time (NaN for negatives); after_alert = 1.0 if t_end >= t_alert (positives only)
#               -> lets train.py try the "label from the alert" rule (L1) without rebuilding the tables
# w_step      : 1 / (rows at this time step): weights every (video, t_end[, delta]) step equally, however many cars

_EPS = 1e-9
_EVAL_NEG_SALT = 7          # separates the eval-negative random stream from any other use of SEED


def version_tag():
    """'raw-{RAW_VERSION}_feat-{FEATURE_VERSION}': names the tables and the model (design principle 10)."""
    return f"raw-{config.RAW_VERSION}_feat-{features.FEATURE_VERSION}"


def table_name(kind):
    """'grid' / 'eval' -> stored table name, tagged with BOTH versions."""
    if kind not in ("grid", "eval"):
        raise ValueError(f"kind must be 'grid' or 'eval', got {kind!r}")
    return f"{version_tag()}_{kind}"


# ------------------------------------------------------------------ labels (Section 3.2)
def window_label(video_label, t_event, t_end):
    """
    -> (label, tte), or None when the sample must be DISCARDED (post-event aftermath).
    negative video                 : (0, NaN)
    positive, t_end >= t_event     : None
    positive, tte <= HORIZON       : (1, tte)
    positive otherwise             : (0, tte)       # early part of the clip = normal driving
    """
    if pd.isna(video_label):
        raise ValueError("window_label needs a video label (is this the test split?)")
    if video_label == 0:
        return 0, np.nan
    if pd.isna(t_event):
        raise ValueError("positive video without time_of_event")
    if t_end >= t_event - _EPS:
        return None
    tte = float(t_event - t_end)
    return (1 if tte <= config.LABEL_HORIZON_SEC + _EPS else 0), tte


# ------------------------------------------------------------------ sample times
def first_time(meta):
    """Earliest decision time of a clip: a full window after the warm-up."""
    return float(meta["start_sec"]) + config.WINDOW + config.WARMUP_SEC


def grid_times(meta, t_last, t_event=np.nan):
    """first_time, +STRIDE, ... up to the last stored frame; strictly before t_event."""
    first = first_time(meta)
    if not (t_last >= first - _EPS):
        return np.empty(0)
    n = int(np.floor((t_last - first) / config.STRIDE_SEC + _EPS)) + 1
    t = first + config.STRIDE_SEC * np.arange(n)
    if pd.notna(t_event):
        t = t[t < t_event - _EPS]
    return t


def _video_rng(video_id, salt):
    try:
        key = int(video_id)
    except ValueError:
        key = zlib.crc32(video_id.encode())
    return np.random.RandomState([config.SEED, key % (2 ** 32), salt])


def positive_decision(t_event, t_alert, delta):
    """Nexar crop rule: a positive is cut at t_event - delta; deltas above the smallest need t_event - t_alert > delta."""
    if delta > min(config.EVAL_TTES) and (pd.isna(t_alert) or not (t_event - t_alert > delta + _EPS)):
        return None
    return float(t_event - delta)


def matched_pool(labels):
    """
    delta -> sorted array of positive decision times (t_event - delta) over ALL positive train labels, used to draw the
    negatives' decision times from the same distribution. Built from the label file, not from the cached subset, so a
    negative's eval time never depends on which other clips happen to be cached.
    """
    pos = labels[labels["label"] == 1]
    first = config.WINDOW + config.WARMUP_SEC              # training clips start at 0 (Section 2.1)
    pool = {}
    for delta in config.EVAL_TTES:
        t = [positive_decision(r.t_event, r.t_alert, delta) for r in pos.itertuples(index=False)]
        t = np.array(sorted(x for x in t if x is not None and x >= first - _EPS))
        if not len(t):
            raise ValueError(f"no positive decisions for delta={delta}: cannot match the negatives")
        pool[delta] = t
    return pool


def eval_times(rec, meta, t_last, pool):
    """-> [(delta, t_end), ...]: Nexar decision points (Section 8.7, rev 3.8 matched negatives)."""
    first = first_time(meta)
    out = []
    if rec.label == 1:
        for delta in config.EVAL_TTES:
            t_end = positive_decision(rec.t_event, rec.t_alert, delta)
            if t_end is None or t_end < first - _EPS or t_end > t_last + _EPS:
                continue
            out.append((delta, t_end))
    else:
        if t_last < first - _EPS:
            return out
        rng = _video_rng(rec.video_id, _EVAL_NEG_SALT)
        for delta in config.EVAL_TTES:
            cand = pool[delta][(pool[delta] >= first - _EPS) & (pool[delta] <= t_last + _EPS)]
            if len(cand):                                  # matched: a positive decision time that fits this clip
                out.append((delta, float(cand[rng.randint(len(cand))])))
    return out


# ------------------------------------------------------------------ row assembly
def _assemble(rows, rec, t_end, label, tte, delta):
    rows = rows.copy()
    rows["video_id"] = rec.video_id
    rows["t_end"] = float(t_end)
    rows["label"] = int(label)
    rows["tte"] = float(tte)
    rows["video_label"] = int(rec.label)
    rows["delta"] = float(delta)
    rows["t_alert"] = float(rec.t_alert) if rec.label == 1 else np.nan
    rows["after_alert"] = (float(t_end >= rec.t_alert - _EPS) if rec.label == 1 and pd.notna(rec.t_alert)
                           else np.nan)
    rows["w_step"] = 1.0 / len(rows)
    rows["raw_version"] = str(config.RAW_VERSION)
    rows["feature_version"] = str(features.FEATURE_VERSION)
    feat = [c for c in rows.columns if c not in META_COLS]       # schema-driven: no feature names here
    return rows[META_COLS + feat]


def _labels(split, ids):
    labels = store.load_labels(split)
    if labels["label"].isna().any():
        raise ValueError(f"{split}: videos without labels - dataset tables are built from the labelled train split")
    if ids:
        ids = [store.norm_id(i) for i in ids]
        labels = labels[labels["video_id"].isin(ids)]
    return labels


def _empty_table():
    return pd.DataFrame(columns=META_COLS + features.FEATURE_NAMES)


def _progress(log, k, n, t0, what):
    """One line per 10% of the clips (only clips that are actually built count)."""
    if n >= 50 and k % max(1, n // 10) == 0:
        log(f"  {what}: {k}/{n} clips built ({time.time() - t0:.0f}s)")


def _build(kind, split, ids, log):
    all_labels = store.load_labels(split)
    labels = _labels(split, ids)
    pool = matched_pool(all_labels) if kind == "eval" else None
    info = {"used": [], "missing": [], "empty": []}
    cached = [r for r in labels.itertuples(index=False) if store.has_raw(split, r.video_id)]
    info["missing"] = sorted(set(labels["video_id"]) - {r.video_id for r in cached})
    parts, t0, n = [], time.time(), len(cached)
    for k, rec in enumerate(cached, 1):
        _progress(log, k, n, t0, kind)
        boxes, frames, meta = store.load_raw(split, rec.video_id)
        t_last = float(frames["t_sec"].max()) if len(frames) else np.nan
        if kind == "grid":
            times = [(np.nan, t) for t in grid_times(meta, t_last, rec.t_event if rec.label == 1 else np.nan)]
        else:
            times = eval_times(rec, meta, t_last, pool)
        got = 0
        for delta, t_end in times:
            wl = window_label(rec.label, rec.t_event, t_end)
            if wl is None:                                       # post-event: discard
                continue
            label, tte = wl
            parts.append(_assemble(features.build_rows(boxes, frames, meta, float(t_end)),
                                   rec, t_end, label, tte, delta))
            got += 1
        info["used" if got else "empty"].append(rec.video_id)
    table = pd.concat(parts, ignore_index=True) if parts else _empty_table()
    return table, info


def build_grid_table(split="train", ids=None, log=print):
    """Sliding-window training rows. -> (DataFrame, info)."""
    return _build("grid", split, ids, log)


def build_eval_table(split="train", ids=None, log=print):
    """Rows at the Nexar decision times (t_event - delta; matched random times for negatives). -> (DataFrame, info)."""
    return _build("eval", split, ids, log)


# ------------------------------------------------------------------ invariants (milestone M4 acceptance)
def check_tables(grid=None, evalt=None):
    """-> list of problems (empty = all good). Pure function of the tables."""
    problems = []
    horizon = config.LABEL_HORIZON_SEC
    first = config.WINDOW + config.WARMUP_SEC

    for name, df in (("grid", grid), ("eval", evalt)):
        if df is None or not len(df):
            continue
        if list(df.columns) != META_COLS + features.FEATURE_NAMES:
            problems.append(f"{name}: columns must be META_COLS + features.FEATURE_NAMES (stale table?)")
            continue
        if not (df["raw_version"] == str(config.RAW_VERSION)).all() or \
                not (df["feature_version"] == str(features.FEATURE_VERSION)).all():
            problems.append(f"{name}: rows built from other RAW/FEATURE versions")
        pos = df[df["video_label"] == 1]
        neg = df[df["video_label"] == 0]
        if (pos["tte"] <= 0).any() or pos["tte"].isna().any():
            problems.append(f"{name}: positive rows with tte <= 0 or NaN (post-event rows leaked in)")
        if (pos["label"] != (pos["tte"] <= horizon + _EPS).astype(int)).any():
            problems.append(f"{name}: positive labels disagree with tte <= LABEL_HORIZON_SEC")
        if (neg["label"] != 0).any() or neg["tte"].notna().any() or neg["t_alert"].notna().any() \
                or neg["after_alert"].notna().any():
            problems.append(f"{name}: negative clips must have label 0 and NaN tte / t_alert / after_alert")
        ok_alert = pos["t_alert"].notna()
        want = (pos.loc[ok_alert, "t_end"] >= pos.loc[ok_alert, "t_alert"] - _EPS).astype(float)
        if (pos.loc[ok_alert, "after_alert"] != want).any():
            problems.append(f"{name}: after_alert disagrees with t_end >= t_alert")
        if (df["t_end"] < first - 1e-6).any():
            problems.append(f"{name}: decision times inside the warm-up (t_end < WINDOW + WARMUP_SEC)")
        keys = ["video_id", "t_end"] + (["delta"] if name == "eval" else [])
        per_key = df.groupby(keys, dropna=False).size()
        scene = df[df["track_id"] == -1].groupby(keys, dropna=False).size().reindex(per_key.index).fillna(0)
        if (scene != 1).any():
            problems.append(f"{name}: every (clip, time) must have exactly one scene row (track_id = -1)")
        if (df.groupby(keys, dropna=False)["track_id"].apply(lambda s: s.duplicated().any())).any():
            problems.append(f"{name}: duplicate track rows at one time step")
        if not np.allclose(df.groupby(keys, dropna=False)["w_step"].sum(), 1.0):
            problems.append(f"{name}: w_step must sum to 1 per time step")
        feat = df[features.FEATURE_NAMES].to_numpy(float)
        if np.isinf(feat).any():
            problems.append(f"{name}: infinite feature values")

    if grid is not None and len(grid) and grid["delta"].notna().any():
        problems.append("grid: delta must be NaN")
    if evalt is not None and len(evalt):
        if not evalt["delta"].isin(config.EVAL_TTES).all():
            problems.append("eval: delta outside EVAL_TTES")
        if (evalt.groupby(["video_id", "delta"])["t_end"].nunique() != 1).any():
            problems.append("eval: more than one t_end for a (clip, delta)")
        if (evalt.loc[evalt["video_label"] == 1, "label"] != 1).any():
            problems.append("eval: positive decisions must be labelled 1 (delta <= LABEL_HORIZON_SEC)")
    return problems


def report(grid, evalt, g_info, e_info, log=print):
    def steps(df, keys):
        return df.drop_duplicates(keys) if len(df) else df
    g = steps(grid, ["video_id", "t_end"])
    log(f"\ngrid : {len(grid)} rows over {len(g)} time steps from {len(g_info['used'])} clips; "
        f"label 1: {int((g['label'] == 1).sum())} steps, label 0: {int((g['label'] == 0).sum())} "
        f"(of which {int(((g['label'] == 0) & (g['video_label'] == 1)).sum())} early steps of positive clips)")
    if len(g):
        p1 = g[g["label"] == 1]
        log(f"       label-1 steps before the alert: {int((p1['after_alert'] == 0).sum())} "
            f"({(p1['after_alert'] == 0).mean():.0%}); vehicle rows per step: median "
            f"{grid.groupby(['video_id', 't_end']).size().median() - 1:.0f}, max {grid.groupby(['video_id', 't_end']).size().max() - 1}")
    e = steps(evalt, ["video_id", "delta"])
    log(f"eval : {len(evalt)} rows over {len(e)} (clip, delta) decisions")
    if len(e):
        by = e.groupby(["delta", "video_label"]).agg(n=("t_end", "size"), t_med=("t_end", "median")).unstack()
        by.columns = [f"{a}_{'pos' if b == 1 else 'neg'}" for a, b in by.columns]
        log("eval decisions per delta (n, median decision time in clip - matched sampling keeps these close):\n"
            + by.round(2).to_string())
    for name, info in (("grid", g_info), ("eval", e_info)):
        if info["empty"]:
            log(f"{name}: no usable samples for {info['empty']}")
    if g_info["missing"]:
        log(f"not cached (skipped): {len(g_info['missing'])} clips, e.g. {g_info['missing'][:5]}")


def build_and_save(ids=None, only=None, log=print):
    grid = evalt = None
    g_info = e_info = {"used": [], "missing": [], "empty": []}
    if only in (None, "grid"):
        grid, g_info = build_grid_table("train", ids, log)
    if only in (None, "eval"):
        evalt, e_info = build_eval_table("train", ids, log)
    problems = check_tables(grid, evalt)
    if not problems:                                   # never save a table that breaks an invariant
        if grid is not None:
            store.save_table(table_name("grid"), grid)
        if evalt is not None:
            store.save_table(table_name("eval"), evalt)
    return grid, evalt, g_info, e_info, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", help="only these clip ids")
    ap.add_argument("--only", choices=["grid", "eval"])
    a = ap.parse_args()
    t0 = time.time()
    grid, evalt, g_info, e_info, problems = build_and_save(a.ids, a.only)
    report(grid if grid is not None else _empty_table(), evalt if evalt is not None else _empty_table(),
           g_info, e_info)
    if problems:
        print("\nPROBLEMS (nothing saved):")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print(f"\nall invariants hold ({time.time() - t0:.0f}s). Saved {table_name('grid')} / {table_name('eval')}")


if __name__ == "__main__":
    main()
