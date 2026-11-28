"""
audit.py - whole-pipeline audit (developer tool; nothing imports it). Answers "is the data good enough to train on?"
Run it before every long build_cache / training run.

    python audit.py                 # everything (about 5 min on the 40-clip subset)
    python audit.py --skip-tests    # skip re-running the M1-M4 test suites
    python audit.py --sheet         # also write label-alignment contact sheets (outputs/audit/) for a visual check

Sections (each line: PASS / WARN / FAIL + numbers):
  A  test suites M1-M4 (subprocess)
  B  versions, caches and tables are consistent with config / features
  C  labels: CSV integrity, clip rebasing vs the original full-length labels, preprocessing constraints
  D  video files: every train and test clip opens; fps, size, duration
  E  raw cache quality: meta, grid coverage, NaN rates, detection density, track fragmentation, ID switches, jitter,
     class mix, day/night recall
  F  label-video alignment: does whole-frame motion actually spike at t_event? (event-locked average)
  G  causality / parity: features of real clips unchanged when data after t_end is removed; flow-grid look-ahead;
     extraction determinism
  H  tables: invariants, label balance, position leak (D3), univariate signal per feature (D1), NaN / constant /
     duplicate features
  I  train vs test: video properties and decision-time feature distributions
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

import config
import dataset
import features
import store

RESULTS = []
PY = sys.executable
HERE = Path(__file__).resolve().parent


def res(section, status, name, detail=""):
    RESULTS.append((section, status, name, detail))
    print(f"  [{status:4}] {name}" + (f": {detail}" if detail else ""), flush=True)


def head(title):
    print(f"\n=== {title}", flush=True)


def auc(score, y):
    """Mann-Whitney ROC-AUC with ties; NaN if a class is missing. NaN scores are dropped."""
    score, y = np.asarray(score, float), np.asarray(y, int)
    ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(df, col, ycol, group, n=300, seed=0):
    """AUC with a clip-level bootstrap 90% interval (rows of one clip are resampled together)."""
    rng = np.random.RandomState(seed)
    groups = df[group].unique()
    by = {g: d for g, d in df.groupby(group)}
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups))
        d = pd.concat([by[g] for g in pick])
        vals.append(auc(d[col], d[ycol]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return auc(df[col], df[ycol]), (np.percentile(vals, 5) if len(vals) else np.nan), \
        (np.percentile(vals, 95) if len(vals) else np.nan)


# ===================================================================== A
def section_a():
    head("A. test suites (M1-M4)")
    for script, args in [("test_M1.py", ["--real"]), ("test_m2.py", ["--real", "--no-save"]),
                         ("test_m3.py", ["--real"]), ("test_m4.py", ["--real"])]:
        t0 = time.time()
        p = subprocess.run([PY, str(HERE / script), *args], capture_output=True, text=True, cwd=HERE)
        tail = [ln for ln in p.stdout.splitlines() if "passed" in ln or "failed" in ln][-1:] or [""]
        res("A", "PASS" if p.returncode == 0 else "FAIL", script, f"{tail[0].strip()} ({time.time() - t0:.0f}s)")
        if p.returncode:
            print("\n".join(p.stdout.splitlines()[-25:]))


# ===================================================================== B
def section_b():
    head("B. versions, caches, tables")
    res("B", "PASS", "versions", f"RAW_VERSION={config.RAW_VERSION}, FEATURE_VERSION={features.FEATURE_VERSION}, "
                                  f"{len(features.FEATURE_NAMES)} features")
    raw_base = Path(config.CACHE_DIR) / "raw"
    others = sorted(p.name for p in raw_base.iterdir() if p.is_dir() and p.name != config.RAW_VERSION) \
        if raw_base.is_dir() else []
    res("B", "WARN" if others else "PASS", "stale raw caches", f"{others} can be deleted" if others else "none")
    n_tr, n_te = len(store.cached_ids("train")), len(store.cached_ids("test"))
    res("B", "PASS" if n_tr else "FAIL", "current raw cache", f"{n_tr} train, {n_te} test clips")
    fails = store.load_failures()
    res("B", "WARN" if len(fails) else "PASS", "extraction failures logged", f"{len(fails)}")
    for kind in ("grid", "eval"):
        try:
            t = store.load_table(dataset.table_name(kind))
        except Exception as e:
            res("B", "FAIL", f"table {dataset.table_name(kind)}", f"missing ({type(e).__name__}); run dataset.py")
            continue
        cached = set(store.cached_ids("train"))
        in_t = set(t["video_id"].unique())
        stale = list(t.columns) != dataset.META_COLS + features.FEATURE_NAMES
        res("B", "FAIL" if stale else ("WARN" if in_t != cached else "PASS"), f"table {dataset.table_name(kind)}",
            f"{len(t)} rows, {len(in_t)} clips" + ("; columns stale" if stale else "") +
            (f"; cache has {len(cached - in_t)} clips not in the table: rerun dataset.py" if cached - in_t else ""))


# ===================================================================== C
def section_c():
    head("C. labels")
    tr = store.load_labels("train")
    te = store.load_labels("test")
    pos, neg = tr[tr.label == 1], tr[tr.label == 0]
    res("C", "PASS", "train clip labels", f"{len(tr)} clips: {len(pos)} positive, {len(neg)} negative")
    bad = pos[(pos.t_event <= 0) | (pos.t_event > 10) | pos.t_alert.isna() | (pos.t_alert >= pos.t_event)]
    res("C", "FAIL" if len(bad) else "PASS", "positive times inside the clip and alert < event",
        f"{len(bad)} bad: {bad.video_id.tolist()[:5]}" if len(bad) else f"event {pos.t_event.min():.2f}-"
        f"{pos.t_event.max():.2f} s, alert {pos.t_alert.min():.2f}-{pos.t_alert.max():.2f} s")
    off = pos[(pos.t_alert < 3.0 - 1e-6) | (pos.t_alert > 4.0 + 1e-6)]
    res("C", "WARN" if len(off) else "PASS", "preprocessing rule: alert placed 3-4 s into positive clips",
        f"{len(off)} outside" if len(off) else "all inside (note: fixed placement = clip-position risk, see H)")
    res("C", "FAIL" if neg[["t_event", "t_alert"]].notna().any().any() else "PASS", "negatives have no times")
    overlap = set(tr.video_id) & set(te.video_id)
    res("C", "FAIL" if overlap else "PASS", "train/test ids disjoint", f"{len(te)} test ids, overlap {len(overlap)}")
    try:
        orig = pd.read_csv(config.TRAIN_CSV, dtype={"id": str})
        orig["video_id"] = orig["id"].map(store.norm_id)
        m = pos.merge(orig, on="video_id")
        gap_err = np.abs((m.t_event - m.t_alert) - (m.time_of_event - m.time_of_alert)).max()
        start = m.time_of_event - m.t_event
        start_err = np.abs((m.time_of_alert - m.t_alert) - start).max()
        ok = gap_err < 1e-6 and start_err < 1e-6 and (start >= -1e-6).all()
        res("C", "PASS" if ok else "FAIL", "clip times = original times - clip start (all positives)",
            f"max error {max(gap_err, start_err):.1e} s; clip start {start.min():.2f}-{start.max():.2f} s "
            f"into the original video")
        lost = sorted(set(orig.video_id) - set(tr.video_id))
        res("C", "PASS" if len(lost) <= 4 else "WARN", "original videos without a clip", f"{len(lost)}: {lost[:6]}")
        tgt = m.target.astype(int).eq(1).all() and orig.set_index("video_id").loc[neg.video_id, "target"].eq(0).all()
        res("C", "PASS" if tgt else "FAIL", "clip targets equal original targets")
    except FileNotFoundError:
        res("C", "WARN", "original Training/train.csv not found", "rebasing not checked")


# ===================================================================== D
def video_props(split, ids):
    rows = []
    for v in ids:
        cap = cv.VideoCapture(str(store.video_path(split, v)))
        ok = cap.isOpened()
        fps = cap.get(cv.CAP_PROP_FPS) if ok else 0
        n = cap.get(cv.CAP_PROP_FRAME_COUNT) if ok else 0
        w, h = (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))) if ok else (0, 0)
        got, fr = cap.read() if ok else (False, None)
        bright = float(cv.cvtColor(fr, cv.COLOR_BGR2GRAY)[: int(h * 0.6)].mean()) if got else np.nan
        cap.release()
        rows.append(dict(video_id=v, split=split, opens=ok and got, fps=fps, frames=n, width=w, height=h,
                         duration=n / fps if fps > 0 else np.nan, brightness=bright))
    return pd.DataFrame(rows)


def section_d():
    head("D. video files (every train and test clip)")
    t0 = time.time()
    tr = video_props("train", store.load_labels("train").video_id)
    te = video_props("test", store.load_labels("test").video_id)
    for name, d in (("train", tr), ("test", te)):
        broken = d[~d.opens]
        res("D", "FAIL" if len(broken) else "PASS", f"{name}: all clips open and decode",
            f"{len(d)} clips" + (f"; BROKEN: {broken.video_id.tolist()[:8]}" if len(broken) else ""))
        odd = d[(d.width != 1280) | (d.height != 720)]
        res("D", "WARN" if len(odd) else "PASS", f"{name}: 1280x720",
            f"{len(odd)} other sizes {odd[['width', 'height']].drop_duplicates().values.tolist()[:4]}" if len(odd) else "all")
        res("D", "WARN" if ((d.fps < 24) | (d.fps > 31)).any() else "PASS", f"{name}: fps",
            f"{d.fps.min():.2f}-{d.fps.max():.2f} (median {d.fps.median():.2f})")
        short = d[d.duration < 9.5]
        res("D", "WARN" if len(short) else "PASS", f"{name}: duration ~10 s",
            f"{d.duration.min():.2f}-{d.duration.max():.2f} s; {len(short)} under 9.5 s {short.video_id.tolist()[:5]}")
    night_tr, night_te = (tr.brightness < 60).mean(), (te.brightness < 60).mean()
    res("D", "PASS" if abs(night_tr - night_te) < 0.1 else "WARN", "night share (first-frame brightness < 60)",
        f"train {night_tr:.0%}, test {night_te:.0%} ({time.time() - t0:.0f}s)")
    return pd.concat([tr, te], ignore_index=True)


# ===================================================================== E
def id_switches(b, fps):
    """Track ends and, within 0.3 s, a NEW id starts at an overlapping box (IoU > 0.5) -> likely ID switch."""
    first = b.groupby("track_id").head(1).set_index("track_id")
    last = b.groupby("track_id").tail(1).set_index("track_id")
    n = 0
    for tid, e in last.iterrows():
        cand = first[(first.t_sec > e.t_sec) & (first.t_sec <= e.t_sec + 0.3)]
        for _, s in cand.iterrows():
            iw = min(e.x2, s.x2) - max(e.x1, s.x1)
            ih = min(e.y2, s.y2) - max(e.y1, s.y1)
            if iw > 0 and ih > 0:
                inter = iw * ih
                u = (e.x2 - e.x1) * (e.y2 - e.y1) + (s.x2 - s.x1) * (s.y2 - s.y1) - inter
                if inter / u > 0.5:
                    n += 1
                    break
    return n


def section_e(vids):
    head("E. raw cache quality")
    rows = []
    for split in ("train", "test"):
        for v in store.cached_ids(split):
            b, f, m = store.load_raw(split, v)
            fps = m["fps"]
            exp_native = len(range(m["start_frame"], m["end_frame"], m["step"]))
            tl = b.groupby("track_id")["t_sec"].agg(["min", "max", "size"]) if len(b) else pd.DataFrame()
            jit = []
            for _, g in b.groupby("track_id"):
                if len(g) >= 7:
                    lw = np.log((g.x2 - g.x1).to_numpy(float))
                    # 2nd difference: a smooth (even accelerating) size change ~0, frame-to-frame noise does not.
                    # For white noise of std s, |d2| has median ~0.67 * sqrt(6) * s -> divide by 1.65 to get s.
                    jit.append(np.median(np.abs(np.diff(lw, 2))) / 1.65)
            rows.append(dict(
                split=split, video_id=v, n_native=m.get("n_native_frames"), exp_native=exp_native,
                grid_span=f.t_sec.max() - f.t_sec.min(), seg=m["end_sec"] - m["start_sec"],
                lead_nan=int(f.flow_median.isna().sum()), late_nan_box=int((b.flow_median.isna() &
                                                                           (b.frame != m["start_frame"])).sum()),
                n_box=len(b), cars=f.n_cars.mean(), empty_frac=(f.n_cars == 0).mean(), tracks=len(tl),
                med_track_s=float((tl["max"] - tl["min"]).median()) if len(tl) else np.nan,
                short_tracks=float((tl["size"] < config.MIN_TRACK_SAMPLES).mean()) if len(tl) else np.nan,
                switches=id_switches(b, fps) if len(b) else 0,
                jitter=float(np.median(jit)) if jit else np.nan,
                vru=float(b.cls.isin(features.VRU_CLASSES).mean()) if len(b) else np.nan,
                start=m["start_sec"], end=m["end_sec"]))
    q = pd.DataFrame(rows)
    q = q.merge(vids[["video_id", "split", "brightness"]], on=["video_id", "split"], how="left")
    bad = q[q.n_native != q.exp_native]
    res("E", "FAIL" if len(bad) else "PASS", "every processed frame decoded", f"{len(q)} clips" +
        (f"; short: {bad.video_id.tolist()[:5]}" if len(bad) else ""))
    res("E", "PASS" if (q.grid_span >= q.seg - 0.1).all() else "WARN", "flow grid covers the segment",
        f"span/segment min ratio {(q.grid_span / q.seg).min():.3f}")
    res("E", "PASS" if q.lead_nan.between(1, 2).all() else "FAIL", "leading NaN flow rows 1-2", f"{q.lead_nan.unique()}")
    res("E", "PASS" if q.late_nan_box.sum() <= 0.001 * q.n_box.sum() else "WARN", "box flow NaN after frame 0",
        f"{q.late_nan_box.sum()} of {q.n_box.sum()} rows")
    lab = store.load_labels("train").set_index("video_id")
    trq = q[q.split == "train"].copy()
    trq["label"] = trq.video_id.map(lab.label)
    pos = trq[trq.label == 1]
    want = (pos.video_id.map(lab.t_event) + config.POST_EVENT_SEC).clip(upper=10.1)
    res("E", "PASS" if (np.abs(pos.end - want) < 0.15).all() else "FAIL", "positive segments end at event + 1 s",
        f"max offset {np.abs(pos.end - want).max():.3f} s")
    for split in ("train", "test"):
        d = q[q.split == split]
        if not len(d):
            continue
        res("E", "PASS", f"{split}: detection density", f"cars/frame median {d.cars.median():.1f} "
            f"(p10 {d.cars.quantile(.1):.1f}); empty frames {d.empty_frac.mean():.0%}; tracks/clip {d.tracks.median():.0f}")
    trk = q[q.split == "train"]
    res("E", "WARN" if trk.short_tracks.median() > 0.3 else "PASS", "track fragmentation",
        f"median track {trk.med_track_s.median():.2f} s; tracks shorter than MIN_TRACK_SAMPLES: "
        f"{trk.short_tracks.median():.0%} (these give NaN growth features)")
    sw = trk.switches.sum() / max(trk.tracks.sum(), 1)
    res("E", "WARN" if sw > 0.15 else "PASS", "likely ID switches (track ends, overlapping new id within 0.3 s)",
        f"{trk.switches.sum()} over {trk.tracks.sum()} tracks ({sw:.0%})")
    res("E", "WARN" if trk.jitter.median() > 0.05 else "PASS", "box-width jitter",
        f"frame-to-frame width noise ~{100 * trk.jitter.median():.1f}% (median over tracks; width_growth over a 1 s "
        f"window of ~30 samples averages it down to ~{100 * trk.jitter.median() * np.sqrt(12 / 30**3) * 30:.1f}%/s)")
    res("E", "PASS", "vulnerable road users in boxes", f"{trk.vru.mean():.1%} of box rows")
    night = trk[trk.brightness < 60]
    day = trk[trk.brightness >= 60]
    if len(night) and len(day):
        ratio = night.cars.median() / max(day.cars.median(), 1e-6)
        res("E", "WARN" if ratio < 0.5 else "PASS", "night vs day detection",
            f"cars/frame night {night.cars.median():.1f} ({len(night)} clips) vs day {day.cars.median():.1f} "
            f"({len(day)}); empty frames night {night.empty_frac.mean():.0%} vs day {day.empty_frac.mean():.0%}")
    return q


# ===================================================================== F
def section_f(sheet):
    head("F. label-video alignment (does motion change at t_event?)")
    lab = store.load_labels("train").set_index("video_id")
    ids = [v for v in store.cached_ids("train") if lab.loc[v, "label"] == 1]
    curves = []
    for v in ids:
        b, f, m = store.load_raw("train", v)
        te = lab.loc[v, "t_event"]
        f = f.assign(rel=f.t_sec.astype(float) - te)
        base = f[(f.rel > -3) & (f.rel < -1.5)]
        for c in ("flow_max", "flow_std", "flow_median"):
            s = base[c].median()
            f[c + "_n"] = f[c] / s if s and np.isfinite(s) and s > 0 else np.nan
        f["video_id"] = v
        curves.append(f)
    if not curves:
        res("F", "WARN", "no positive clips cached")
        return
    c = pd.concat(curves)
    c["bin"] = (np.floor(c.rel / 0.25) * 0.25).round(2)
    prof = c[(c.rel >= -3) & (c.rel < 1.0)].groupby("bin")[["flow_std_n", "flow_max_n", "flow_median_n"]].median()
    print("  event-locked median of whole-frame flow / its pre-event baseline (t - t_event, s):")
    print("  " + prof.round(2).T.to_string().replace("\n", "\n  "))
    pre = c[(c.rel > -3) & (c.rel < -1.5)]
    peri = c[(c.rel >= -0.5) & (c.rel < 0.5)]
    per_clip = []
    for v in ids:
        a = peri[peri.video_id == v].flow_std_n.max()
        per_clip.append(a)
    per_clip = np.array(per_clip)
    rise = np.nanmedian(per_clip)
    frac = np.mean(per_clip > 1.5)
    res("F", "PASS" if rise > 1.3 and frac >= 0.5 else "WARN", "motion rises around t_event",
        f"peak flow_std in [-0.5, 0.5) s / pre-event baseline: median x{rise:.2f}; {frac:.0%} of {len(ids)} positive "
        f"clips rise > x1.5 (a near-miss can show little change: judge with the contact sheets)")
    if sheet:
        out = Path(config.OUTPUT_DIR) / "audit"
        out.mkdir(parents=True, exist_ok=True)
        for v in ids[:8]:
            te = lab.loc[v, "t_event"]
            cap = cv.VideoCapture(str(store.video_path("train", v)))
            fps = cap.get(cv.CAP_PROP_FPS)
            tiles = []
            for dt in (-1.5, -0.5, 0.0, 0.5):
                cap.set(cv.CAP_PROP_POS_FRAMES, max(0, int(round((te + dt) * fps))))
                ok, fr = cap.read()
                if not ok:
                    fr = np.zeros((720, 1280, 3), np.uint8)
                fr = cv.resize(fr, (480, 270))
                cv.putText(fr, f"{v} t_event{dt:+.1f}s", (8, 24), 0, 0.7, (0, 255, 255), 2)
                tiles.append(fr)
            cap.release()
            cv.imwrite(str(out / f"align_{v}.jpg"), np.hstack(tiles))
        res("F", "PASS", "contact sheets written", f"{out} (frames at t_event -1.5/-0.5/0/+0.5 s)")


# ===================================================================== G
def section_g():
    head("G. causality and parity")
    ids = store.cached_ids("train")[:5]
    worst = 0.0
    n = 0
    for v in ids:
        b, f, m = store.load_raw("train", v)
        for t in np.linspace(2.0, float(f.t_sec.max()) - 0.1, 5):
            full = features.build_rows(b, f, m, t)
            cut = features.build_rows(b[b.t_sec <= t + 1e-4], f[f.t_sec <= t + 1e-4], m, t)
            a, c = full[features.FEATURE_NAMES].to_numpy(), cut[features.FEATURE_NAMES].to_numpy()
            same = np.array_equal(np.isnan(a), np.isnan(c)) and np.allclose(np.nan_to_num(a), np.nan_to_num(c))
            worst = max(worst, 0 if same else 1)
            n += 1
    res("G", "PASS" if worst == 0 else "FAIL", "features ignore data after t_end (real clips)", f"{n} checks on {len(ids)} clips")
    fps = []
    for v in store.cached_ids("train"):
        _, f, m = store.load_raw("train", v)
        fps.append(m["fps"])
    look = 1.0 / min(fps)
    res("G", "WARN", "flow-grid look-ahead (known, rev 3.3)",
        f"a grid flow value at t interpolates the native pair around t: up to {1000 * look:.0f} ms ahead. Harmless "
        f"offline; the live demo must use the same grid (it cannot interpolate ahead) or accept a 1-frame lag")
    try:
        from ultralytics import YOLO
        import extract
        v = ids[0]
        lab = store.load_labels("train").set_index("video_id")
        b0, f0, m0 = store.load_raw("train", v)
        model = YOLO(str(config.MODEL), task="detect")
        b, f, m = extract.process_vid(v, store.video_path("train", v), lab.loc[v, "t_event"],
                                      np.random.RandomState(config.SEED), model, "auto")
        b = b.sort_values(["t_sec", "track_id"], kind="stable").reset_index(drop=True)
        geo = ["x1", "y1", "x2", "y2", "flow_median", "best_iou"]
        same = len(b) == len(b0) and np.allclose(b[geo].to_numpy(np.float32), b0[geo].to_numpy(), equal_nan=True) \
            and np.allclose(f["flow_median"].to_numpy(np.float32), f0["flow_median"].to_numpy(), equal_nan=True)
        res("G", "PASS" if same else "FAIL", "extraction is deterministic", f"re-extracted {v}: identical to cache"
            if same else f"{v} differs from cache")
    except Exception as e:
        res("G", "WARN", "extraction determinism not checked", f"{type(e).__name__}: {e}")


# ===================================================================== H
def section_h():
    head("H. training / eval tables")
    try:
        grid = store.load_table(dataset.table_name("grid"))
        evalt = store.load_table(dataset.table_name("eval"))
    except Exception:
        res("H", "FAIL", "tables missing", "run dataset.py")
        return None, None
    probs = dataset.check_tables(grid, evalt)
    res("H", "FAIL" if probs else "PASS", "dataset invariants", "; ".join(probs) if probs else "all hold")
    steps = grid.drop_duplicates(["video_id", "t_end"])
    p1 = (steps.label == 1).mean()
    res("H", "PASS" if 0.05 < p1 < 0.5 else "WARN", "grid label balance",
        f"{len(steps)} steps, {p1:.0%} label 1; {(steps[steps.video_label == 1].label == 0).sum()} early steps of "
        f"positive clips are label 0")
    per = steps.groupby("video_id").size()
    res("H", "PASS", "steps per clip", f"median {per.median():.0f} (min {per.min()}, max {per.max()}); positives "
        f"contribute {steps[steps.video_label == 1].groupby('video_id').size().median():.0f}")

    # D3: position leak
    a_grid, lo, hi = boot_auc(steps, "t_end", "label", "video_id")
    strength = abs(a_grid - 0.5) + 0.5
    res("H", "WARN" if strength > 0.65 else "PASS", "D3 position leak, TRAINING grid (t_end alone predicts label)",
        f"AUC {a_grid:.2f} (90% CI {lo:.2f}-{hi:.2f}; < 0.5 = label-1 steps sit EARLIER in the clip). The model can "
        f"learn position-correlated cues from the grid even though t_end is not a feature")
    dec = evalt.drop_duplicates(["video_id", "delta"])
    a_eval = auc(dec.t_end, dec.label)
    res("H", "PASS" if abs(a_eval - 0.5) < 0.15 else "WARN", "D3 position leak, EVAL table (matched sampling)",
        f"AUC {a_eval:.2f} (0.5 = no leak)")
    # position proxies among the features themselves: do any features track t_end on negative clips?
    neg = steps[steps.video_label == 0]
    proxies = []
    for c in features.SCENE_KEYS:
        r = neg[[c, "t_end"]].dropna().corr().iloc[0, 1] if neg[c].notna().sum() > 10 else np.nan
        if np.isfinite(r) and abs(r) > 0.3:
            proxies.append(f"{c} r={r:+.2f}")
    res("H", "WARN" if proxies else "PASS", "scene features correlated with time-in-clip on NEGATIVE clips",
        ", ".join(proxies) if proxies else "none |r| > 0.3")

    # D1: univariate signal (step level: scene value / max over vehicles)
    agg = {c: "first" for c in features.SCENE_KEYS}
    agg.update({c: "max" for c in features.TRACK_KEYS})
    agg.update({"label": "first", "video_label": "first"})
    st = grid.groupby(["video_id", "t_end"]).agg(agg).reset_index()
    rows = []
    for c in features.FEATURE_NAMES:
        a, lo, hi = boot_auc(st, c, "label", "video_id", n=200)
        rows.append((c, a, lo, hi, st[c].isna().mean()))
    d1 = pd.DataFrame(rows, columns=["feature", "auc", "lo", "hi", "nan"]).assign(
        strength=lambda d: (d.auc - 0.5).abs()).sort_values("strength", ascending=False)
    print("  D1: univariate AUC per feature on grid steps (vehicle features: max over cars; 90% clip-bootstrap CI)")
    print("  " + d1.head(12).round(2).to_string(index=False).replace("\n", "\n  "))
    clear = d1[(d1.lo > 0.5) | (d1.hi < 0.5)]
    res("H", "PASS" if len(clear) else "WARN", "features with a signal whose CI excludes 0.5",
        f"{len(clear)} of {len(d1)}: {clear.feature.tolist()[:8]}" if len(clear) else
        "none on this subset (too few clips to tell; NOT evidence of no signal)")

    # NaN / constant / duplicates
    veh = grid[grid.track_id != -1]
    nan = pd.concat([grid[features.SCENE_KEYS].isna().mean(), veh[features.TRACK_KEYS].isna().mean()])
    hi_nan = nan[nan > 0.5]
    res("H", "WARN" if len(hi_nan) else "PASS", "features NaN > 50%", ", ".join(f"{k} {v:.0%}" for k, v in hi_nan.items())
        if len(hi_nan) else "none")
    const = [c for c in features.FEATURE_NAMES if grid[c].nunique(dropna=True) <= 1]
    res("H", "WARN" if const else "PASS", "constant features", f"{const}" if const else "none")
    cm = veh[features.FEATURE_NAMES].corr().abs()
    dup = [(a, b, cm.loc[a, b]) for i, a in enumerate(cm.columns) for b in cm.columns[i + 1:] if cm.loc[a, b] > 0.97]
    res("H", "WARN" if dup else "PASS", "near-duplicate features (|r| > 0.97)",
        ", ".join(f"{a}~{b} {r:.2f}" for a, b, r in dup) if dup else "none")
    big = (np.abs(grid[features.FEATURE_NAMES]) > 1e3).sum()
    res("H", "WARN" if big.any() else "PASS", "extreme feature values (|x| > 1000)",
        f"{big[big > 0].to_dict()}" if big.any() else "none")
    return grid, evalt


# ===================================================================== I
def section_i(vids, q, evalt):
    head("I. train vs test")
    tr, te = vids[vids.split == "train"], vids[vids.split == "test"]
    res("I", "PASS" if abs(tr.fps.median() - te.fps.median()) < 1 else "WARN", "fps",
        f"train median {tr.fps.median():.2f}, test {te.fps.median():.2f}")
    res("I", "PASS" if abs(tr.brightness.median() - te.brightness.median()) < 15 else "WARN", "brightness",
        f"train median {tr.brightness.median():.0f}, test {te.brightness.median():.0f}")
    tq, eq = q[q.split == "train"], q[q.split == "test"]
    if len(eq):
        res("I", "PASS", "detection density", f"cars/frame train {tq.cars.median():.1f} vs test {eq.cars.median():.1f}; "
            f"empty frames {tq.empty_frac.mean():.0%} vs {eq.empty_frac.mean():.0%}")
    ids = store.cached_ids("test")
    if not ids or evalt is None:
        res("I", "WARN", "no cached test clips", "run build_cache.py test --limit 30")
        return
    rows = []
    for v in ids:
        b, f, m = store.load_raw("test", v)
        r = features.build_rows(b, f, m, float(f.t_sec.max()))         # predict.py's decision point = last frame
        rows.append(r)
    test_rows = pd.concat(rows)
    shifts = []
    from scipy.stats import ks_2samp
    for c in features.FEATURE_NAMES:
        x = evalt.loc[evalt.track_id == -1, c] if c in features.SCENE_KEYS else evalt.loc[evalt.track_id != -1, c]
        y = test_rows.loc[test_rows.track_id == -1, c] if c in features.SCENE_KEYS else test_rows.loc[test_rows.track_id != -1, c]
        x, y = x.dropna(), y.dropna()
        if len(x) > 5 and len(y) > 5:
            shifts.append((c, ks_2samp(x, y).statistic, x.median(), y.median()))
    s = pd.DataFrame(shifts, columns=["feature", "ks", "train_eval_median", "test_median"]).sort_values("ks", ascending=False)
    print(f"  decision-time feature distributions: train eval rows vs {len(ids)} test clips (KS statistic; top 8)")
    print("  " + s.head(8).round(3).to_string(index=False).replace("\n", "\n  "))
    big = s[s.ks > 0.4]
    res("I", "WARN" if len(big) else "PASS", "large train/test feature shifts (KS > 0.4)",
        f"{big.feature.tolist()}" if len(big) else "none (note: test mixes positives and negatives, ~50/50)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--sheet", action="store_true", help="write label-alignment contact sheets to outputs/audit/")
    a = ap.parse_args()
    t0 = time.time()
    if not a.skip_tests:
        section_a()
    section_b()
    section_c()
    vids = section_d()
    q = section_e(vids)
    section_f(a.sheet)
    section_g()
    grid, evalt = section_h()
    section_i(vids, q, evalt)
    r = pd.DataFrame(RESULTS, columns=["section", "status", "check", "detail"])
    print(f"\n=== SUMMARY ({time.time() - t0:.0f}s): " + ", ".join(f"{k} {v}" for k, v in r.status.value_counts().items()))
    for _, x in r[r.status != "PASS"].iterrows():
        print(f"  [{x.status}] {x.section}: {x.check}: {x.detail}")
    sys.exit(1 if (r.status == "FAIL").any() else 0)


if __name__ == "__main__":
    main()
