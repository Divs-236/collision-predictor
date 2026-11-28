"""
inspect_raw.py - developer tool (ARCHITECTURE.md Section 8.12): overlay STORED raw values on the video, to confirm that
what is stored matches what is seen. Reads only through store.load_raw / store.video_path (never signals/extract).
Nothing imports this file.

    python inspect_raw.py train 00000                       # play in a window (space = pause, q = quit)
    python inspect_raw.py train 00000 --save 00000_raw.mp4 --no-display
    python inspect_raw.py train 00000 --start 3 --end 6

Shown per frame: every stored box with #track_id, box flow_median and (if any) partner id + best_iou with a line to the
partner; the masked bottom strip shaded; HUD with t_sec, n_cars, whole-frame flow_median / flow_max and a small
flow-vs-time strip. Printed at the end: consistency checks on the stored tables.
"""
import argparse

import cv2 as cv
import numpy as np

import config
import store

STRIP_H = 70
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}   # COCO ids in VEHICLE_IDS


def _masked_rows(h):
    # Same formula as signals.usable_height; duplicated on purpose (this tool must not import signals).
    return int(round(config.BOTTOM_MASK_PX * h / config.MASK_REF_HEIGHT))


def _colour(tid):
    rng = np.random.RandomState(int(tid) * 7919 % (2 ** 31))
    return tuple(int(c) for c in rng.randint(60, 256, 3))


def _text(img, s, org, scale=0.5, col=(255, 255, 255)):
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv.LINE_AA)


def _flow_strip(frames, width, t_now):
    strip = np.zeros((STRIP_H, width, 3), np.uint8)
    t = frames["t_sec"].to_numpy(float)
    v = frames["flow_median"].to_numpy(float)
    ok = np.isfinite(v)
    if ok.sum() >= 2 and t[-1] > t[0]:
        vmax = max(np.nanmax(v), 1e-6)
        xs = ((t[ok] - t[0]) / (t[-1] - t[0]) * (width - 1)).astype(int)
        ys = (STRIP_H - 5 - v[ok] / vmax * (STRIP_H - 20)).astype(int)
        cv.polylines(strip, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (0, 200, 255), 1, cv.LINE_AA)
        x = int((t_now - t[0]) / (t[-1] - t[0]) * (width - 1))
        cv.line(strip, (x, 0), (x, STRIP_H), (255, 255, 255), 1)
        _text(strip, f"frame flow_median (max {vmax:.2f})", (5, 14), 0.4)
    return strip


def draw(img, fbox, frow, frames, t_now, meta):
    h, w = img.shape[:2]
    m = _masked_rows(h)
    if m > 0:
        over = img.copy()
        cv.rectangle(over, (0, h - m), (w, h), (40, 40, 40), -1)
        img[:] = cv.addWeighted(over, 0.6, img, 0.4, 0)
        _text(img, "masked strip", (8, h - m + 18), 0.45, (180, 180, 180))

    # ego-path corridor used by the in_path / path_* features (config HORIZON_FRAC, CORRIDOR_MIN, CORRIDOR_SLOPE)
    def half(y):
        return (config.CORRIDOR_MIN + config.CORRIDOR_SLOPE * max(0.0, y / h - config.HORIZON_FRAC)) * w
    yt, yb = int(config.HORIZON_FRAC * h), h - m
    pts = np.array([[w / 2 - half(yt), yt], [w / 2 + half(yt), yt], [w / 2 + half(yb), yb], [w / 2 - half(yb), yb]],
                   np.int32)
    cv.polylines(img, [pts], True, (0, 255, 0), 1, cv.LINE_AA)

    centres = {}
    for r in fbox.itertuples(index=False):
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        col = _colour(r.track_id)
        cv.rectangle(img, p1, p2, col, 2)
        centres[int(r.track_id)] = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        fl = "nan" if np.isnan(r.flow_median) else f"{r.flow_median:.2f}"
        cname = CLASS_NAMES.get(int(r.cls), str(int(r.cls))) if hasattr(r, "cls") else "?"
        label = f"#{r.track_id} {cname} f={fl}"
        if r.best_partner != -1:
            label += f" p#{r.best_partner} iou={r.best_iou:.2f}"
        _text(img, label, (p1[0], max(12, p1[1] - 5)), 0.45, col)
    for r in fbox.itertuples(index=False):
        if r.best_partner != -1 and r.best_iou > 0 and int(r.best_partner) in centres:
            cv.line(img, centres[int(r.track_id)], centres[int(r.best_partner)], (0, 0, 255), 2)

    if frow is not None:
        fm = "nan" if np.isnan(frow.flow_median) else f"{frow.flow_median:.2f}"
        fx = "nan" if np.isnan(frow.flow_max) else f"{frow.flow_max:.2f}"
        hud = f"t={t_now:6.3f}s  n_cars={int(frow.n_cars)} (drawn {len(fbox)})  flow med={fm} max={fx}"
        if "flow_dx" in frow and not np.isnan(frow.flow_dx):
            hud += f"  dx={frow.flow_dx:+.2f} dy={frow.flow_dy:+.2f} div={frow.flow_div:+.3f}"
    else:
        hud = f"t={t_now:6.3f}s  (no frames row)  drawn {len(fbox)}"
    _text(img, hud, (8, 22), 0.6)
    return np.vstack([img, _flow_strip(frames, w, t_now)])


def checks(boxes, frames, meta, n_video_frames):
    print("\n--- checks ---")
    counts = boxes.groupby("frame").size().reindex(frames["frame"]).fillna(0).astype(int).to_numpy()
    bad = int((counts != frames["n_cars"].to_numpy()).sum())
    print(f"frames rows whose n_cars != boxes at that frame: {bad} / {len(frames)}")

    n_proc = len(range(meta["start_frame"], meta["end_frame"], meta["step"]))
    print(f"native frames in segment (video): {n_video_frames}, processed (step {meta['step']}): {n_proc}, "
          f"frames rows (grid): {len(frames)}, distinct frames referenced: {frames['frame'].nunique()}")

    nan = boxes["flow_median"].isna()
    first = meta["start_frame"]
    nan_other = int((nan & (boxes["frame"] != first)).sum())
    print(f"box rows: {len(boxes)}, tracks: {boxes['track_id'].nunique()}, NaN box flow: {int(nan.sum())} "
          f"({nan_other} not on the first frame {first}; should be ~0, only empty/clipped boxes)")
    print(f"leading NaN rows in frames flow: {int(frames['flow_median'].isna().sum())} (expect 1-2)")
    p = boxes[boxes["best_partner"] != -1]
    print(f"box rows with a partner: {len(p)}  best_iou range: "
          f"{(p['best_iou'].min() if len(p) else 0):.3f} - {(p['best_iou'].max() if len(p) else 0):.3f}")


def main(split, video_id, save=None, display=True, start=None, end=None):
    video_id = store.norm_id(video_id)
    boxes, frames, meta = store.load_raw(split, video_id)
    fps = float(meta["fps"])
    by_frame = {k: g for k, g in boxes.groupby("frame")}
    ft = frames["t_sec"].to_numpy(np.float64)

    f0, f1 = int(meta["start_frame"]), int(meta["end_frame"])
    if start is not None:
        f0 = max(f0, int(start * fps))
    if end is not None:
        f1 = min(f1, int(end * fps))

    cap = cv.VideoCapture(str(store.video_path(split, video_id)))
    if not cap.isOpened():
        raise IOError(f"cannot open {store.video_path(split, video_id)}")
    cap.set(cv.CAP_PROP_POS_FRAMES, f0)
    writer, paused, n_read = None, False, 0
    empty = boxes.iloc[:0]
    try:
        for idx in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            n_read += 1
            t_now = idx / fps
            j = int(np.searchsorted(ft, t_now + 1e-4, side="right")) - 1        # latest grid row <= t_now
            frow = frames.iloc[j] if j >= 0 else None
            out = draw(img, by_frame.get(idx, empty), frow, frames, t_now, meta)

            if save:
                if writer is None:
                    writer = cv.VideoWriter(str(save), cv.VideoWriter_fourcc(*"mp4v"), fps,
                                            (out.shape[1], out.shape[0]))
                writer.write(out)
            if display:
                cv.imshow(f"inspect_raw {split}/{video_id}", out)
                while True:
                    key = cv.waitKey(0 if paused else max(1, int(1000 / fps))) & 0xFF
                    if key == ord(" "):
                        paused = not paused
                    if key == ord("q"):
                        raise KeyboardInterrupt
                    if not paused or key == ord("n"):          # 'n' = next frame while paused
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv.destroyAllWindows()

    checks(boxes, frames, meta, n_read if start is None and end is None else f1 - f0)
    if save:
        print(f"saved {save}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", choices=store.SPLITS)
    ap.add_argument("video_id")
    ap.add_argument("--save", help="write the annotated video here (.mp4)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--start", type=float, help="seconds")
    ap.add_argument("--end", type=float, help="seconds")
    a = ap.parse_args()
    main(a.split, a.video_id, a.save, not a.no_display, a.start, a.end)
