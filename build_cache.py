"""
build_cache.py - batch driver (ARCHITECTURE.md Section 8.5): runs extract.process_vid over a split and stores the raw
tables via store.save_raw. Resumable (clips with a complete cache are skipped); failures are logged, never fatal.

    python build_cache.py train                     # start / continue the whole split
    python build_cache.py train --limit 20          # first 20 clips of the (random) processing order
    python build_cache.py train --ids 00000 00003   # specific ids
    python build_cache.py train --redo --ids 00000  # re-extract even if cached
    python build_cache.py test

Control a running job from a second terminal (it reacts between clips, so the clip in progress always completes):
    python build_cache.py pause      # finish the current clip, then wait (GPU idle) until resumed
    python build_cache.py resume     # continue a paused job
    python build_cache.py stop       # finish the current clip, then exit cleanly (start again later to continue)
    python build_cache.py status     # clips done / left per split, and what the running job is doing

Clips are processed in a SEEDED RANDOM order (--order file restores label-file order), so a partial cache is always
a representative sample. Extraction output does not depend on the order (clips <= SEGMENT_SEC use no randomness).
"""
import argparse
import os
import time

import numpy as np

import config
import extract
import store

POLL_SEC = 2.0


def control_action(log=print):
    """
    Between clips: 'stop' -> return "stop"; 'pause' -> block until the pause flag is removed (or stop is set);
    otherwise "go". The flags are files (store.control_path), so any terminal can set them.
    """
    if store.flag_set("stop"):
        return "stop"
    if store.flag_set("pause"):
        log("paused (run 'python build_cache.py resume' to continue, 'stop' to exit)", flush=True)
        while store.flag_set("pause"):
            if store.flag_set("stop"):
                return "stop"
            time.sleep(POLL_SEC)
        log("resumed", flush=True)
    return "go"


def processing_order(labels, order="random"):
    if order == "file":
        return labels.reset_index(drop=True)
    if order != "random":
        raise ValueError(f"order must be 'random' or 'file', got {order!r}")
    rng = np.random.RandomState(config.SEED)
    return labels.iloc[rng.permutation(len(labels))].reset_index(drop=True)


def main(split, ids=None, limit=None, redo=False, order="random", log=print):
    from ultralytics import YOLO                                    # imported here: the control commands stay fast

    store.clean_temp(split)
    store.set_flag("stop", False)                                   # a fresh start never inherits an old stop
    labels = store.load_labels(split)
    if ids:
        want = {store.norm_id(i) for i in ids}
        labels = labels[labels["video_id"].isin(want)]
    labels = processing_order(labels, order)
    if limit:
        labels = labels.head(limit)

    rng = np.random.RandomState(config.SEED)
    model = YOLO(str(config.MODEL), task="detect")                 # created once per run (.pt or OpenVINO folder)
    mode = "last" if split == "test" else "auto"

    n = len(labels)
    todo = n if redo else sum(1 for v in labels["video_id"] if not store.has_raw(split, v))   # clips needing work
    done = failed = skipped = 0
    t0 = time.time()
    busy = 0.0                                                      # seconds spent extracting (excludes pauses)
    state = "finished"

    def progress(current, status):
        store.write_progress({"pid": os.getpid(), "split": split, "status": status, "current": current,
                              "position": k, "total": n, "extracted": done, "skipped": skipped, "failed": failed,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                              "updated": time.strftime("%Y-%m-%d %H:%M:%S")})

    k = 0
    try:
        for k, rec in enumerate(labels.itertuples(index=False), 1):
            vid = rec.video_id
            if not redo and store.has_raw(split, vid):
                skipped += 1
                continue
            if store.flag_set("pause"):
                progress(None, "paused")
            if control_action(log) == "stop":
                state = "stopped"
                break
            progress(vid, "running")
            t1 = time.time()
            try:
                boxes, frames, meta = extract.process_vid(vid, store.video_path(split, vid), rec.t_event, rng, model,
                                                          mode)
                store.save_raw(split, vid, boxes, frames, meta)
                done += 1
                busy += time.time() - t1
                rate = busy / done
                left = max(todo - done - failed, 0)
                log(f"[{k}/{n}] {vid}: {len(boxes)} boxes, {len(frames)} frames, "
                    f"{boxes['track_id'].nunique()} tracks ({time.time() - t1:.1f}s; {left} to go, "
                    f"~{rate * left / 60:.0f} min left)", flush=True)
            except KeyboardInterrupt:
                raise
            except Exception as e:                                 # never abort the run
                store.log_failure(vid, e, split)
                failed += 1
                log(f"[{k}/{n}] {vid}: FAILED {type(e).__name__}: {e}", flush=True)
    except KeyboardInterrupt:
        state = "interrupted"
        log("\ninterrupted (Ctrl+C): the clip in progress was discarded; finished clips are kept")
    finally:
        progress(None, state)
        store.set_flag("stop", False)

    log(f"\n{split}: {state}. {done} extracted, {skipped} already cached, {failed} failed "
        f"in {(time.time() - t0) / 60:.1f} min. Cache: {store.raw_root() / split}")
    if state != "finished":
        log(f"run 'python build_cache.py {split}' again to continue where it left off")
    if failed:
        log(f"See {store.raw_root() / 'failures.txt'}")
    return state


def status(log=print):
    for split in store.SPLITS:
        try:
            total = len(store.load_labels(split))
        except Exception:
            continue
        have = len(store.cached_ids(split))
        log(f"{split}: {have}/{total} clips cached ({total - have} left)")
    p = store.read_progress()
    if p:
        log(f"last job: {p['split']} {p['status']} (updated {p['updated']}, pid {p['pid']}): position "
            f"{p['position']}/{p['total']}, extracted {p['extracted']}, skipped {p['skipped']}, failed {p['failed']}"
            + (f", now on {p['current']}" if p.get("current") else ""))
    flags = [f for f in store.CONTROL_FLAGS if store.flag_set(f)]
    log(f"flags set: {flags or 'none'}")
    fails = store.load_failures()
    if len(fails):
        log(f"failures logged: {len(fails)} (see {store.raw_root() / 'failures.txt'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(store.SPLITS) + ["pause", "resume", "stop", "status"])
    ap.add_argument("--ids", nargs="*", help="only these video ids")
    ap.add_argument("--limit", type=int, help="only the first N clips of the processing order (after --ids)")
    ap.add_argument("--redo", action="store_true", help="re-extract clips that are already cached")
    ap.add_argument("--order", choices=["random", "file"], default="random")
    a = ap.parse_args()
    if a.command == "pause":
        store.set_flag("pause")
        print("pause requested: the running job finishes its current clip, then waits. 'resume' to continue.")
    elif a.command == "resume":
        store.set_flag("pause", False)
        print("resumed (a paused job continues within a few seconds)")
    elif a.command == "stop":
        store.set_flag("stop")
        store.set_flag("pause", False)
        print("stop requested: the running job finishes its current clip, then exits. Start it again to continue.")
    elif a.command == "status":
        status()
    else:
        main(a.command, a.ids, a.limit, a.redo, a.order)
