"""
test_m5.py - M5 acceptance for train.py and evaluate.py (ARCHITECTURE.md 8.8, 8.9, 11, 12).

    python test_m5.py           # synthetic tables in a temp cache: folds by clip, OOF coverage, label rules, weights,
                                #   learns a planted signal, model round trip, metric arithmetic, position check
    python test_m5.py --real    # + the real outputs: OOF covers every eval decision once, no clip in two folds,
                                #   model loads with the table's feature list, metrics.json matches a recomputation
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import config
import evaluate
import store
import train
from dataset import META_COLS

FEATS = ["signal", "noise1", "noise2"]


@contextmanager
def sandbox():
    saved = {k: getattr(config, k) for k in ("CACHE_DIR", "OUTPUT_DIR")}
    root = tempfile.mkdtemp(prefix="m5_")
    try:
        config.CACHE_DIR = os.path.join(root, "cache")
        config.OUTPUT_DIR = os.path.join(root, "out")
        yield root
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        shutil.rmtree(root, ignore_errors=True)


def synth(n_clips=60, seed=0):
    """Grid + eval tables in the dataset.py schema. Positive clips get a large `signal` near the event."""
    rng = np.random.RandomState(seed)
    g, e = [], []
    for i in range(n_clips):
        vid, pos = f"{i:05d}", i % 2
        t_event, t_alert = (5.0, 4.0) if pos else (np.nan, np.nan)
        for t in np.arange(1.5, 4.9 if pos else 9.6, 0.5):
            tte = t_event - t if pos else np.nan
            lab = int(pos and tte <= 2.0)
            for tid in (-1, 1, 2):
                g.append(dict(video_id=vid, t_end=t, track_id=tid, label=lab, tte=tte, video_label=pos, delta=np.nan,
                              t_alert=t_alert, after_alert=float(t >= t_alert) if pos else np.nan, w_step=1 / 3,
                              raw_version=config.RAW_VERSION, feature_version="vX",
                              signal=rng.normal(2.0 * lab, 1.0), noise1=rng.normal(), noise2=rng.normal()))
        for d in (0.5, 1.0, 1.5):
            t = (t_event - d) if pos else float(rng.uniform(2, 8))
            for tid in (-1, 1, 2):
                e.append(dict(video_id=vid, t_end=t, track_id=tid, label=pos, tte=d if pos else np.nan,
                              video_label=pos, delta=d, t_alert=t_alert,
                              after_alert=float(t >= t_alert) if pos else np.nan, w_step=1 / 3,
                              raw_version=config.RAW_VERSION, feature_version="vX",
                              signal=rng.normal(2.0 * pos, 1.0), noise1=rng.normal(), noise2=rng.normal()))
    cols = META_COLS + FEATS
    return pd.DataFrame(g)[cols], pd.DataFrame(e)[cols]


def put_tables(grid, evalt):
    store.save_table(train.table_name("grid"), grid)
    store.save_table(train.table_name("eval"), evalt)


# ------------------------------------------------------------------ synthetic
def test_label_rules_and_weights():
    grid, _ = synth(4)
    h = train.train_labels(grid, "horizon")
    a = train.train_labels(grid, "alert")
    assert (h == grid["label"]).all()
    assert (a <= h).all() and a.sum() < h.sum()                                  # L1 removes pre-alert positives
    assert ((a == 1) == ((grid["label"] == 1) & (grid["after_alert"] == 1))).all()
    assert np.allclose(train.sample_weights(grid, "step"), 1 / 3) and train.sample_weights(grid, "none") is None
    for bad in (lambda: train.train_labels(grid, "x"), lambda: train.sample_weights(grid, "x")):
        try:
            bad()
            raise AssertionError("bad option accepted")
        except ValueError:
            pass


def test_folds_split_by_clip():
    grid, _ = synth(40)
    folds = train.clip_folds(grid)
    assert len(folds) == config.N_FOLDS
    seen = set()
    for tr, va in folds:
        assert not (tr & va)
        assert not (va & seen)                                                   # each clip validated once
        seen |= va
        labs = grid.drop_duplicates("video_id").set_index("video_id").loc[sorted(va), "video_label"]
        assert labs.nunique() == 2                                               # stratified: both classes
    assert seen == set(grid["video_id"])


def test_end_to_end_learns_planted_signal():
    with sandbox():
        grid, evalt = synth(60)
        put_tables(grid, evalt)
        meta = train.run(log=lambda *_: None)
        oof = store.load_table("oof_predictions", where="outputs")
        assert len(oof) == len(evalt) and oof["score"].between(0, 1).all()
        cover = oof.groupby(["video_id", "delta"]).size()
        assert len(cover) == evalt.drop_duplicates(["video_id", "delta"]).shape[0]
        assert oof.groupby("video_id")["fold"].nunique().max() == 1             # a clip is scored by ONE fold
        assert np.mean(meta["cv_decision_auc"]) > 0.85                          # the planted signal is found
        imp = store.load_table("feature_importance", where="outputs")
        assert imp.iloc[0]["feature"] == "signal"
        model, names = store.load_model(train.model_tag())
        assert names == FEATS
        p = model.predict_proba(evalt[names].iloc[:5])[:, 1]
        assert np.all((0 <= p) & (p <= 1))
        g = store.load_table("oof_grid", where="outputs")
        assert len(g) == len(grid) and set(g.columns) >= {"score", "fold", "train_label"}


def test_variant_name_keeps_main_outputs():
    with sandbox():
        grid, evalt = synth(30)
        put_tables(grid, evalt)
        train.run(name="v", save_model=False, log=lambda *_: None)
        assert store.output_path("v_oof_predictions.parquet").exists()
        assert not store.output_path("oof_predictions.parquet").exists()
        assert not (store.model_dir() / f"{train.model_tag()}_hgb.joblib").exists()


def test_metric_arithmetic():
    oof = pd.DataFrame({
        "video_id": ["a", "a", "b", "b", "c", "c", "a", "b", "c"],
        "delta": [0.5] * 6 + [1.0] * 3,
        "score": [0.1, 0.9, 0.2, 0.3, 0.8, 0.05, 0.4, 0.6, 0.5],
        "video_label": [1, 1, 0, 0, 1, 1, 1, 0, 1], "t_end": 4.0, "track_id": 0})
    dec = evaluate.decisions(oof)
    d05 = dec[dec.delta == 0.5].set_index("video_id")["score"]
    assert d05.to_dict() == {"a": 0.9, "b": 0.3, "c": 0.8}                     # max-pooling over rows
    tab = evaluate.ap_table(dec)
    assert abs(tab[0.5]["ap"] - average_precision_score([1, 0, 1], [0.9, 0.3, 0.8])) < 1e-12
    assert abs(tab[1.0]["ap"] - average_precision_score([1, 0, 1], [0.4, 0.6, 0.5])) < 1e-12
    assert abs(evaluate.mean_ap(dec) - np.mean([tab[0.5]["ap"], tab[1.0]["ap"]])) < 1e-12


def test_evaluate_runs_and_flags_position_signal():
    with sandbox():
        grid, evalt = synth(60, seed=1)
        put_tables(grid, evalt)
        train.run(log=lambda *_: None)
        m = evaluate.evaluate(log=lambda *_: None)
        assert 0 <= m["map"] <= 1 and m["map_ci90"][0] <= m["map"] <= m["map_ci90"][1]
        assert m["map"] > m["baselines"]["random"]
        assert abs(m["d3"]["neg_score_vs_time_spearman"]) < 0.3                 # no planted position signal
        assert json.loads(store.output_path("metrics.json").read_text())["map"] == m["map"]


SYNTHETIC = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


# ------------------------------------------------------------------ real outputs
def run_real():
    evalt = store.load_table(train.table_name("eval"))
    oof = store.load_table("oof_predictions", where="outputs")
    assert len(oof) == len(evalt), "OOF does not cover every eval row once"
    assert oof.groupby("video_id")["fold"].nunique().max() == 1, "a clip appears in two folds"
    assert oof["score"].between(0, 1).all()
    model, names = store.load_model(train.model_tag())
    assert names == train.feature_columns(evalt), "model feature list differs from the table"
    with open(store.model_dir() / f"{train.model_tag()}_hgb.json", encoding="utf-8") as fh:
        side = json.load(fh)
    assert side["params"]["label_rule"] == config.LABEL_RULE and side["params"]["sample_weight"] == config.SAMPLE_WEIGHT
    m = json.loads(store.output_path("metrics.json").read_text(encoding="utf-8"))
    again = evaluate.mean_ap(evaluate.decisions(oof))
    assert abs(m["map"] - again) < 1e-12, "metrics.json is stale: rerun evaluate.py"
    print(f"  OOF {len(oof)} rows / {oof.video_id.nunique()} clips, one fold per clip; model '{train.model_tag()}' "
          f"({len(names)} features, label={side['params']['label_rule']}, weight={side['params']['sample_weight']}); "
          f"metrics.json mAP {m['map']:.3f} reproduces")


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
