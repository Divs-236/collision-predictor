"""
train.py - grouped cross-validation + final model (ARCHITECTURE.md 8.8, 11).

    python train.py                                   # LABEL_RULE / SAMPLE_WEIGHT from config.py
    python train.py --label alert --weight none --name l1_noweight    # a named variant (separate output files)

Imports config, store, dataset (META_COLS, table_name) only. Schema-driven: every column not in META_COLS is a feature.

Outputs (name prefix "" for the main run, "<name>_" for variants):
  outputs/<p>oof_predictions.parquet   eval rows (META_COLS + features) + score + fold     -> evaluate.py
  outputs/<p>oof_grid.parquet          grid META_COLS + train label + score + fold          -> position-leak check
  outputs/<p>feature_importance.parquet  per-feature drop in decision-level AUC when shuffled (validation folds)
  cache/models/<tag>_hgb.joblib + .json  final model on all clips (main run only), tag = raw-{RAW}_feat-{FEAT}
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import config
import store
from dataset import META_COLS, table_name, version_tag

LABEL_RULES = ("horizon", "alert")
WEIGHTS = ("step", "none")
N_PERM = 3                      # shuffles per feature for permutation importance


def model_tag():
    """Model file stem = dataset.version_tag(): both versions (design principle 10). predict.py / demo.py use the same."""
    return version_tag()


def train_labels(df, rule):
    """Training target. 'horizon' = the stored label (Section 3.2); 'alert' = label AND t_end >= t_alert (L1)."""
    if rule not in LABEL_RULES:
        raise ValueError(f"label rule must be one of {LABEL_RULES}, got {rule!r}")
    y = df["label"].astype(int)
    if rule == "alert":
        y = (y == 1) & (df["after_alert"] == 1.0)
    return y.astype(int).to_numpy()


def sample_weights(df, mode):
    if mode not in WEIGHTS:
        raise ValueError(f"weight must be one of {WEIGHTS}, got {mode!r}")
    return df["w_step"].to_numpy(float) if mode == "step" else None


def feature_columns(df):
    return [c for c in df.columns if c not in META_COLS]


def clip_folds(grid, seed=config.SEED):
    """-> list of (train_ids, val_ids): StratifiedGroupKFold over CLIPS (stratified by clip label)."""
    clips = grid.drop_duplicates("video_id")[["video_id", "video_label"]].reset_index(drop=True)
    sgk = StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=seed)
    out = []
    for tr, va in sgk.split(clips, clips["video_label"], clips["video_id"]):
        out.append((set(clips["video_id"].iloc[tr]), set(clips["video_id"].iloc[va])))
    return out


def decisions(rows, score_col="score"):
    """Eval rows -> one decision per (clip, delta): max over all rows (scene + vehicles), Section 12."""
    return rows.groupby(["video_id", "delta"]).agg(score=(score_col, "max"), y=("video_label", "first")).reset_index()


def decision_auc(rows, scores):
    d = decisions(rows.assign(_s=scores), "_s")
    return roc_auc_score(d["y"], d["score"]) if d["y"].nunique() == 2 else np.nan


def fit(X, y, w):
    return HistGradientBoostingClassifier(**config.MODEL_PARAMS).fit(X, y, sample_weight=w)


def permutation_importance(model, ev, cols, rng):
    """Drop in decision-level AUC when one feature is shuffled across the validation eval rows."""
    base = decision_auc(ev, model.predict_proba(ev[cols])[:, 1])
    out = {}
    for c in cols:
        drops = []
        for _ in range(N_PERM):
            Xp = ev[cols].copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops.append(base - decision_auc(ev, model.predict_proba(Xp)[:, 1]))
        out[c] = float(np.mean(drops))
    return out


def run(label_rule=None, weight=None, name="", save_model=True, log=print):
    label_rule = label_rule or config.LABEL_RULE
    weight = weight or config.SAMPLE_WEIGHT
    grid = store.load_table(table_name("grid"))
    evalt = store.load_table(table_name("eval"))
    cols = feature_columns(grid)
    if cols != feature_columns(evalt):
        raise ValueError("grid and eval tables have different feature columns: rebuild with dataset.py")
    log(f"train: {grid['video_id'].nunique()} clips, {len(grid)} grid rows, {len(cols)} features; "
        f"label={label_rule}, weight={weight}")

    rng = np.random.RandomState(config.SEED)
    oof_eval, oof_grid, imps, fold_auc = [], [], [], []
    t0 = time.time()
    for k, (tr, va) in enumerate(clip_folds(grid)):
        assert not (tr & va), "a clip is in both training and validation"
        g = grid[grid["video_id"].isin(tr)]
        model = fit(g[cols], train_labels(g, label_rule), sample_weights(g, weight))
        ev = evalt[evalt["video_id"].isin(va)]
        gv = grid[grid["video_id"].isin(va)]
        s = model.predict_proba(ev[cols])[:, 1]
        oof_eval.append(ev.assign(score=s, fold=k))
        oof_grid.append(gv[META_COLS].assign(train_label=train_labels(gv, label_rule),
                                             score=model.predict_proba(gv[cols])[:, 1], fold=k))
        fold_auc.append(decision_auc(ev, s))
        imps.append(permutation_importance(model, ev, cols, rng))
        log(f"  fold {k}: {len(tr)} train / {len(va)} val clips, decision AUC {fold_auc[-1]:.3f} "
            f"({time.time() - t0:.0f}s)")

    p = f"{name}_" if name else ""
    store.save_table(f"{p}oof_predictions", pd.concat(oof_eval, ignore_index=True), where="outputs")
    store.save_table(f"{p}oof_grid", pd.concat(oof_grid, ignore_index=True), where="outputs")
    imp = pd.DataFrame(imps).agg(["mean", "std"]).T.rename(columns={"mean": "auc_drop", "std": "auc_drop_std"})
    imp = imp.sort_values("auc_drop", ascending=False).rename_axis("feature").reset_index()
    store.save_table(f"{p}feature_importance", imp, where="outputs")

    meta = {"label_rule": label_rule, "sample_weight": weight, "n_clips": int(grid["video_id"].nunique()),
            "cv_decision_auc": [float(a) for a in fold_auc], "name": name}
    if save_model:
        final = fit(grid[cols], train_labels(grid, label_rule), sample_weights(grid, weight))
        store.save_model(final, cols, {**config.MODEL_PARAMS, "label_rule": label_rule, "sample_weight": weight},
                         meta, model_tag())
        log(f"final model saved: {store.model_dir() / (model_tag() + '_hgb.joblib')}")
    log(f"CV decision AUC {np.mean(fold_auc):.3f} ± {np.std(fold_auc):.3f}  ({time.time() - t0:.0f}s). "
        f"Run: python evaluate.py{' --name ' + name if name else ''}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=LABEL_RULES, help=f"default config.LABEL_RULE ({config.LABEL_RULE})")
    ap.add_argument("--weight", choices=WEIGHTS, help=f"default config.SAMPLE_WEIGHT ({config.SAMPLE_WEIGHT})")
    ap.add_argument("--name", default="", help="variant name: prefixes the output files and skips the final model")
    a = ap.parse_args()
    run(a.label, a.weight, a.name, save_model=not a.name)


if __name__ == "__main__":
    main()
