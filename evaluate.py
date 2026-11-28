"""
evaluate.py - Nexar-style metrics + diagnostics from train.py's out-of-fold predictions (ARCHITECTURE.md 8.9, 12, 18).

    python evaluate.py                  # the main run
    python evaluate.py --name l1        # a train.py variant
    python evaluate.py --compare a b    # side-by-side mAP of several runs ("" = main)

Imports config, store only (cv2 for clip brightness). Writes outputs/<p>metrics.json.

Report:
  metric       AP per delta (decision score = max over all rows at that (clip, delta)), mAP with a clip-bootstrap
               90% interval, ROC-AUC per delta
  baselines    random; scene-row-only score of the same model; D4 max width_growth; best single feature (D1)
  D1           univariate decision-level AUC of every feature
  D3           position leak: t_end alone on the eval decisions; does the MODEL score depend on time-in-clip on
               negative clips (OOF grid scores)?
  light        AP for night vs day clips (first-frame brightness < 60)
  importance   drop in decision AUC when a feature is shuffled (from train.py)
"""
import argparse
import json

import cv2 as cv
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import store

N_BOOT = 500
NIGHT_BRIGHTNESS = 60


def _p(name):
    return f"{name}_" if name else ""


def decisions(oof, col="score"):
    """One row per (clip, delta): max of `col` over all rows at that decision (scene + vehicles)."""
    return oof.groupby(["video_id", "delta"]).agg(score=(col, "max"), y=("video_label", "first"),
                                                  t_end=("t_end", "first")).reset_index()


def ap_table(dec):
    out = {}
    for d, x in dec.groupby("delta"):
        ok = x["score"].notna()
        x = x[ok]
        out[float(d)] = {"ap": float(average_precision_score(x["y"], x["score"])) if x["y"].nunique() == 2 else np.nan,
                         "auc": float(roc_auc_score(x["y"], x["score"])) if x["y"].nunique() == 2 else np.nan,
                         "n_pos": int(x["y"].sum()), "n_neg": int((x["y"] == 0).sum())}
    return out


def mean_ap(dec):
    return float(np.nanmean([v["ap"] for v in ap_table(dec).values()]))


def boot_map(dec, n=N_BOOT, seed=config.SEED):
    """90% interval of mAP when clips are resampled (all decisions of a clip move together)."""
    rng = np.random.RandomState(seed)
    ids = dec["video_id"].unique()
    by = {v: g for v, g in dec.groupby("video_id")}
    vals = []
    for _ in range(n):
        d = pd.concat([by[v] for v in rng.choice(ids, len(ids))])
        vals.append(mean_ap(d))
    return float(np.nanpercentile(vals, 5)), float(np.nanpercentile(vals, 95))


def brightness(ids):
    out = {}
    for v in ids:
        cap = cv.VideoCapture(str(store.video_path("train", v)))
        ok, fr = cap.read()
        cap.release()
        out[v] = float(cv.cvtColor(fr, cv.COLOR_BGR2GRAY)[: int(fr.shape[0] * 0.6)].mean()) if ok else np.nan
    return out


def evaluate(name="", log=print):
    p = _p(name)
    oof = store.load_table(f"{p}oof_predictions", where="outputs")
    feats = [c for c in oof.columns if c not in ("score", "fold") and c not in _meta_cols(oof)]
    dec = decisions(oof)
    tab = ap_table(dec)
    m = mean_ap(dec)
    lo, hi = boot_map(dec)
    log(f"\n=== {name or 'main'}: {dec['video_id'].nunique()} clips, {len(dec)} decisions")
    log(f"mAP {m:.3f}  (90% clip-bootstrap {lo:.3f}-{hi:.3f})")
    for d, v in tab.items():
        log(f"  delta {d:.1f}: AP {v['ap']:.3f}  AUC {v['auc']:.3f}  ({v['n_pos']} pos / {v['n_neg']} neg)")

    # ---------------- baselines
    rand = float(np.mean([v["n_pos"] / (v["n_pos"] + v["n_neg"]) for v in tab.values()]))
    scene = mean_ap(decisions(oof[oof["track_id"] == -1]))
    d4 = mean_ap(decisions(oof, "width_growth")) if "width_growth" in oof else np.nan
    d1 = {}
    for c in feats:
        dd = decisions(oof, c)
        if dd["score"].notna().sum() > 10 and dd.loc[dd["score"].notna(), "y"].nunique() == 2:
            x = dd[dd["score"].notna()]
            a = roc_auc_score(x["y"], x["score"])
            d1[c] = float(a)
    d1s = pd.Series(d1)
    best = (d1s - 0.5).abs().idxmax() if len(d1s) else None
    best_map = mean_ap(decisions(oof.assign(_f=oof[best] * (1 if d1s[best] >= 0.5 else -1)), "_f")) if best else np.nan
    log("baselines (mAP):")
    log(f"  random {rand:.3f} | scene row only {scene:.3f} | D4 max width_growth {d4:.3f} | "
        f"best single feature ({best}) {best_map:.3f}")

    # ---------------- D1
    top = (d1s - 0.5).abs().sort_values(ascending=False).head(10)
    log("D1 univariate decision AUC (top 10): " + ", ".join(f"{k} {d1s[k]:.2f}" for k in top.index))

    # ---------------- D3
    d3_eval = float(roc_auc_score(dec["y"], dec["t_end"]))
    g = store.load_table(f"{p}oof_grid", where="outputs")
    steps = g.groupby(["video_id", "t_end"]).agg(score=("score", "max"), vl=("video_label", "first")).reset_index()
    neg = steps[steps["vl"] == 0]
    rho = float(neg[["score", "t_end"]].corr(method="spearman").iloc[0, 1])
    bins = pd.cut(neg["t_end"], [0, 3, 5, 7, 11], labels=["<3s", "3-5s", "5-7s", ">7s"])
    by_t = neg.groupby(bins, observed=True)["score"].median()
    log(f"D3 position: t_end alone on eval decisions AUC {d3_eval:.2f} (0.5 = none); model score vs time-in-clip on "
        f"NEGATIVE clips: Spearman {rho:+.2f}; median score by time " +
        ", ".join(f"{k} {v:.2f}" for k, v in by_t.items()))

    # ---------------- light
    br = brightness(dec["video_id"].unique())
    dec["night"] = dec["video_id"].map(br) < NIGHT_BRIGHTNESS
    light = {}
    for k, x in dec.groupby("night"):
        if x["y"].nunique() == 2:
            light["night" if k else "day"] = {"map": mean_ap(x), "clips": int(x["video_id"].nunique())}
    log("light: " + ", ".join(f"{k} mAP {v['map']:.3f} ({v['clips']} clips)" for k, v in light.items()))

    # ---------------- per-row scores and importance
    veh = oof[oof["track_id"] != -1]
    log(f"rows: mean vehicle-row score {veh.loc[veh.video_label == 1, 'score'].mean():.2f} (positive clips) vs "
        f"{veh.loc[veh.video_label == 0, 'score'].mean():.2f} (negative clips)")
    try:
        imp = store.load_table(f"{p}feature_importance", where="outputs")
        log("importance (decision-AUC drop when shuffled), top 10: " +
            ", ".join(f"{r.feature} {r.auc_drop:+.3f}" for r in imp.head(10).itertuples()))
        neg_imp = imp[imp["auc_drop"] < -0.002]
        if len(neg_imp):
            log("  features whose shuffling HELPS (candidates to drop): " +
                ", ".join(f"{r.feature} {r.auc_drop:+.3f}" for r in neg_imp.itertuples()))
    except Exception:
        imp = None

    metrics = {"name": name, "map": m, "map_ci90": [lo, hi], "per_delta": tab,
               "baselines": {"random": rand, "scene_row_only": scene, "d4_width_growth": d4,
                             "best_single_feature": {"feature": best, "map": best_map}},
               "d1_auc": d1, "d3": {"t_end_auc_eval": d3_eval, "neg_score_vs_time_spearman": rho,
                                     "neg_median_score_by_time": {str(k): float(v) for k, v in by_t.items()}},
               "light": light}
    with open(store.output_path(f"{p}metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    log(f"wrote {store.output_path(f'{p}metrics.json')}")
    return metrics


def _meta_cols(df):
    # META_COLS from dataset.py, restated here because evaluate imports config and store only (Section 9)
    meta = ["video_id", "t_end", "track_id", "label", "tte", "video_label", "delta", "t_alert", "after_alert", "w_step",
            "raw_version", "feature_version"]
    return [c for c in meta if c in df.columns]


def compare(names, log=print):
    rows = []
    for n in names:
        oof = store.load_table(f"{_p(n)}oof_predictions", where="outputs")
        dec = decisions(oof)
        tab = ap_table(dec)
        lo, hi = boot_map(dec, n=200)
        rows.append({"run": n or "main", "mAP": mean_ap(dec), "ci90": f"{lo:.3f}-{hi:.3f}",
                     **{f"AP@{d}": v["ap"] for d, v in tab.items()}})
    log(pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="")
    ap.add_argument("--compare", nargs="+", help='runs to compare; use "" for the main run')
    a = ap.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        evaluate(a.name)


if __name__ == "__main__":
    main()
