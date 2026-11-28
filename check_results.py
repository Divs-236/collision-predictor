"""
check_results.py - one-command health check of the whole pipeline (developer tool; nothing imports it).

    python check_results.py             # every test suite M1-M8 on real data (~17 min), then the results summary
    python check_results.py --quick     # synthetic tests only (~1 min), then the results summary
    python check_results.py --summary   # results summary only, no tests
    python check_results.py --audit     # also run audit.py --skip-tests (sections B-I, a few more minutes)

Read-only for the project's results: it runs each test suite as a subprocess (test_m2 with --no-save so the raw
cache is untouched), does NOT re-run train / evaluate / predict, and only reads outputs/metrics.json,
outputs/feature_importance.parquet and outputs/test_predictions.parquet. Full logs go to outputs/check/<suite>.log.
Exit code 0 = everything passed, 1 = something failed or a result file is missing.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
LOGS = OUT / "check"

# (label, script, args for --real mode, what the real mode checks)
SUITES = [
    ("M1 config + store", "test_M1.py", ["--real"], "label CSVs + every video file on disk"),
    ("M2 extraction", "test_m2.py", ["--real", "--no-save"], "re-extract 3 Step 0 clips vs snapshot"),
    ("M3 features", "test_m3.py", ["--real"], "features on every cached clip"),
    ("M4 dataset", "test_m4.py", ["--real"], "rebuild grid + eval tables, invariants, determinism"),
    ("M5 train / eval", "test_m5.py", ["--real"], "OOF covers every clip once, mAP reproduces"),
    ("M7 predict", "test_m7.py", ["--real"], "predict.score_clip parity with the final model"),
    ("M8 demo", "test_m8.py", ["--real"], "demo rows == cached rows on 5 real clips (real detector)"),
]


def run(cmd, log):
    """Run cmd from the project root, tee nothing, save the full log, return (exit code, output, seconds)."""
    t0 = time.time()
    p = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    log.write_text(out, encoding="utf-8")
    return p.returncode, out, time.time() - t0


def interesting(out):
    """The lines worth showing on screen: failures and the real-data verdicts."""
    keep = []
    for line in out.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("FAIL") or "FAIL " in s[:8] or "Error" in s[:40] or "Traceback" in s:
            keep.append(s)
        elif s.startswith("PASS") and any(k in s for k in ("real", "parity", "submission", "0000", "0104")):
            keep.append(s)
        elif any(k in s for k in ("tests, ", "passed", "clips;", "OOF ", "train:")):
            keep.append(s)
    return keep[-12:]


def run_tests(real, audit):
    LOGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, script, real_args, what in SUITES:
        args = [script] + (real_args if real else [])
        print(f"\n--- {label}: python {' '.join(args)}" + (f"   ({what})" if real else ""), flush=True)
        code, out, sec = run(args, LOGS / f"{Path(script).stem}.log")
        for line in interesting(out):
            print("    " + line)
        ok = code == 0 and "FAIL" not in out
        print(f"    => {'PASS' if ok else 'FAIL'}  ({sec:.0f} s, exit {code})", flush=True)
        rows.append((label, ok, sec))
    if audit:
        print("\n--- audit: python audit.py --skip-tests", flush=True)
        code, out, sec = run(["audit.py", "--skip-tests"], LOGS / "audit.log")
        n = {k: sum(1 for l in out.splitlines() if l.strip().startswith(k)) for k in ("PASS", "WARN", "FAIL")}
        for line in out.splitlines():
            if line.strip().startswith(("FAIL", "WARN")):
                print("    " + line.strip())
        ok = code == 0 and n["FAIL"] == 0
        print(f"    => {n['PASS']} PASS / {n['WARN']} WARN / {n['FAIL']} FAIL  ({sec:.0f} s)")
        rows.append(("audit (B-I)", ok, sec))
    return rows


def summary():
    """Print the stored results. Returns False if a result file is missing."""
    ok = True
    print("\n" + "=" * 72 + "\nRESULTS (stored outputs; nothing re-computed)\n" + "=" * 72)

    mpath = OUT / "metrics.json"
    if not mpath.exists():
        print(f"  MISSING {mpath} - run train.py then evaluate.py")
        ok = False
    else:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        lo, hi = m["map_ci90"]
        print(f"Cross-validated mAP  {m['map']:.3f}   (90% clip-bootstrap {lo:.3f} - {hi:.3f})")
        print("  per time-to-event:  " + "   ".join(
            f"{d}s AP {v['ap']:.3f} / AUC {v['auc']:.3f} ({v['n_pos']}+ {v['n_neg']}-)"
            for d, v in m["per_delta"].items()))
        b = m["baselines"]
        bs = b["best_single_feature"]
        print(f"  baselines:          random {b['random']:.3f} | scene row only {b['scene_row_only']:.3f} | "
              f"best single feature {bs['feature']} {bs['map']:.3f} | width_growth {b['d4_width_growth']:.3f}")
        if "light" in m:
            L = m["light"]
            print(f"  day vs night:       day {L['day']['map']:.3f} ({L['day']['clips']} clips) | "
                  f"night {L['night']['map']:.3f} ({L['night']['clips']} clips)")
        if "d3" in m:
            d3 = m["d3"]
            print(f"  position leak (D3): t_end-only AUC {d3.get('t_end_auc_eval', float('nan')):.3f} | "
                  f"neg score vs time Spearman {d3.get('neg_score_vs_time_spearman', float('nan')):+.3f}"
                  "   (want ~0.5 and ~0)")

    import pandas as pd

    ipath = OUT / "feature_importance.parquet"
    if ipath.exists():
        imp = pd.read_parquet(ipath).sort_values("auc_drop", ascending=False)
        top = ", ".join(f"{r.feature} {r.auc_drop:+.3f}" for r in imp.head(6).itertuples())
        # "hurts" = clearly below zero: more negative than one std of the shuffle and than 0.001 AUC
        neg = imp[imp["auc_drop"] < -imp["auc_drop_std"].clip(lower=0.001)]
        print(f"  top features (AUC drop when shuffled): {top}")
        print(f"  features that clearly hurt: {', '.join(neg['feature']) if len(neg) else 'none'}"
              f"   [{len(imp)} features; lowest {imp['auc_drop'].min():+.4f}]")
    else:
        print(f"  MISSING {ipath}")
        ok = False

    tpath = OUT / "test_predictions.parquet"
    if tpath.exists():
        t = pd.read_parquet(tpath)
        s = t["score"]
        print(f"\nTest-set scores ({len(t)} clips): mean {s.mean():.3f}, median {s.median():.3f}, "
              f"{(s > 0.5).mean():.0%} above 0.5")
        if "short" in t:
            sh = t[t["short"]]
            lg = t[~t["short"]]
            print(f"  short clips (risk 28): {len(sh)} clips mean {sh['score'].mean():.3f} vs "
                  f"{len(lg)} normal clips mean {lg['score'].mean():.3f}")
    else:
        print(f"\n  MISSING {tpath} - run predict.py")
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="synthetic tests only (no real data)")
    g.add_argument("--summary", action="store_true", help="results summary only, no tests")
    ap.add_argument("--audit", action="store_true", help="also run audit.py --skip-tests")
    a = ap.parse_args()

    t0 = time.time()
    rows = [] if a.summary else run_tests(real=not a.quick, audit=a.audit)
    res_ok = summary()

    if rows:
        print("\n" + "=" * 72 + "\nTESTS\n" + "=" * 72)
        for label, ok, sec in rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {label:<20} {sec:6.0f} s")
        print(f"  logs: {LOGS}")
    all_ok = res_ok and all(ok for _, ok, _ in rows)
    print(f"\nOVERALL: {'ALL GOOD' if all_ok else 'PROBLEMS FOUND'}  ({(time.time() - t0) / 60:.1f} min)")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
