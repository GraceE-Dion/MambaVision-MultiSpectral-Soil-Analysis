"""
13q_detector_checkpoint_discovery.py
=====================================
Answers "which checkpoint is 8B.1 / 8B.2 / 8B.3?" from the actual training
run metadata on the cluster, instead of guessing from directory names.

For every run directory under ROOT that has a weights/best.pt, this reads
whatever training-config file the run saved (args.yaml / opt.yaml /
hyp.yaml -- checked in that order, whichever exists) and the last row of
results.csv if present, and prints:
  - the run name, best.pt mtime and size
  - the initial-weights field (e.g. "yolov8s.pt" = pretrained-initialized,
    "yolov8s.yaml" = architecture-only/scratch) and any explicit
    "pretrained" flag, if the config file has one
  - model/architecture name if stated
  - epochs configured and data yaml path used
  - final-epoch mAP50 / mAP50-95 / precision / recall from results.csv,
    if that file exists and has recognizable Ultralytics-style column
    headers (metrics/mAP50(B) etc.) -- printed as-is, not reinterpreted,
    if headers don't match that pattern

No torch/ultralytics import required -- this only reads text/CSV files,
so it runs in any environment (base conda env is fine).

Usage:
    python 13q_detector_checkpoint_discovery.py [root_dir]

    Default root_dir: /data/Grace/Mamba-YOLO/output_dir/soil_moisture
"""

import csv
import os
import sys
import time

DEFAULT_ROOT = "/data/Grace/Mamba-YOLO/output_dir/soil_moisture"

CONFIG_FILENAMES = ["args.yaml", "opt.yaml", "hyp.yaml"]
INTERESTING_KEYS = ["model", "pretrained", "weights", "cfg", "data", "epochs", "name", "imgsz"]


def parse_simple_yaml(path):
    """Minimal key: value YAML-ish parser -- no pyyaml dependency assumed.
    Handles the flat "key: value" lines Ultralytics args.yaml uses. Not a
    general YAML parser; good enough for this file's known shape, and
    anything it can't parse is just skipped (reported, not guessed at)."""
    result = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.strip().startswith("#"):
                    continue
                if ":" not in line:
                    continue
                key, _, value = line.partition(":")
                key = key.strip()
                value = value.strip()
                if value.lower() in ("null", "none", "~", ""):
                    value = None
                elif value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False
                result[key] = value
    except Exception as e:
        result["_parse_error"] = f"{type(e).__name__}: {e}"
    return result


def read_last_results_row(path):
    try:
        with open(path) as f:
            reader = csv.reader(f)
            rows = list(reader)
        if len(rows) < 2:
            return None
        header = [h.strip() for h in rows[0]]
        last = rows[-1]
        return dict(zip(header, last))
    except Exception as e:
        return {"_parse_error": f"{type(e).__name__}: {e}"}


def find_metric(row, *name_fragments):
    """results.csv headers vary by Ultralytics version (e.g.
    'metrics/mAP50(B)' vs 'metrics/mAP50'). Match by substring so this
    doesn't silently miss a value over a formatting difference."""
    if row is None:
        return None
    for k, v in row.items():
        kl = k.lower()
        if all(frag.lower() in kl for frag in name_fragments):
            return v
    return None


def find_run_dirs(root):
    """Recursively find every directory under root containing
    weights/best.pt -- not just direct children of root, since a run
    layout deeper than one level (or a scratch run filed somewhere
    else under the same tree) would otherwise be silently missed."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.basename(dirpath) == "weights" and "best.pt" in filenames:
            run_path = os.path.dirname(dirpath)
            found.append(run_path)
            # don't descend into weights/ itself, nothing more to find there
            dirnames[:] = []
    return sorted(set(found))


def main():
    roots = sys.argv[1:] if len(sys.argv) > 1 else [DEFAULT_ROOT]
    print("=" * 100)
    print(f"  Detector checkpoint discovery: {', '.join(roots)}")
    print("=" * 100)

    run_paths = []
    for root in roots:
        if not os.path.isdir(root):
            print(f"WARNING: {root} not found -- skipping.")
            continue
        run_paths.extend(find_run_dirs(root))

    if not run_paths:
        print("\nNo run directories with weights/best.pt found under any given root.")
        print(f"Usage: python {os.path.basename(__file__)} /path/one [/path/two ...]")
        sys.exit(1)

    run_paths = sorted(set(run_paths))
    print(f"\nFound {len(run_paths)} run(s) with a weights/best.pt (searched recursively).\n")

    rows_for_summary = []

    for run_path in run_paths:
        run_name = os.path.relpath(run_path, os.path.commonpath(roots) if len(roots) > 1 else roots[0])
        best_pt = os.path.join(run_path, "weights", "best.pt")
        mtime = os.path.getmtime(best_pt)
        size_mb = os.path.getsize(best_pt) / 1e6

        cfg = {}
        cfg_file_used = None
        for fname in CONFIG_FILENAMES:
            fpath = os.path.join(run_path, fname)
            if os.path.exists(fpath):
                cfg = parse_simple_yaml(fpath)
                cfg_file_used = fname
                break

        results_path = os.path.join(run_path, "results.csv")
        last_row = read_last_results_row(results_path) if os.path.exists(results_path) else None
        # Explicit two-pass metric extraction (avoids a map50 vs map50-95
        # substring collision -- "map50" is a substring of "map50-95"):
        map50 = None
        map5095 = None
        precision = None
        recall = None
        if last_row:
            for k, v in last_row.items():
                kl = k.lower().replace(" ", "")
                if "map50-95" in kl or "map50_95" in kl:
                    map5095 = v
                elif "map50" in kl:
                    map50 = v
                elif "precision" in kl:
                    precision = v
                elif "recall" in kl:
                    recall = v

        print("-" * 100)
        print(f"RUN: {run_name}")
        print(f"  best.pt        : {size_mb:.1f} MB, modified {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))}")
        if cfg_file_used:
            print(f"  config file    : {cfg_file_used}")
            for key in INTERESTING_KEYS:
                if key in cfg:
                    print(f"    {key:12s}: {cfg[key]}")
            if "_parse_error" in cfg:
                print(f"    PARSE ERROR: {cfg['_parse_error']}")
        else:
            print(f"  config file    : none of {CONFIG_FILENAMES} found in this run dir")
        if last_row:
            if "_parse_error" in last_row:
                print(f"  results.csv    : PARSE ERROR: {last_row['_parse_error']}")
            else:
                print(f"  final mAP50    : {map50}")
                print(f"  final mAP50-95 : {map5095}")
                print(f"  final precision: {precision}")
                print(f"  final recall   : {recall}")
        else:
            print(f"  results.csv    : not found in this run dir")

        rows_for_summary.append({
            "run": run_name, "mtime": mtime, "model_field": cfg.get("model"),
            "pretrained_field": cfg.get("pretrained"), "epochs": cfg.get("epochs"),
            "map50": map50, "map50_95": map5095,
        })

    print("\n" + "=" * 100)
    print("  SUMMARY (sorted newest-first)")
    print("=" * 100)
    print(f"  {'run':<35} {'model field':<18} {'pretrained':<12} {'epochs':<8} {'mAP50':<10} {'mAP50-95':<10}")
    for r in sorted(rows_for_summary, key=lambda x: -x["mtime"]):
        print(f"  {r['run']:<35} {str(r['model_field']):<18} {str(r['pretrained_field']):<12} "
              f"{str(r['epochs']):<8} {str(r['map50']):<10} {str(r['map50_95']):<10}")

    print("\nRead this against what 8B's own numbers were (e.g. from your progress")
    print("summary or phase8b_*.json result files) to identify which three runs")
    print("here are the actual frozen 8B.1/8B.2/8B.3 checkpoints -- a 'model' field")
    print("ending in .pt generally means pretrained-initialized, a 'model' field")
    print("ending in .yaml (architecture-only, no weights) generally means scratch.")


if __name__ == "__main__":
    main()
