# Step 63 (local) = NOT an original Kaggle step. Gate 3 controlled runner for the
# five-source rerun. Runs the fixed configurations one after another from the
# workspace and keeps a run-status record (peer review request):
#   provenance/run_status.csv   one row per configuration:
#       step, command, status, start_utc, end_utc, exit_code, new_paths, log_file
#   provenance/gate3_logs/<step>.log   full stdout/stderr of every step
#
# Rules:
#   - Must be launched from the workspace root (it refuses otherwise).
#   - A step already recorded as COMPLETED is skipped, so an interrupted run resumes.
#   - A failed step stops the run (no later step starts), so nothing builds on a bad result.
#   - Hyperparameters are not touched; each step is simply the existing script.
#
# Usage, from /data/Grace/ViT_YOLO_5src with the vit_yolo env active:
#   python 63_run_gate3.py --list                       # show the order, run nothing
#   nohup python 63_run_gate3.py --group yolo  > gate3_yolo.log 2>&1 &
#   nohup python 63_run_gate3.py --group vit   > gate3_vit.log  2>&1 &
#   python 63_run_gate3.py --group eval                 # after both training groups finish

import argparse
import csv
import glob
import os
import subprocess
import sys
from datetime import datetime, timezone

SEEDS = [42, 123, 456, 789, 1024]
WS = os.path.dirname(os.path.abspath(__file__))
PROV = os.path.join(WS, "provenance")
STATUS = os.path.join(PROV, "run_status.csv")
LOGS = os.path.join(PROV, "gate3_logs")
FIELDS = ["step", "command", "status", "start_utc", "end_utc", "exit_code", "new_paths", "log_file"]


def py(script, *a):
    return [sys.executable, script, *a]


def best_pt(n):
    found = glob.glob(os.path.join(WS, "**", f"phase{n}_soil_moisture_yolo", "weights", "best.pt"), recursive=True)
    if len(found) != 1:
        raise RuntimeError(f"expected exactly one best.pt for phase {n}, found {found}")
    return found[0]


# (group, step name, command builder)
STEPS = [
    ("yolo", "yolo_phase6_train", lambda: py("32_yolov8_training_phase6.py")),
    ("yolo", "yolo_phase5_train", lambda: py("38_yolov8_training_phase5.py")),
    ("yolo", "yolo_phase7_train", lambda: py("39_yolov8_training_phase7.py")),
    ("vit", "vit_phase1_train", lambda: py("09c_vit_training_phase1.py")),
    ("vit", "vit_phase2_train", lambda: py("09_vit_training_phase1_phase2.py")),
    ("vit", "vit_phase3_train", lambda: py("13_vit_training_phase3.py")),
] + [("vit", f"vit_phase4a_seed{s}_train", (lambda s=s: py("22_vit_training_phase4a_multiseed.py", str(s)))) for s in SEEDS] \
  + [("vit", f"vit_phase4b_seed{s}_train", (lambda s=s: py("23_vit_training_phase4b_multiseed.py", str(s)))) for s in SEEDS] \
  + [
    ("eval", "vit_phase1_eval", lambda: py("09d_evaluate_phase1.py")),
    ("eval", "vit_phase1_phase2_eval", lambda: py("09b_evaluate_phase1_phase2.py")),
    ("eval", "vit_phase1_phase2_metrics", lambda: py("10_metrics_phase1_phase2.py")),
    ("eval", "vit_phase3_metrics", lambda: py("14_vit_metrics_phase3.py")),
    ("eval", "vit_multiseed_metrics", lambda: py("24_vit_metrics_multiseed.py")),
    ("eval", "vit_paired_significance", lambda: py("25_paired_significance_multiseed.py")),
    ("eval", "vit_full_classification_report", lambda: py("26_vit_full_classification_report_multiseed.py")),
    ("eval", "class_weight_audit", lambda: py("20_class_weight_audit.py")),
] + [("eval", f"yolo_phase{n}_eval_by_source",
      (lambda n=n: py("40_yolov8_eval_by_source.py", "--model", best_pt(n), "--yolo_dir", "./Master_YOLO",
                      "--label", f"Phase {n}"))) for n in (5, 6, 7)]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_status():
    if not os.path.exists(STATUS):
        return {}
    with open(STATUS, newline="") as f:
        return {r["step"]: r for r in csv.DictReader(f)}


def write_status(rows):
    with open(STATUS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows.values())


def top_level():
    s = set(os.listdir(WS))
    for sub in ("runs", "yolo_results"):
        d = os.path.join(WS, sub)
        if os.path.isdir(d):
            for dp, dn, _ in os.walk(d):
                depth = dp[len(d):].count(os.sep)
                if depth <= 3:
                    s.update(os.path.relpath(os.path.join(dp, x), WS) for x in dn)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["yolo", "vit", "eval", "all"], default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if os.path.abspath(os.getcwd()) != WS:
        raise SystemExit(f"Run this from the workspace root: cd {WS}")
    if not os.path.isdir(os.path.join(WS, "Master_Laser_Crops")):
        raise SystemExit("Master_Laser_Crops not found here. This is not the five-source workspace.")

    if a.list or not a.group:
        for g, name, _ in STEPS:
            print(f"{g:5s} {name}")
        if not a.group:
            print("\nChoose --group yolo | vit | eval | all")
        return

    os.makedirs(LOGS, exist_ok=True)
    rows = read_status()
    todo = [(g, n, b) for g, n, b in STEPS if a.group in ("all", g)]
    for g, name, build in todo:
        if rows.get(name, {}).get("status") == "COMPLETED":
            print(f"[skip] {name} already COMPLETED")
            continue
        cmd = build()
        log = os.path.join(LOGS, f"{name}.log")
        before = top_level()
        row = {"step": name, "command": " ".join(cmd), "status": "RUNNING", "start_utc": now(),
               "end_utc": "", "exit_code": "", "new_paths": "", "log_file": os.path.relpath(log, WS)}
        rows[name] = row
        write_status(rows)
        print(f"[{row['start_utc']}] START {name}: {row['command']}", flush=True)
        with open(log, "w") as lf:
            rc = subprocess.call(cmd, cwd=WS, stdout=lf, stderr=subprocess.STDOUT)
        row["end_utc"] = now()
        row["exit_code"] = rc
        row["status"] = "COMPLETED" if rc == 0 else "FAILED"
        row["new_paths"] = ";".join(sorted(top_level() - before))
        write_status(rows)
        print(f"[{row['end_utc']}] {row['status']} {name} (exit {rc}) new: {row['new_paths'] or '-'}", flush=True)
        if rc != 0:
            raise SystemExit(f"Stopped: {name} failed. See {row['log_file']}. Send me the last 40 lines.")
    print("Group finished.")


if __name__ == "__main__":
    main()
