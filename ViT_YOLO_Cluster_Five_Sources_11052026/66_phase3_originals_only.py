# Step 66 (local) = NOT an original Kaggle step. Supplementary run for the five-source
# rerun: Phase 3 (laser crops, "no augmentation") trained on the ORIGINAL crops only.
#
# WHY: script 13 loads the whole Master_Laser_Crops directory. That directory now also
# holds the noise-augmented training copies (_aug_gaussian / _aug_saltpepper), so the
# Phase 3 run in the rerun trained on 1,896 images (632 originals + 1,264 augmented),
# not on the 632 originals the "no augmentation" label implies. In the original phase
# order, Phase 3 ran before the noise copies existed. This run restores that condition.
#
# WHAT IT DOES (from the workspace root, original Phase 3 results are NOT touched):
#   1. Builds Master_Laser_Crops_Originals/ (symlinks to the non-augmented crops only,
#      same splits) and checks it holds exactly 632 / 180 / 90 images.
#   2. Writes patched copies of 13 and 14 that differ from the originals only in
#      the dataset folder and the output folders (results_v4 -> results_v4_originals,
#      results/phase3_vit_training -> results/phase3_originals_only). Hyperparameters
#      are untouched.
#   3. Runs them in order and appends two rows to provenance/run_status.csv.
#
# Usage, from /data/Grace/ViT_YOLO_5src with the vit_yolo env active:
#   cp ../path/to/66_phase3_originals_only.py .   (copy it into the workspace first)
#   nohup python 66_phase3_originals_only.py > phase3_originals.log 2>&1 &

import csv
import os
import subprocess
import sys
from datetime import datetime, timezone

WS = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(WS, "Master_Laser_Crops")
DST = os.path.join(WS, "Master_Laser_Crops_Originals")
STATUS = os.path.join(WS, "provenance", "run_status.csv")
LOGS = os.path.join(WS, "provenance", "gate3_logs")
FIELDS = ["step", "command", "status", "start_utc", "end_utc", "exit_code", "new_paths", "log_file"]
EXPECT = {"train": 632, "validation": 180, "test": 90}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_dataset():
    counts = {}
    for split in os.listdir(SRC):
        sp = os.path.join(SRC, split)
        if not os.path.isdir(sp) or split not in EXPECT:
            continue
        n = 0
        for lvl in os.listdir(sp):
            lp = os.path.join(sp, lvl)
            if not os.path.isdir(lp):
                continue
            os.makedirs(os.path.join(DST, split, lvl), exist_ok=True)
            for f in os.listdir(lp):
                if "_aug_" in f or not f.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                os.symlink(os.path.join(lp, f), os.path.join(DST, split, lvl, f))
                n += 1
        counts[split] = n
    if counts != EXPECT:
        sys.exit(f"Originals-only dataset has {counts}, expected {EXPECT}. Stopping.")
    print(f"Master_Laser_Crops_Originals built: {counts}")


def patched_copy(src_name, out_name, replacements):
    text = open(os.path.join(WS, src_name), newline="").read()
    for old, new in replacements:
        if old not in text:
            sys.exit(f"{src_name}: expected text not found: {old!r}. Stopping.")
        text = text.replace(old, new)
    with open(os.path.join(WS, out_name), "w", newline="") as f:
        f.write(text)
    print(f"Wrote {out_name}")


def append_row(row):
    new = not os.path.exists(STATUS)
    with open(STATUS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run(step, script):
    log = os.path.join(LOGS, f"{step}.log")
    cmd = [sys.executable, script]
    row = {"step": step, "command": " ".join(cmd), "start_utc": now(), "end_utc": "", "exit_code": "",
           "new_paths": "", "log_file": os.path.relpath(log, WS), "status": ""}
    print(f"[{row['start_utc']}] START {step}", flush=True)
    with open(log, "w") as lf:
        rc = subprocess.call(cmd, cwd=WS, stdout=lf, stderr=subprocess.STDOUT)
    row.update(end_utc=now(), exit_code=rc, status="COMPLETED" if rc == 0 else "FAILED")
    append_row(row)
    print(f"[{row['end_utc']}] {row['status']} {step} (exit {rc})", flush=True)
    if rc != 0:
        sys.exit(f"{step} failed. See {row['log_file']}")


def main():
    if os.path.abspath(os.getcwd()) != WS:
        sys.exit(f"Run this from the workspace root: cd {WS}")
    if not os.path.isdir(SRC):
        sys.exit("Master_Laser_Crops not found here.")
    if os.path.exists(DST) or os.path.exists(os.path.join(WS, "results_v4_originals")):
        sys.exit("Originals-only outputs already exist. Remove nothing; ask before re-running.")
    os.makedirs(LOGS, exist_ok=True)
    build_dataset()
    patched_copy("13_vit_training_phase3.py", "13_vit_training_phase3_originals_only.py",
                 [("Master_Laser_Crops'", "Master_Laser_Crops_Originals'"),
                  ("results_v4", "results_v4_originals")])
    patched_copy("14_vit_metrics_phase3.py", "14_vit_metrics_phase3_originals_only.py",
                 [("Master_Laser_Crops'", "Master_Laser_Crops_Originals'"),
                  ("results_v4", "results_v4_originals"),
                  ("./results/phase3_vit_training", "./results/phase3_originals_only")])
    run("vit_phase3_originals_only_train", "13_vit_training_phase3_originals_only.py")
    run("vit_phase3_originals_only_metrics", "14_vit_metrics_phase3_originals_only.py")
    print("Done. Results: provenance/gate3_logs/vit_phase3_originals_only_metrics.log")


if __name__ == "__main__":
    main()
