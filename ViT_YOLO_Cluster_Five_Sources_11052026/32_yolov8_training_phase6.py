# Step 32 (local) = cluster-ready version of original Kaggle Step 25 (Phase 6 block).
# ORIGINALLY: VERIFIED ORIGINAL CODE matching the GitHub-saved Phase 6
# training cell exactly -- YOLOv8s, 50 epochs, no augmentation,
# patience=10, on the corrected (Level_X-mapped) Master_YOLO dataset
# built by claude/31_yolov8_dataset_prep_phase6.py.
#
# README/manuscript claim for this configuration: 95.3% mAP50,
# 89.1% inference accuracy (41/46).
#
# UPDATE (October 8, 2026) -- peer review Check B / Refinement C
# resolution: the historical script's `label_smoothing=0.1` argument
# was REMOVED from the .train() call below. `claude/35_ultralytics_
# config_check.py`, run against the installed ultralytics 8.4.171,
# found that `label_smoothing` is deprecated in this version --
# get_cfg() emits "WARNING: 'label_smoothing' is deprecated and will
# be removed in the future" and silently resets the value to None, and
# there is no reference to `label_smoothing` anywhere in the installed
# ultralytics/utils/loss.py. Supplying it would not error, but would
# also not do anything -- a silent no-op that is worse than omitting
# it, because it would misrepresent the executed configuration.
#
# Peer review's decision (October 8, 2026), Option (a): proceed on
# ultralytics 8.4.171 WITHOUT label_smoothing, rather than pinning an
# older ultralytics version (which would reopen the version-pinning
# question Dr. Zhang's October 2, 2026 decision deliberately avoided)
# or writing a custom loss implementation (which would turn this into
# a new experiment, not a migration of the surviving code). The
# surviving Kaggle comment shows the parameter was SUPPLIED
# historically, not that it necessarily affected the historical loss
# -- the original unpinned ultralytics version's behavior is unknown.
# This run is therefore documented as a "re-execution with a
# documented software-compatibility deviation," not a reproduction of
# an identical loss function. The same decision applies to the future
# Phase 7 reconstruction, for consistency.
#
# All other historical parameters (lr0, weight_decay, patience,
# epochs, imgsz, batch) were confirmed by claude/35 to be recognized
# and to take effect correctly in this ultralytics version, and are
# preserved unchanged below.
#
# Per peer review's "one final implementation safeguard": this script
# also records the effective training configuration actually used
# (not just the arguments supplied to .train()), the pretrained
# checkpoint, the random seed, and the installed ultralytics/PyTorch
# versions -- written to a JSON file next to the training output, so
# the run is independently reproducible from its own record.
#
# Usage on the cluster, after claude/31 has produced ./Master_YOLO/data.yaml:
#   python 32_yolov8_training_phase6.py

import os
import json
import random

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

YOLO_DIR = './Master_YOLO'
DATA_YAML = os.path.join(YOLO_DIR, 'data.yaml')
PRETRAINED_CHECKPOINT = 'yolov8s.pt'
SEED = 0  # ultralytics' own default training seed; set explicitly so it's on record

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

model_yolo = YOLO(PRETRAINED_CHECKPOINT)

results = model_yolo.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    name='phase6_soil_moisture_yolo',
    project='./yolo_results',
    exist_ok=True,
    patience=10,
    save=True,
    plots=True,
    device=0,
    workers=2,
    lr0=0.001,
    weight_decay=0.0005,
    # label_smoothing=0.1 intentionally OMITTED -- see header note above.
    val=True,
    seed=SEED,
)

print("Phase 6 YOLOv8 training complete!")
print(f"Best model saved at: {results.save_dir}")
print("Paper claim: 95.3% mAP50. Compare against ./yolo_results/phase6_soil_moisture_yolo/results.csv "
      "and the printed validation metrics above.")

# --- Reproducibility record (peer review's "final implementation safeguard") ---
try:
    effective_args = dict(vars(model_yolo.trainer.args)) if hasattr(model_yolo, 'trainer') else {}
except Exception:
    effective_args = {}

record = {
    'phase': 'Phase 6 — Corrected YOLOv8 (cluster re-execution)',
    'experiment_label': 'Re-execution with documented software-compatibility deviation '
                         '(label_smoothing not applied; see header comment)',
    'pretrained_checkpoint': PRETRAINED_CHECKPOINT,
    'random_seed': SEED,
    'ultralytics_version': ultralytics.__version__,
    'torch_version': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'data_yaml': DATA_YAML,
    'arguments_supplied_to_train': {
        'epochs': 50, 'imgsz': 640, 'batch': 16, 'patience': 10,
        'lr0': 0.001, 'weight_decay': 0.0005, 'seed': SEED,
        'label_smoothing': 'OMITTED (deprecated / no-op in this ultralytics version)',
    },
    'effective_trainer_args': {
        k: str(v) for k, v in effective_args.items()
    } if effective_args else 'unavailable -- model_yolo.trainer.args not accessible after train()',
    'best_model_path': str(results.save_dir) if hasattr(results, 'save_dir') else None,
}

# FIX (October 11, 2026): the record path used to be hardcoded to
# './yolo_results/phase6_soil_moisture_yolo/...', but ultralytics 8.4.171
# nests `project` under a 'runs/<task>/' root automatically -- the real
# weights land at e.g. './runs/detect/yolo_results/phase6_soil_moisture_yolo/'.
# The hardcoded path silently wrote to an empty, wrong directory tree.
# Deriving the path from results.save_dir (what ultralytics itself actually
# used) is correct regardless of that nesting behavior.
record_path = os.path.join(str(results.save_dir), 'reproducibility_record.json')
os.makedirs(os.path.dirname(record_path), exist_ok=True)
with open(record_path, 'w') as f:
    json.dump(record, f, indent=2, default=str)

print(f"Reproducibility record written to: {record_path}")
