# Step 39 (local) = NOT an original Kaggle step. Phase 7 training
# RECONSTRUCTION, built per the locked Phase 5/6/7 Migration Plan
# (claude/33_phase5_6_7_migration_plan.md), section 4 step 4.
#
# Phase 7's original executable code does not survive -- the GitHub-
# saved script's Phase 7 ".train()" call is byte-identical to Phase
# 6's, and the augmentation parameters below exist only as an INERT
# COMMENT beneath it, never actually passed to .train(). Only the
# header comment documents what was intended and found:
#   "Hypothesis: aggressive hue shift (hsv_h=0.5) would simulate IR
#   laser color and improve soil_moisture_stir_september
#   classification. Result: 93.7% mAP50, 86.9% inference accuracy
#   (40/46) -- worse than Phase 6. Conclusion: hue-shift augmentation
#   degraded high moisture level discrimination (Levels 8, 9, 10)
#   without improving IR laser detection... Phase 7 augmentation
#   parameters (negative finding -- did not improve over Phase 6):
#   patience=20, hsv_h=0.5, hsv_s=0.5, hsv_v=0.4, fliplr=0.5,
#   flipud=0.3, mosaic=1.0, mixup=0.2."
#
# Per the locked plan, this reconstruction:
#   - Reuses Phase 6's ALREADY-VALIDATED dataset (./Master_YOLO, built
#     by claude/31, confirmed clean by claude/34) -- Phase 7 is not a
#     separate dataset, only a separate augmentation configuration.
#   - Changes ONLY the documented augmentation and patience parameters
#     relative to Phase 6; all other hyperparameters (epochs, imgsz,
#     batch, lr0, weight_decay) are unchanged from Phase 6.
#   - OMITS `label_smoothing`, per the locked plan's section 8
#     decision, applied identically to Phase 6 and Phase 7: deprecated
#     / non-functional in the installed ultralytics 8.4.171 (confirmed
#     by claude/35), so supplying it would be a silent no-op.
#   - Refinement C (pass/fail compatibility gate): claude/35 already
#     confirmed, against the actual installed ultralytics 8.4.171, that
#     every one of these augmentation parameters (hsv_h, hsv_s, hsv_v,
#     fliplr, flipud, mosaic, mixup, patience) IS a recognized config
#     key whose override correctly takes effect (see
#     cluster_migration_results_log.md's Check B section for the full
#     per-parameter result). The gate is therefore already satisfied;
#     this script does not need to repeat that check before running.
#   - Its own distinct, immutable output directory
#     (phase7_soil_moisture_yolo).
#   - Writes the same reproducibility_record.json pattern as Phase 6/5.
#
# Result label, per the locked plan (section 3): "reconstruction and
# replication of the documented augmentation configuration" -- NOT a
# reproduction of the original code.
#
# Per the locked plan's September-evaluation addendum (section 9):
# once this finishes, Phase 6 and Phase 7 must be evaluated on the
# SAME held-out soil_moisture_september / soil_moisture_stir_september
# test images and compared -- that evaluation is a separate script, not
# part of this training run.
#
# Usage on the cluster, after claude/31 has produced
# ./Master_YOLO/data.yaml (Phase 6's dataset -- already validated):
#   python 39_yolov8_training_phase7.py

import os
import json
import random

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

YOLO_DIR = './Master_YOLO'  # Phase 6's validated dataset, reused as-is
DATA_YAML = os.path.join(YOLO_DIR, 'data.yaml')
PRETRAINED_CHECKPOINT = 'yolov8s.pt'
SEED = 0  # matches claude/32 and claude/38's seed choice, for consistency

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not os.path.exists(DATA_YAML):
    raise SystemExit(
        f"{DATA_YAML} not found. Phase 7 reuses Phase 6's dataset -- run "
        f"claude/31_yolov8_dataset_prep_phase6.py first if it hasn't already been run."
    )

model_yolo = YOLO(PRETRAINED_CHECKPOINT)

results = model_yolo.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    name='phase7_soil_moisture_yolo',
    project='./yolo_results',
    exist_ok=True,
    patience=20,          # documented Phase 7 deviation from Phase 6's patience=10
    save=True,
    plots=True,
    device=0,
    workers=2,
    lr0=0.001,
    weight_decay=0.0005,
    # label_smoothing=0.1 intentionally OMITTED -- see header note above.
    hsv_h=0.5,
    hsv_s=0.5,
    hsv_v=0.4,
    fliplr=0.5,
    flipud=0.3,
    mosaic=1.0,
    mixup=0.2,
    val=True,
    seed=SEED,
)

print("Phase 7 YOLOv8 training complete!")
print(f"Best model saved at: {results.save_dir}")
print("Paper claim (historically reported, pending validation): 93.7% mAP50, "
      "86.9% inference accuracy (40/46) -- a NEGATIVE finding relative to Phase 6. "
      "Compare against ./yolo_results/phase7_soil_moisture_yolo/results.csv and the "
      "printed validation metrics above. Next step per the locked plan's September "
      "addendum: evaluate Phase 6 and Phase 7 on the same held-out September test "
      "images and report performance separately, not just overall mAP50.")

# --- Reproducibility record (same pattern as claude/32 and claude/38) ---
try:
    effective_args = dict(vars(model_yolo.trainer.args)) if hasattr(model_yolo, 'trainer') else {}
except Exception:
    effective_args = {}

record = {
    'phase': 'Phase 7 — Aggressive Augmentation (cluster reconstruction)',
    'experiment_label': 'Reconstruction and replication of the documented augmentation '
                         'configuration (Phase 6 dataset reused; label_smoothing not '
                         'applied; see header comment)',
    'pretrained_checkpoint': PRETRAINED_CHECKPOINT,
    'random_seed': SEED,
    'ultralytics_version': ultralytics.__version__,
    'torch_version': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'data_yaml': DATA_YAML,
    'arguments_supplied_to_train': {
        'epochs': 50, 'imgsz': 640, 'batch': 16, 'patience': 20,
        'lr0': 0.001, 'weight_decay': 0.0005, 'seed': SEED,
        'hsv_h': 0.5, 'hsv_s': 0.5, 'hsv_v': 0.4,
        'fliplr': 0.5, 'flipud': 0.3, 'mosaic': 1.0, 'mixup': 0.2,
        'label_smoothing': 'OMITTED (deprecated / no-op in this ultralytics version)',
    },
    'effective_trainer_args': {
        k: str(v) for k, v in effective_args.items()
    } if effective_args else 'unavailable -- model_yolo.trainer.args not accessible after train()',
    'best_model_path': str(results.save_dir) if hasattr(results, 'save_dir') else None,
}

# FIX (October 11, 2026, carried over from claude/32): deriving the record
# path from results.save_dir (what ultralytics itself actually used) is
# correct even with ultralytics 8.4.171's 'runs/<task>/' auto-nesting of the
# `project` argument -- a hardcoded path here would silently miss the real
# output directory, as it did for Phase 6's claude/32 before this fix.
record_path = os.path.join(str(results.save_dir), 'reproducibility_record.json')
os.makedirs(os.path.dirname(record_path), exist_ok=True)
with open(record_path, 'w') as f:
    json.dump(record, f, indent=2, default=str)

print(f"Reproducibility record written to: {record_path}")
