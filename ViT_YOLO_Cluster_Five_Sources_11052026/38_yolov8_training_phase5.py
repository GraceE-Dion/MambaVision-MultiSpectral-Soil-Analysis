# Step 38 (local) = NOT an original Kaggle step. Phase 5 training —
# REVISED EXPERIMENTAL DESIGN (locked October 11, 2026, peer review),
# superseding the earlier "reconstruct the pre-correction 902-image
# dataset" approach entirely.
#
# REVISION RATIONALE: the original plan tried to reconstruct Phase 5's
# historical pre-correction dataset (902 images, September sources
# excluded) to match the surviving Kaggle comment as closely as
# possible. Peer review rejected this direction: the purpose of this
# migration is to run scientifically valid, independently executed
# experiments on the cluster, not to recreate historical Kaggle
# annotation errors or omissions. Forcing a comparison against a
# smaller, differently-composed dataset also made Phase 5 not
# meaningfully comparable to Phase 6 and Phase 7.
#
# REVISED DESIGN (locked): Phase 5 is now an INDEPENDENT BASELINE
# REPLICATION of Phase 6 -- same validated, corrected dataset
# (./Master_YOLO, built by claude/31, 717 train / 203 valid / 106
# test, Level_X mapping applied), same architecture (YOLOv8s), same
# pretrained initialization (yolov8s.pt, not Phase 6's trained
# weights), same standard hyperparameters -- but with its OWN random
# seed, independent of Phase 6's. This gives a genuine, interpretable
# comparison: Phase 5 vs. Phase 6 tests baseline repeatability across
# two independent seeds, rather than three nominal phases
# distinguished mainly by which historical notebook-editing artifacts
# survived.
#
# Seed assignment (locked): Phase 6 already completed training with
# SEED=0 (confirmed via its repaired reproducibility_record.json).
# Phase 5 is assigned SEED=1 -- a distinct seed, chosen simply as the
# next integer, so the two baselines are genuinely independent runs.
#
# `label_smoothing` OMITTED, for the same documented reason as Phase 6
# (deprecated / non-functional in the installed ultralytics 8.4.171,
# confirmed by claude/35) -- same decision applied identically across
# all three phases per the locked plan (claude/33 section 8).
#
# The earlier 902-image reconstruction (claude/37_yolov8_dataset_prep_
# phase5.py, building ./Master_YOLO_Phase5) is RETAINED ON DISK as an
# archival artifact documenting what a pre-correction/September-
# excluded reconstruction would have looked like, but it is NOT used
# for this training run.
#
# Result label, per the locked plan (claude/33 section 3, as revised):
# "independently executed baseline replication on the validated,
# corrected dataset" -- historical Kaggle figures (95.5% mAP50,
# 81.25% inference accuracy on 48 images) are retained as provenance
# for comparison, but this run is not described as reproducing them
# under identical conditions, since the dataset composition,
# `label_smoothing` behavior, and random seed all differ from the
# unrecoverable historical configuration.
#
# Usage on the cluster, after claude/31 has produced
# ./Master_YOLO/data.yaml (already done -- this is the same dataset
# Phase 6 trained on):
#   python 38_yolov8_training_phase5.py

import os
import json
import random

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

YOLO_DIR = './Master_YOLO'  # SAME validated, corrected dataset as Phase 6 (not Master_YOLO_Phase5)
DATA_YAML = os.path.join(YOLO_DIR, 'data.yaml')
PRETRAINED_CHECKPOINT = 'yolov8s.pt'
SEED = 1  # Phase 5's own independent seed -- Phase 6 used SEED=0; distinct by design

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not os.path.exists(DATA_YAML):
    raise SystemExit(
        f"{DATA_YAML} not found. Phase 5 now trains on the same dataset as Phase 6 -- "
        f"run claude/31_yolov8_dataset_prep_phase6.py first if it hasn't already been run."
    )

model_yolo = YOLO(PRETRAINED_CHECKPOINT)

results = model_yolo.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    name='phase5_soil_moisture_yolo',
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

print("Phase 5 (revised design) YOLOv8 training complete!")
print(f"Best model saved at: {results.save_dir}")
print("This is an INDEPENDENT BASELINE REPLICATION of Phase 6 -- same dataset "
      "(./Master_YOLO, 717/203/106), same architecture and hyperparameters, "
      "independent seed (SEED=1 vs. Phase 6's SEED=0), independent initialization "
      "from yolov8s.pt. Compare against Phase 6's results.csv and validation metrics "
      "for a baseline-repeatability reading. Historical claim (different dataset "
      "composition and evaluation procedure, not a matched comparison): 95.5% mAP50, "
      "81.25% inference accuracy (39/48).")

# --- Reproducibility record (same pattern as claude/32/claude/39; derives the path
# from results.save_dir rather than a hardcoded guess, per the Oct 11 path-nesting fix) ---
try:
    effective_args = dict(vars(model_yolo.trainer.args)) if hasattr(model_yolo, 'trainer') else {}
except Exception:
    effective_args = {}

record = {
    'phase': 'Phase 5 — Independent Baseline Replication (revised design, cluster execution)',
    'experiment_label': 'Independently executed baseline replication on the validated, '
                         'corrected dataset (./Master_YOLO, same as Phase 6), with its own '
                         'random seed; not a reconstruction of the historical pre-correction '
                         'dataset or an exact reproduction of the original Kaggle run',
    'pretrained_checkpoint': PRETRAINED_CHECKPOINT,
    'random_seed': SEED,
    'paired_phase6_seed': 0,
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

record_path = os.path.join(str(results.save_dir), 'reproducibility_record.json')
os.makedirs(os.path.dirname(record_path), exist_ok=True)
with open(record_path, 'w') as f:
    json.dump(record, f, indent=2, default=str)

print(f"Reproducibility record written to: {record_path}")
