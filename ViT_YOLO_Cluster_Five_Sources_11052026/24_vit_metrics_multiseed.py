# Step 24 (local) = NOT an original Kaggle step. New diagnostic/aggregation
# script, added per peer review (October 7, 2026), to run AFTER all 10
# models (5 seeds x Phase 4A/4B) from 22_vit_training_phase4a_multiseed.py
# and 23_vit_training_phase4b_multiseed.py have finished training.
#
# For each seed, loads both phases' final models, runs them on the same
# held-out test set, and computes the full metrics panel the reviewer
# asked for (not just overall accuracy):
#   - overall accuracy
#   - macro-F1
#   - balanced accuracy (= macro recall)
#   - per-class recall, with Levels 0, 9, 6 called out specifically — these
#     are the REAL minority classes per 20_class_weight_audit.py's
#     confirmed results, NOT the README's "Levels 2, 4, 6" (that claim was
#     checked and found wrong — see claude/peer_review_phase4_notes.md).
# Then aggregates across the 5 seeds per phase: mean +/- SD for every
# metric above, which is what actually answers the reviewer's question
# (does Phase 4B's weighted loss help, on average, across independent
# random inits/data orders — not just in one lucky/unlucky run).
#
# This script does NOT touch the test set for any seed/hyperparameter
# selection — it only evaluates already-trained, already-finalized models.
#
# Usage on the cluster, after all 10 training runs have completed:
#   python 24_vit_metrics_multiseed.py

import os
import numpy as np
import pandas as pd
from datasets import load_dataset, Image as HFImage
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score, confusion_matrix

LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops'
SEEDS = [42, 123, 456, 789, 1024]
MINORITY_LEVELS = [0, 9, 6]  # confirmed real minority classes (not README's "2, 4, 6")
NUM_CLASSES = 11
OUTPUT_CSV = 'multiseed_metrics_panel.csv'
OUTPUT_SUMMARY_CSV = 'multiseed_metrics_summary.csv'

# ── Load test set once, same correction as training scripts ───────────────
laser_ds = load_dataset("imagefolder", data_dir=LASER_DIR, drop_labels=False)
laser_ds = laser_ds.cast_column("image", HFImage(decode=True))

laser_folders = sorted(os.listdir(os.path.join(LASER_DIR, 'train')))
laser_hf_to_correct = {idx: int(folder) for idx, folder in enumerate(laser_folders)}

def remap_laser_label(example):
    example['label'] = laser_hf_to_correct[example['label']]
    return example

laser_ds = laser_ds.map(remap_laser_label)
test_set = laser_ds['test']


def transform_no_aug(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs


def get_predictions(model_dir):
    global processor
    processor = ViTImageProcessor.from_pretrained(model_dir)
    model = ViTForImageClassification.from_pretrained(model_dir)
    test_aug = test_set.with_transform(transform_no_aug)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="./eval_tmp_multiseed", remove_unused_columns=False),
        processing_class=processor,
    )
    preds = trainer.predict(test_aug)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids
    return y_true, y_pred


def compute_panel(y_true, y_pred):
    acc = (y_pred == y_true).mean()
    macro_f1 = f1_score(y_true, y_pred, average='macro', labels=list(range(NUM_CLASSES)), zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    per_class_recall = recall_score(
        y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    panel = {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'balanced_accuracy': bal_acc,
    }
    for lvl in range(NUM_CLASSES):
        panel[f'recall_level_{lvl}'] = per_class_recall[lvl]
    return panel


rows = []
for seed in SEEDS:
    for phase, model_dir in [
        ('4A', f'./results_v5_seed{seed}/final_model'),
        ('4B', f'./results_v6_seed{seed}/final_model'),
    ]:
        if not os.path.isdir(model_dir):
            print(f"WARNING: {model_dir} not found — skipping seed {seed} / phase {phase}. "
                  f"Run the matching training script for this seed first.")
            continue
        print(f"Evaluating seed {seed}, Phase {phase} ({model_dir})...")
        y_true, y_pred = get_predictions(model_dir)
        panel = compute_panel(y_true, y_pred)
        panel['seed'] = seed
        panel['phase'] = phase
        rows.append(panel)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        print(f"  accuracy={panel['accuracy']:.4f}  macro_f1={panel['macro_f1']:.4f}  "
              f"balanced_accuracy={panel['balanced_accuracy']:.4f}")
        print(f"  Minority-class recall (Levels {MINORITY_LEVELS}): "
              + ", ".join(f"L{l}={panel[f'recall_level_{l}']:.3f}" for l in MINORITY_LEVELS))

panel_df = pd.DataFrame(rows)
if panel_df.empty:
    raise SystemExit("No model directories found for any seed — nothing to aggregate. "
                      "Run 22_vit_training_phase4a_multiseed.py / "
                      "23_vit_training_phase4b_multiseed.py for all 5 seeds first.")

panel_df = panel_df[['seed', 'phase', 'accuracy', 'macro_f1', 'balanced_accuracy'] +
                     [f'recall_level_{l}' for l in range(NUM_CLASSES)]]
panel_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved per-seed, per-phase panel: {OUTPUT_CSV}")

# ── Aggregate: mean +/- SD across seeds, per phase ─────────────────────────
metric_cols = ['accuracy', 'macro_f1', 'balanced_accuracy'] + [f'recall_level_{l}' for l in range(NUM_CLASSES)]
summary = panel_df.groupby('phase')[metric_cols].agg(['mean', 'std', 'count']).round(4)
summary.to_csv(OUTPUT_SUMMARY_CSV)
print(f"Saved aggregated summary: {OUTPUT_SUMMARY_CSV}")

print("\n=== SUMMARY (mean ± SD across seeds) ===")
for phase in sorted(panel_df['phase'].unique()):
    sub = panel_df[panel_df['phase'] == phase]
    n = len(sub)
    print(f"\nPhase {phase} (n={n} seeds):")
    for col in ['accuracy', 'macro_f1', 'balanced_accuracy']:
        print(f"  {col:20s}: {sub[col].mean():.4f} +/- {sub[col].std():.4f}")
    print(f"  Minority-class recall (Levels {MINORITY_LEVELS}):")
    for lvl in MINORITY_LEVELS:
        col = f'recall_level_{lvl}'
        print(f"    Level {lvl:2d}: {sub[col].mean():.4f} +/- {sub[col].std():.4f}")

print("\nNote: this script only reports descriptive mean +/- SD per phase. It does NOT "
      "run a paired significance test across seeds (e.g. a paired t-test on matched-seed "
      "accuracy differences) — that is a natural next step once all 5 seed-pairs are in, "
      "but is left as a separate explicit step so no test is run on partial data.")

print("\nDone.")
