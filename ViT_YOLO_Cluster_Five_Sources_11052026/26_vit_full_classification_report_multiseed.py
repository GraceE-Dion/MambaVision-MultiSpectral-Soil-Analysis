# Step 26 (local) = NOT an original Kaggle step. New diagnostic script,
# added October 7, 2026, to close a real gap in 24_vit_metrics_multiseed.py:
# that script computed overall accuracy, macro-F1, balanced accuracy, and
# per-class RECALL only (for Levels 0, 9, 6 specifically, though recall for
# all 11 levels was saved to its CSV). It did NOT compute per-class
# precision or F1, and did NOT save confusion matrices. The peer reviewer's
# Point 3 explicitly asked for "per-class precision, recall, F1" and
# "confusion matrix" — this script produces that, for all 11 classes,
# across all 5 already-trained seeds for both phases. No new training is
# needed; this only re-evaluates the 10 models already saved on disk from
# 22_vit_training_phase4a_multiseed.py / 23_vit_training_phase4b_multiseed.py.
#
# Outputs:
#   - full_classification_report_multiseed.csv: one row per
#     (seed, phase, class_level) with precision, recall, f1, support.
#   - full_classification_report_summary.csv: aggregated mean +/- SD per
#     (phase, class_level) across the 5 seeds, for precision/recall/f1.
#   - confusion_matrices_multiseed.npz: every individual 11x11 confusion
#     matrix (keyed "seed{N}_phase{4A|4B}"), plus a summed confusion matrix
#     per phase ("sum_4A", "sum_4B") for an at-a-glance aggregate view.
#
# Usage on the cluster, after all 10 seed/phase training runs have
# completed (same prerequisite as 24_vit_metrics_multiseed.py):
#   python 26_vit_full_classification_report_multiseed.py

import os
import numpy as np
import pandas as pd
from datasets import load_dataset, Image as HFImage
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
from sklearn.metrics import classification_report, confusion_matrix

LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops'
SEEDS = [42, 123, 456, 789, 1024]
NUM_CLASSES = 11
OUTPUT_PER_RUN_CSV = 'full_classification_report_multiseed.csv'
OUTPUT_SUMMARY_CSV = 'full_classification_report_summary.csv'
OUTPUT_CONFUSION_NPZ = 'confusion_matrices_multiseed.npz'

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
        args=TrainingArguments(output_dir="./eval_tmp_fullreport", remove_unused_columns=False),
        processing_class=processor,
    )
    preds = trainer.predict(test_aug)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids
    return y_true, y_pred


rows = []
confusion_matrices = {}

for seed in SEEDS:
    for phase, model_dir in [
        ('4A', f'./results_v5_seed{seed}/final_model'),
        ('4B', f'./results_v6_seed{seed}/final_model'),
    ]:
        if not os.path.isdir(model_dir):
            print(f"WARNING: {model_dir} not found — skipping seed {seed} / phase {phase}.")
            continue
        print(f"Evaluating seed {seed}, Phase {phase} ({model_dir})...")
        y_true, y_pred = get_predictions(model_dir)

        report = classification_report(
            y_true, y_pred, labels=list(range(NUM_CLASSES)), output_dict=True, zero_division=0
        )
        for level in range(NUM_CLASSES):
            level_report = report[str(level)]
            rows.append({
                'seed': seed,
                'phase': phase,
                'level': level,
                'precision': level_report['precision'],
                'recall': level_report['recall'],
                'f1': level_report['f1-score'],
                'support': level_report['support'],
            })

        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        confusion_matrices[f'seed{seed}_phase{phase}'] = cm

        print(f"  macro avg: precision={report['macro avg']['precision']:.4f} "
              f"recall={report['macro avg']['recall']:.4f} f1={report['macro avg']['f1-score']:.4f}")

per_run_df = pd.DataFrame(rows)
if per_run_df.empty:
    raise SystemExit("No model directories found for any seed — nothing to aggregate. "
                      "Run 22_vit_training_phase4a_multiseed.py / "
                      "23_vit_training_phase4b_multiseed.py for all 5 seeds first.")

per_run_df.to_csv(OUTPUT_PER_RUN_CSV, index=False)
print(f"\nSaved per-run, per-class report: {OUTPUT_PER_RUN_CSV}")

# ── Aggregate: mean +/- SD across seeds, per (phase, class level) ──────────
summary = (
    per_run_df.groupby(['phase', 'level'])[['precision', 'recall', 'f1']]
    .agg(['mean', 'std', 'count'])
    .round(4)
)
summary.to_csv(OUTPUT_SUMMARY_CSV)
print(f"Saved aggregated per-class summary: {OUTPUT_SUMMARY_CSV}")

print("\n=== PER-CLASS SUMMARY (mean ± SD across seeds) ===")
for phase in sorted(per_run_df['phase'].unique()):
    print(f"\nPhase {phase}:")
    sub = per_run_df[per_run_df['phase'] == phase]
    for level in range(NUM_CLASSES):
        level_sub = sub[sub['level'] == level]
        if level_sub.empty:
            continue
        p_mean, p_std = level_sub['precision'].mean(), level_sub['precision'].std()
        r_mean, r_std = level_sub['recall'].mean(), level_sub['recall'].std()
        f_mean, f_std = level_sub['f1'].mean(), level_sub['f1'].std()
        flag = " <-- minority class" if level in (0, 9, 6) else ""
        print(f"  Level {level:2d}: precision={p_mean:.3f}±{p_std:.3f}  "
              f"recall={r_mean:.3f}±{r_std:.3f}  f1={f_mean:.3f}±{f_std:.3f}{flag}")

# ── Confusion matrices: save individually, plus a summed matrix per phase ──
for phase in ['4A', '4B']:
    phase_matrices = [cm for key, cm in confusion_matrices.items() if f'phase{phase}' in key]
    if phase_matrices:
        confusion_matrices[f'sum_{phase}'] = np.sum(phase_matrices, axis=0)

np.savez(OUTPUT_CONFUSION_NPZ, **confusion_matrices)
print(f"\nSaved all individual + summed confusion matrices: {OUTPUT_CONFUSION_NPZ}")
print("(Load with: np.load('confusion_matrices_multiseed.npz'); "
      "keys are 'seed{N}_phase{4A|4B}' and 'sum_4A' / 'sum_4B'.)")

print("\nDone.")
