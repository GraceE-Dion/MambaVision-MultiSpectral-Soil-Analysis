# Step 9c: ViT training, Phase 1 (regularized baseline, no augmentation, 17 epochs)
#
# Written October 19, 2026 to close a known gap: per
# claude/cluster_environment_migration_log.md (Oct 8, 2026), only Phase 2
# (25 epochs, augmented) was ever rerun and verified on the cluster.
# Phase 1 (17 epochs, no augmentation) was never independently executed --
# its 96.5% figure in the manuscript is still the original Kaggle number,
# never reproduced here.
#
# Mirrors 09_vit_training_phase1_phase2.py (Phase 2 config) exactly, with
# two changes:
#   1. No augmentation -- training uses the same plain transform as
#      validation/test (same convention as 13_vit_training_phase3.py's
#      Phase 3 "no augmentation" training).
#   2. num_train_epochs=17, matching the historical Phase 1 configuration.
#
# OPEN ASSUMPTION, flagged for peer review: the historical README records
# Phase 1 as "17 (early stop)" -- i.e. training may have been stopped
# early by some criterion, not run for a fixed 17 epochs by configuration.
# This script does NOT implement early stopping (no EarlyStoppingCallback)
# because the original stopping criterion is not documented anywhere in
# the project. It simply trains for a fixed 17 epochs. If the historical
# run's early-stopping behavior turns out to matter, this is a documented
# deviation, not a silent one.
#
# Saves to a SEPARATE output directory (./results_phase1) so it can never
# collide with or overwrite Phase 2's existing ./results_v3 outputs.

import os
import evaluate
import numpy as np
import pandas as pd
from datasets import load_dataset, Image as HFImage
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
)

MASTER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Soil_Moisture'

# --- Load dataset and remap labels (same convention as Steps 4B/6/8/9) ---
folders = sorted(os.listdir(os.path.join(MASTER_DIR, 'train')))
hf_to_correct = {idx: int(folder) for idx, folder in enumerate(folders)}

raw_ds = load_dataset("imagefolder", data_dir=MASTER_DIR, drop_labels=False)
raw_ds = raw_ds.cast_column("image", HFImage(decode=True))

def remap_label(example):
    example['label'] = hf_to_correct[example['label']]
    return example

raw_ds = raw_ds.map(remap_label)

# --- Processor (Step 7) ---
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')

# --- NO augmentation for Phase 1 -- same transform for train and eval ---
def transform_no_aug(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs

prepared_ds_train = raw_ds['train'].with_transform(transform_no_aug)
prepared_ds_val   = raw_ds['validation'].with_transform(transform_no_aug)
prepared_ds_test  = raw_ds['test'].with_transform(transform_no_aug)

# --- Model (same regularization settings as Phase 2's config) ---
model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224-in21k',
    num_labels=11,
    id2label={i: f"Level {i}" for i in range(11)},
    label2id={f"Level {i}": i for i in range(11)},
    ignore_mismatched_sizes=True,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1
)

# --- Metric ---
metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)

# --- Training Arguments: Phase 1 differs from Phase 2 only in epochs (17 vs 25)
#     and the absence of augmentation (handled above via transform_no_aug) ---
training_args = TrainingArguments(
    output_dir="./results_phase1",
    save_total_limit=1,
    save_strategy="no",
    load_best_model_at_end=False,
    eval_strategy="epoch",
    logging_steps=5,
    num_train_epochs=17,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    metric_for_best_model="accuracy",
    greater_is_better=True,
    remove_unused_columns=False,
    label_smoothing_factor=0.1,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=prepared_ds_train,
    eval_dataset=prepared_ds_val,
    processing_class=processor,
    compute_metrics=compute_metrics,
)

trainer.train()

# Save full training log (real per-epoch loss/accuracy)
log_df = pd.DataFrame(trainer.state.log_history)
log_df.to_csv('./results_phase1/training_log.csv', index=False)

trainer.save_model('./results_phase1/final_model')
processor.save_pretrained('./results_phase1/final_model')
print("Phase 1 model saved to ./results_phase1/final_model")
