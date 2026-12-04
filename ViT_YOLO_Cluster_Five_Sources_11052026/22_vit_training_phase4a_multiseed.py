# Step 22 (local) = NOT an original Kaggle step. Seed-parameterized copy of
# 16_vit_training_phase4a.py, added per peer review (October 7, 2026) to run
# Phase 4A across 5 matched seeds instead of a single run, so the Phase 4A
# vs Phase 4B comparison can be made with a real estimate of run-to-run
# variance (mean +/- SD) rather than two single numbers.
#
# Everything else is unchanged from 16_vit_training_phase4a.py (including
# the critical label-index-correction fix) — see that file's header for the
# fix history. The only changes here are:
#   1. SEED is read from the command line (sys.argv[1]), not hardcoded.
#   2. transformers.set_seed(SEED) is called before model/dataset setup, so
#      weight init, data shuffling, and augmentation all vary with the seed.
#   3. TrainingArguments(seed=SEED) is set explicitly (belt-and-suspenders —
#      set_seed() already seeds torch/numpy/random, but the Trainer also
#      accepts its own seed and uses it for its internal sampler).
#   4. Output dirs are suffixed with the seed: ./results_v5_seed{SEED}
#      instead of the fixed ./results_v5, so all 5 runs' models and logs
#      are kept side by side rather than overwriting each other.
#
# Usage on the cluster (one seed per invocation):
#   python 22_vit_training_phase4a_multiseed.py 42
#   python 22_vit_training_phase4a_multiseed.py 123
#   python 22_vit_training_phase4a_multiseed.py 456
#   python 22_vit_training_phase4a_multiseed.py 789
#   python 22_vit_training_phase4a_multiseed.py 1024
# Matched seeds per the peer reviewer's suggestion — run the SAME 5 seeds
# for 23_vit_training_phase4b_multiseed.py so each seed pairs a Phase 4A run
# against a Phase 4B run with identical weight init / data order.

import sys
import os
import numpy as np
import pandas as pd
import evaluate
from datasets import load_dataset
from datasets import Image as HFImage
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)
from torchvision import transforms

if len(sys.argv) != 2:
    raise SystemExit("Usage: python 22_vit_training_phase4a_multiseed.py <seed>")
SEED = int(sys.argv[1])
set_seed(SEED)

OUTPUT_DIR = f'./results_v5_seed{SEED}'
LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops'

processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')


def create_fresh_vit():
    """Fresh pretrained checkpoint — called once per run so this seed's
    Phase 4A run does not start from any other run's fine-tuned weights."""
    return ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224-in21k',
        num_labels=11,
        id2label={i: f"Level {i}" for i in range(11)},
        label2id={f"Level {i}": i for i in range(11)},
        ignore_mismatched_sizes=True,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1
    )


# ── Reload Expanded Dataset ────────────────────────────────────────────────
laser_ds_aug = load_dataset(
    "imagefolder",
    data_dir=LASER_DIR,
    drop_labels=False
)
laser_ds_aug = laser_ds_aug.cast_column("image", HFImage(decode=True))
print(f"[seed {SEED}] {laser_ds_aug}")
print(f"[seed {SEED}] Training set expanded to: {laser_ds_aug['train'].num_rows} images")

# Label-index correction fix (unchanged from 16_vit_training_phase4a.py).
laser_folders = sorted(os.listdir(os.path.join(LASER_DIR, 'train')))
laser_hf_to_correct = {idx: int(folder) for idx, folder in enumerate(laser_folders)}

def remap_laser_label(example):
    example['label'] = laser_hf_to_correct[example['label']]
    return example

laser_ds_aug = laser_ds_aug.map(remap_laser_label)

# ── Apply Transforms to Expanded Dataset ───────────────────────────────────
train_augmentation_v2 = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.1
    ),
    transforms.RandomResizedCrop(
        224,
        scale=(0.8, 1.0)
    ),
])


def transform_train_aug(example_batch):
    augmented = [
        train_augmentation_v2(img.convert("RGB"))
        for img in example_batch['image']
    ]
    inputs = processor(images=augmented, return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs


def transform_val(example_batch):
    inputs = processor(
        images=[img.convert("RGB") for img in example_batch['image']],
        return_tensors='pt'
    )
    inputs['labels'] = example_batch['label']
    return inputs


laser_train_aug = laser_ds_aug['train'].with_transform(transform_train_aug)
laser_val_aug   = laser_ds_aug['validation'].with_transform(transform_val)
laser_test_aug  = laser_ds_aug['test'].with_transform(transform_val)

print(f"[seed {SEED}] Expanded dataset transforms ready!")
print(f"[seed {SEED}] Training: {laser_ds_aug['train'].num_rows} images")
print(f"[seed {SEED}] Validation: {laser_ds_aug['validation'].num_rows} images")
print(f"[seed {SEED}] Test: {laser_ds_aug['test'].num_rows} images")

# ── Train ViT on Augmented Laser Crops (Phase 4A), this seed ───────────────
model_v4 = create_fresh_vit()

metric = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)


training_args_v4 = TrainingArguments(
    output_dir=OUTPUT_DIR,
    seed=SEED,
    save_strategy="no",
    eval_strategy="epoch",
    logging_steps=5,
    num_train_epochs=40,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    load_best_model_at_end=False,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    remove_unused_columns=False,
    label_smoothing_factor=0.1,
    save_total_limit=1,
)

trainer_v4 = Trainer(
    model=model_v4,
    args=training_args_v4,
    train_dataset=laser_train_aug,
    eval_dataset=laser_val_aug,
    processing_class=processor,
    compute_metrics=compute_metrics,
)

trainer_v4.train()

# Save training log
log_df = pd.DataFrame(trainer_v4.state.log_history)
log_df.to_csv(f'{OUTPUT_DIR}/training_log.csv', index=False)

# Save final model
trainer_v4.save_model(f'{OUTPUT_DIR}/final_model')
processor.save_pretrained(f'{OUTPUT_DIR}/final_model')
print(f"[seed {SEED}] Phase 4A model saved to {OUTPUT_DIR}/final_model")
