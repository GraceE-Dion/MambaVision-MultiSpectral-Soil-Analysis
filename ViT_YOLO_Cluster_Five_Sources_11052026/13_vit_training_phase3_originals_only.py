# Step 15: Phase 3 Train ViT on Laser Crops (40 epochs, no augmentation)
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

LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops_Originals'

# --- Load laser crop dataset (Step 12 output) ---
laser_ds = load_dataset("imagefolder", data_dir=LASER_DIR, drop_labels=False)
laser_ds = laser_ds.cast_column("image", HFImage(decode=True))

# Correct HuggingFace alphabetical index mismatch
laser_folders = sorted(os.listdir(os.path.join(LASER_DIR, 'train')))
laser_hf_to_correct = {idx: int(folder) for idx, folder in enumerate(laser_folders)}

def remap_laser_label(example):
    example['label'] = laser_hf_to_correct[example['label']]
    return example

laser_ds = laser_ds.map(remap_laser_label)

# --- Processor ---
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')

# No augmentation for Phase 3 — same transform for train and eval
def transform_no_aug(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs

laser_train = laser_ds['train'].with_transform(transform_no_aug)
laser_val   = laser_ds['validation'].with_transform(transform_no_aug)
laser_test  = laser_ds['test'].with_transform(transform_no_aug)

# --- Fresh model ---
model_v3 = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224-in21k',
    num_labels=11,
    id2label={i: f"Level {i}" for i in range(11)},
    label2id={f"Level {i}": i for i in range(11)},
    ignore_mismatched_sizes=True,
    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1
)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)

training_args_v3 = TrainingArguments(
    output_dir="./results_v4_originals",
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

trainer_v3 = Trainer(
    model=model_v3,
    args=training_args_v3,
    train_dataset=laser_train,
    eval_dataset=laser_val,
    processing_class=processor,
    compute_metrics=compute_metrics,
)

trainer_v3.train()

# Save training log
log_df = pd.DataFrame(trainer_v3.state.log_history)
log_df.to_csv('./results_v4_originals/training_log.csv', index=False)

# Save final model
trainer_v3.save_model('./results_v4_originals/final_model')
processor.save_pretrained('./results_v4_originals/final_model')
print("Phase 3 model saved!")