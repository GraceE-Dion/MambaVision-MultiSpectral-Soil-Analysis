# Step 10: Metrics Phase 1 and 2 (Loss Curve, Classification Table, Accuracy Table, Confusion Matrix)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset, Image as HFImage
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
import evaluate
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

MASTER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Soil_Moisture'
MODEL_DIR = './results_v3/final_model'
LOG_PATH = './results_v3/training_log.csv'

# --- Parse real training log ---
log_df = pd.read_csv(LOG_PATH)

# Training-step rows have 'loss'; eval rows have 'eval_loss'/'eval_accuracy'
train_rows = log_df[log_df['loss'].notna()].copy()
eval_rows = log_df[log_df['eval_loss'].notna()].copy()

# Average train loss per whole epoch, so it lines up 1:1 with eval rows
train_rows['epoch_int'] = train_rows['epoch'].apply(np.ceil)
train_losses = train_rows.groupby('epoch_int')['loss'].mean().tolist()

val_losses = eval_rows['eval_loss'].tolist()
val_accuracies = eval_rows['eval_accuracy'].tolist()
epochs = range(1, len(val_losses) + 1)

# --- Rebuild dataset/model/processor for test evaluation ---
folders = sorted(os.listdir(os.path.join(MASTER_DIR, 'train')))
hf_to_correct = {idx: int(folder) for idx, folder in enumerate(folders)}

raw_ds = load_dataset("imagefolder", data_dir=MASTER_DIR, drop_labels=False)
raw_ds = raw_ds.cast_column("image", HFImage(decode=True))

def remap_label(example):
    example['label'] = hf_to_correct[example['label']]
    return example

raw_ds = raw_ds.map(remap_label)

processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
model = ViTForImageClassification.from_pretrained(MODEL_DIR)

def transform_val(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs

prepared_ds_test = raw_ds['test'].with_transform(transform_val)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="./eval_tmp", remove_unused_columns=False),
    processing_class=processor,
    compute_metrics=compute_metrics,
)

predictions = trainer.predict(prepared_ds_test)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = predictions.label_ids
class_names = [f"Level {i}" for i in range(11)]

# 1. Classification Report
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true, y_pred, target_names=class_names))

# 2. Accuracy Graph
plt.figure(figsize=(10, 5))
plt.plot(epochs, val_accuracies, label='Validation Accuracy', marker='o', color='blue')
plt.axhline(y=0.98, color='r', linestyle='--', label='Target (98%)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy vs Target')
plt.ylim([0.0, 1.0])
plt.legend()
plt.grid(True)
plt.savefig('./results_v3/accuracy_graph_phase2.png', dpi=150, bbox_inches='tight')
print("Accuracy graph saved!")

# 3. Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_losses, label='Training Loss', marker='o', color='blue')
plt.plot(epochs, val_losses, label='Validation Loss', marker='s', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig('./results_v3/loss_curve_phase2.png', dpi=150, bbox_inches='tight')
print("Loss curve saved!")

# 4. Confusion Matrix
class_names_full = [f"Soil Moisture Level {i}" for i in range(11)]
plt.figure(figsize=(14, 12))
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names_full)
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title('Confusion Matrix — Soil Moisture ViT Classifier')
plt.tight_layout()
plt.savefig('./results_v3/confusion_matrix_phase2.png', dpi=150, bbox_inches='tight')
print("Confusion matrix saved!")