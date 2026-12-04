# Step 15B — Phase 3 Extended Metrics (real values from training_log.csv)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset, Image as HFImage
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
import evaluate
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops_Originals'
MODEL_DIR = './results_v4_originals/final_model'
LOG_PATH = './results_v4_originals/training_log.csv'
RESULTS_DIR = './results/phase3_originals_only'
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Parse real training log ---
log_df = pd.read_csv(LOG_PATH)
train_rows = log_df[log_df['loss'].notna()].copy()
eval_rows = log_df[log_df['eval_loss'].notna()].copy()

train_rows['epoch_int'] = train_rows['epoch'].apply(np.ceil)
train_losses_p3 = train_rows.groupby('epoch_int')['loss'].mean().tolist()
val_losses_p3 = eval_rows['eval_loss'].tolist()
val_accuracies_p3 = eval_rows['eval_accuracy'].tolist()
epochs_p3 = range(1, len(val_losses_p3) + 1)

# --- Rebuild dataset/model/processor ---
laser_ds = load_dataset("imagefolder", data_dir=LASER_DIR, drop_labels=False)
laser_ds = laser_ds.cast_column("image", HFImage(decode=True))

laser_folders = sorted(os.listdir(os.path.join(LASER_DIR, 'train')))
laser_hf_to_correct = {idx: int(folder) for idx, folder in enumerate(laser_folders)}

def remap_laser_label(example):
    example['label'] = laser_hf_to_correct[example['label']]
    return example

laser_ds = laser_ds.map(remap_laser_label)

processor = ViTImageProcessor.from_pretrained(MODEL_DIR)
model = ViTForImageClassification.from_pretrained(MODEL_DIR)

def transform_no_aug(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs

laser_test = laser_ds['test'].with_transform(transform_no_aug)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)

trainer_v3 = Trainer(
    model=model,
    args=TrainingArguments(output_dir="./eval_tmp", remove_unused_columns=False),
    processing_class=processor,
    compute_metrics=compute_metrics,
)

class_names = [f"Level {i}" for i in range(11)]

print("\n=== PHASE 3 EXTENDED CLASSIFICATION REPORT ===")
predictions_p3 = trainer_v3.predict(laser_test)
y_pred_p3 = np.argmax(predictions_p3.predictions, axis=1)
y_true_p3 = predictions_p3.label_ids
print("Test accuracy:", predictions_p3.metrics['test_accuracy'])
print(classification_report(y_true_p3, y_pred_p3, target_names=class_names))

plt.figure(figsize=(10, 5))
plt.plot(epochs_p3, val_accuracies_p3, label='Validation Accuracy', marker='o', color='blue')
plt.axhline(y=0.98, color='r', linestyle='--', label='Target (98%)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Phase 3 Extended — Validation Accuracy vs Target')
plt.ylim([0.0, 1.0])
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, 'accuracy_graph_phase3_extended.png'), dpi=150, bbox_inches='tight')

plt.figure(figsize=(10, 5))
plt.plot(epochs_p3, train_losses_p3, label='Training Loss', marker='o', color='blue')
plt.plot(epochs_p3, val_losses_p3, label='Validation Loss', marker='s', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Phase 3 Extended — Training and Validation Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(RESULTS_DIR, 'loss_curve_phase3_extended.png'), dpi=150, bbox_inches='tight')

class_names_full = [f"Soil Moisture Level {i}" for i in range(11)]
plt.figure(figsize=(14, 12))
cm_p3 = confusion_matrix(y_true_p3, y_pred_p3)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_p3, display_labels=class_names_full)
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title('Phase 3 Extended Confusion Matrix — Laser Crop ViT Classifier')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_phase3_extended.png'), dpi=150, bbox_inches='tight')
print("Phase 3 extended metrics saved!")