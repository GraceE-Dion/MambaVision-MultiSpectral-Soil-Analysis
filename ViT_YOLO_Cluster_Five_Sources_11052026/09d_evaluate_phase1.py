# Step 9d: Evaluate Phase 1 model on test set
# Companion to 09c_vit_training_phase1.py, mirroring 09b_evaluate_phase1_phase2.py's
# pattern exactly -- fully self-contained, reloads model from disk.
# Written October 19, 2026 to close the Phase 1 verification gap.

import os
import numpy as np
import evaluate
from datasets import load_dataset, Image as HFImage
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
from sklearn.metrics import classification_report, confusion_matrix

MASTER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Soil_Moisture'
MODEL_DIR = './results_phase1/final_model'

# Rebuild label remap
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

def transform_no_aug(example_batch):
    inputs = processor(images=[img.convert("RGB") for img in example_batch['image']], return_tensors='pt')
    inputs['labels'] = example_batch['label']
    return inputs

prepared_ds_test = raw_ds['test'].with_transform(transform_no_aug)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="./eval_tmp_phase1", remove_unused_columns=False),
    processing_class=processor,
    compute_metrics=compute_metrics,
)

results = trainer.predict(prepared_ds_test)
preds = np.argmax(results.predictions, axis=1)
labels = results.label_ids

print("Phase 1 test accuracy:", results.metrics['test_accuracy'])
print("\nClassification report:")
print(classification_report(labels, preds))
print("\nConfusion matrix:")
print(confusion_matrix(labels, preds))

print("\n=== Comparison to historical Kaggle figure ===")
print("Historical (Kaggle, never cluster-verified until this run): 96.5%")
print(f"Cluster rerun (this run): {results.metrics['test_accuracy']*100:.2f}%")

with open('./results_phase1/test_evaluation.txt', 'w') as f:
    f.write(f"Test accuracy: {results.metrics['test_accuracy']}\n\n")
    f.write("Classification report:\n")
    f.write(classification_report(labels, preds))
    f.write("\nConfusion matrix:\n")
    f.write(str(confusion_matrix(labels, preds)))
    f.write(f"\n\nHistorical Kaggle figure (never cluster-verified before this run): 96.5%\n")
    f.write(f"Cluster rerun: {results.metrics['test_accuracy']*100:.2f}%\n")
