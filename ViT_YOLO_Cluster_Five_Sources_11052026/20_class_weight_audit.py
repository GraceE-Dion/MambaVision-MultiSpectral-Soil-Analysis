# Step 20 (local) = NOT an original Kaggle step. New diagnostic script,
# added per peer review (October 6, 2026) before running any multi-seed
# Phase 4A/4B experiments.
#
# Purpose: verify, from the actual corrected dataset on disk, which classes
# Phase 4B's inverse-frequency weighting really targets, and confirm the
# weight vector lines up with the correct class identities. The README
# states Phase 4B targeted Levels 2, 4, 6 — given the alphabetical
# label-index bug just found in this exact pipeline (see
# claude/cluster_migration_results_log.md and
# claude/peer_review_phase4_notes.md), that claim should not be trusted
# until checked against real numbers.
#
# This script reads folder names directly off disk rather than going
# through HuggingFace's imagefolder loader, so it is NOT affected by the
# alphabetical label-index bug: the bug was in how `datasets` assigns
# integer indices internally (0, 1, 2... assigned by sorting folder names
# as text), not in the folder names themselves. Folder names under
# LASER_DIR/train are the true class identities ("0" through "10"), so
# counting files per folder here is ground truth regardless of that bug.
#
# "Original" vs "augmented" count: 15_noise_augmentation.py writes two
# augmented copies per original image directly into train/<class>/, with
# "_aug_" in the filename (and is idempotent — skips files that already
# exist). So: original count = files WITHOUT "_aug_" in the name;
# augmented (total) count = all files in the folder.
#
# Weight formula matches 17_vit_training_phase4b.py exactly:
#   class_weights[c] = total / (num_classes * class_counts[c])
# computed here from the augmented (actual training-time) counts, same as
# the training script does via Counter() over laser_ds_aug['train'].

import os
import csv

LASER_DIR = '/data/Grace/ViT_YOLO_5src/Master_Laser_Crops'
TRAIN_DIR = os.path.join(LASER_DIR, 'train')
OUTPUT_CSV = 'class_weight_audit.csv'

NUM_CLASSES = 11

original_counts = {}
augmented_counts = {}

class_folders = sorted(os.listdir(TRAIN_DIR), key=lambda x: int(x))

for folder in class_folders:
    level = int(folder)
    folder_path = os.path.join(TRAIN_DIR, folder)
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
    original_files = [f for f in files if '_aug_' not in f]
    original_counts[level] = len(original_files)
    augmented_counts[level] = len(files)

total_original = sum(original_counts.values())
total_augmented = sum(augmented_counts.values())

# Inverse-frequency weights, computed the same way 17_vit_training_phase4b.py
# computes them at training time (from the augmented/actual training counts).
class_weights = {
    level: total_augmented / (NUM_CLASSES * augmented_counts[level])
    for level in augmented_counts
}

print(f"{'Level':<8}{'Original n':<14}{'Augmented n':<14}{'Phase 4B weight':<18}")
print("-" * 54)
rows = []
for level in sorted(augmented_counts.keys()):
    orig_n = original_counts[level]
    aug_n = augmented_counts[level]
    weight = class_weights[level]
    print(f"{level:<8}{orig_n:<14}{aug_n:<14}{weight:<18.4f}")
    rows.append({
        'level': level,
        'original_train_n': orig_n,
        'augmented_train_n': aug_n,
        'phase4b_weight': round(weight, 6),
    })

print("-" * 54)
print(f"{'Total':<8}{total_original:<14}{total_augmented:<14}")

# Sanity checks worth reading before trusting the table:
print()
print("Sanity checks:")
print(f"- Augmented/original ratio should be ~3.0 if every original image got exactly 2 augmented copies: "
      f"{total_augmented / total_original:.3f}")
ratios = [augmented_counts[l] / original_counts[l] for l in augmented_counts if original_counts[l] > 0]
if ratios and (max(ratios) - min(ratios) > 0.1):
    print(f"- WARNING: per-class augmented/original ratios are NOT uniform (min {min(ratios):.2f}, max {max(ratios):.2f}). "
          f"This means relative class imbalance may have shifted during augmentation, not just scaled up — "
          f"check 15_noise_augmentation.py's idempotency logic for a possible partial/uneven rerun.")
else:
    print("- Per-class augmented/original ratios are uniform (as expected if every image got exactly 2 copies).")

# Identify the 3 smallest and 3 largest classes by augmented count, since
# that's what the weighting actually responds to.
sorted_by_count = sorted(augmented_counts.items(), key=lambda kv: kv[1])
smallest_3 = sorted_by_count[:3]
largest_3 = sorted_by_count[-3:]
print(f"- 3 smallest classes (highest weight): {[f'Level {l} (n={n})' for l, n in smallest_3]}")
print(f"- 3 largest classes (lowest weight): {[f'Level {l} (n={n})' for l, n in largest_3]}")
print("  Compare this against the README's claim that Phase 4B targets Levels 2, 4, 6.")

with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['level', 'original_train_n', 'augmented_train_n', 'phase4b_weight'])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {OUTPUT_CSV}")