# Step 69 (local) = NOT an original Kaggle step. Read-only leakage check for the
# whole-image ViT dataset (five-source rerun).
#
# QUESTION: does the 100% whole-image test accuracy reflect near-duplicate images
# (for example consecutive frames from one capture session) that sit in different
# splits?
#
# METHOD (no model, no GPU, nothing written inside the dataset):
#   1. Exact duplicates: SHA-256 of every file; any hash present in more than one split.
#   2. Near duplicates: a 256-bit difference hash (dHash, 17x16 grayscale) for every
#      image. For each test image, the nearest TRAIN image by Hamming distance is found.
#      The same is done for each validation image.
#   3. Reports, per split and per source dataset: how many test images have a train
#      image within 10, 20 and 40 bits, how often that nearest train image has the same
#      moisture level, and the accuracy of a 1-nearest-neighbour label rule using only
#      the hash (a crude "could a trivial lookup reach this accuracy" reference).
#
# It does not decide whether leakage inflated the result; it reports what is measurable.
# A distance of 0 to 10 bits out of 256 means visually near-identical images.
#
# Usage, from /data/Grace/ViT_YOLO_5src with the vit_yolo env active:
#   python 69_leakage_check.py
#   python 69_leakage_check.py --data ./Master_Laser_Crops_Originals    # laser-region input

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

SOURCES = sorted([
    "soil-moisture-v4", "soil-moisture-v4-ir", "soil-moisture-v4-uv", "soil-moisture-ir",
    "soil-moisture-5sagf", "soil_moisture_september", "soil_moisture_stir_september",
], key=len, reverse=True)
IMG_EXT = (".jpg", ".jpeg", ".png")
SPLIT_NAMES = {"train": "train", "validation": "validation", "valid": "validation", "val": "validation",
               "test": "test"}
THRESHOLDS = (10, 20, 40)


def source_of(name):
    for s in SOURCES:
        if name.startswith(s + "_"):
            return s
    return "UNKNOWN"


def dhash(path, size=16):
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()  # 256 booleans


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(root):
    recs = []
    for sd in sorted(os.listdir(root)):
        split = SPLIT_NAMES.get(sd)
        sp = os.path.join(root, sd)
        if split is None or not os.path.isdir(sp):
            continue
        for lvl in sorted(os.listdir(sp)):
            lp = os.path.join(sp, lvl)
            if not os.path.isdir(lp):
                continue
            try:
                level = int(lvl)
            except ValueError:
                continue
            for f in sorted(os.listdir(lp)):
                if f.lower().endswith(IMG_EXT) and "_aug_" not in f:
                    recs.append({"split": split, "level": level, "file": f, "source": source_of(f),
                                 "path": os.path.join(lp, f)})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./Master_Soil_Moisture")
    ap.add_argument("--out", default="./leakage_check")
    a = ap.parse_args()
    if not os.path.isdir(a.data):
        sys.exit(f"Dataset not found: {a.data}")
    os.makedirs(a.out, exist_ok=True)

    recs = load(a.data)
    print(f"Loaded {len(recs)} original images from {a.data}: "
          + ", ".join(f"{s} {sum(1 for r in recs if r['split'] == s)}" for s in ("train", "validation", "test")))
    for r in recs:
        r["hash"] = dhash(r["path"])
        r["sha"] = sha(r["path"])

    lines = []

    def say(t=""):
        print(t)
        lines.append(t)

    # 1. exact duplicates across splits
    by_sha = defaultdict(list)
    for r in recs:
        by_sha[r["sha"]].append(r)
    cross = [v for v in by_sha.values() if len({x["split"] for x in v}) > 1]
    say("\n=== 1. Exact duplicates (identical bytes) across splits ===")
    say(f"  groups spanning more than one split: {len(cross)}")
    for g in cross[:10]:
        say("   - " + "; ".join(f"{x['split']}/{x['file']}" for x in g))

    # 2. nearest train neighbour for test and validation images
    train = [r for r in recs if r["split"] == "train"]
    T = np.stack([r["hash"] for r in train])
    rows = []
    for split in ("test", "validation"):
        for r in [x for x in recs if x["split"] == split]:
            d = (T != r["hash"]).sum(axis=1)
            i = int(d.argmin())
            n = train[i]
            rows.append({"split": split, "file": r["file"], "source": r["source"], "level": r["level"],
                         "nearest_train": n["file"], "nearest_source": n["source"], "nearest_level": n["level"],
                         "bits": int(d[i]), "same_level": int(n["level"] == r["level"]),
                         "same_source": int(n["source"] == r["source"])})

    def summarize(sub, title):
        say(f"\n--- {title} (n={len(sub)}) ---")
        if not sub:
            return
        bits = np.array([r["bits"] for r in sub])
        say(f"  nearest-train distance (bits of 256): median {np.median(bits):.0f}, min {bits.min()}, max {bits.max()}")
        for t in THRESHOLDS:
            hit = [r for r in sub if r["bits"] <= t]
            agree = sum(r["same_level"] for r in hit)
            say(f"  within {t:>2d} bits: {len(hit):>3d} of {len(sub)} ({100 * len(hit) / len(sub):.1f}%)"
                + (f"; same moisture level as the nearest train image in {agree} of {len(hit)}" if hit else ""))
        acc = sum(r["same_level"] for r in sub)
        say(f"  1-nearest-neighbour label rule (hash only, all images): {acc} of {len(sub)} correct "
            f"({100 * acc / len(sub):.1f}%)")
        say(f"  nearest train image from the same source dataset: {sum(r['same_source'] for r in sub)} of {len(sub)}")

    say("\n=== 2. Near duplicates: nearest TRAIN image for each held-out image ===")
    for split in ("test", "validation"):
        summarize([r for r in rows if r["split"] == split], f"{split} -> train")

    say("\n=== 3. Test split by source dataset ===")
    for s in sorted({r["source"] for r in rows if r["split"] == "test"}):
        summarize([r for r in rows if r["split"] == "test" and r["source"] == s], f"test, {s}")

    say("\n=== Reading the numbers ===")
    say("  Distances up to about 10 bits mean visually near-identical images. If many test images fall in "
        "that range and share the\n  moisture level of their nearest train image, near-duplicate frames "
        "across splits are a plausible contributor to the whole-image accuracy.\n  If few do, near-duplication "
        "does not explain it. This check cannot show whether other cues (background, scene, source) are used.")

    with open(os.path.join(a.out, "nearest_train_neighbours.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["bits"])))
    with open(os.path.join(a.out, "leakage_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {a.out}/leakage_summary.txt and nearest_train_neighbours.csv")


if __name__ == "__main__":
    main()
