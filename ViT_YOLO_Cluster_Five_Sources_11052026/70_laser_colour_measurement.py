# Step 70 (local) = NOT an original Kaggle step. Read-only measurement of the apparent colour of
# the laser spot in each of the five source datasets (five-source rerun).
#
# QUESTION: what colour does the laser appear as in the images of each source dataset?
#
# METHOD (no model, no GPU; nothing is written inside the dataset):
#   1. For every image in ./Master_YOLO (train, valid and test) the first annotated box is read
#      (the same box the laser crops were made from).
#   2. Inside that box (no padding) two sets of "laser pixels" are selected:
#        brightest : the 5% of pixels with the highest brightness (HSV value)
#        vivid     : the 5% of pixels with the highest saturation x value
#      The first picks the bright core (which can saturate towards white); the second picks the
#      most strongly coloured pixels (the halo).
#   3. For each selection the mean RGB colour, the saturation-weighted circular mean hue, the mean
#      saturation and the share of near-white pixels (saturation < 0.25 and value > 0.8) are
#      computed per image, then summarised per source.
#
# WHAT THIS DOES NOT SHOW: the laser wavelength. It reports apparent colour in the photographs,
# which depends on the camera, white balance and exposure. Wavelengths must come from the
# acquisition records.
#
# Usage, from /data/Grace/ViT_YOLO_5src with the vit_yolo env active:
#   python 70_laser_colour_measurement.py
#   python 70_laser_colour_measurement.py --data ./Master_YOLO --out ./laser_colour

import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

SOURCES = sorted(["soil-moisture-v4", "soil-moisture-v4-ir", "soil-moisture-v4-uv",
                  "soil-moisture-ir", "soil-moisture-5sagf"], key=len, reverse=True)
IMG_EXT = (".jpg", ".jpeg", ".png")
FRACTION = 0.05

HUE_NAMES = [(15, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (200, "cyan"),
             (255, "blue"), (290, "violet"), (345, "magenta or pink"), (360.01, "red")]


def hue_name(deg):
    for upper, name in HUE_NAMES:
        if deg < upper:
            return name
    return "red"


def source_of(name):
    for s in SOURCES:
        if name.startswith(s + "_"):
            return s
    return None


def read_box(label_path):
    try:
        with open(label_path) as f:
            parts = f.readline().split()
        return [float(x) for x in parts[1:5]]
    except (OSError, ValueError, IndexError):
        return None


def summarise(rgb, hsv, mask):
    """rgb, hsv: (n, 3) float arrays in 0..1; mask: boolean selection."""
    rgb, hsv = rgb[mask], hsv[mask]
    h = hsv[:, 0] * 2 * np.pi
    w = hsv[:, 1]
    if w.sum() > 0:
        ang = np.arctan2((np.sin(h) * w).sum(), (np.cos(h) * w).sum())
    else:
        ang = 0.0
    hue_deg = (np.degrees(ang)) % 360
    white = ((hsv[:, 1] < 0.25) & (hsv[:, 2] > 0.8)).mean()
    return {
        "r": rgb[:, 0].mean() * 255, "g": rgb[:, 1].mean() * 255, "b": rgb[:, 2].mean() * 255,
        "hue_deg": hue_deg, "sat": hsv[:, 1].mean(), "near_white": white,
    }


def measure(path, box):
    with Image.open(path) as im:
        im = im.convert("RGB")
        W, H = im.size
        xc, yc, w, h = box
        x1, y1 = max(0, int((xc - w / 2) * W)), max(0, int((yc - h / 2) * H))
        x2, y2 = min(W, int((xc + w / 2) * W) + 1), min(H, int((yc + h / 2) * H) + 1)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = im.crop((x1, y1, x2, y2))
        hsv_img = crop.convert("HSV")
    rgb = np.asarray(crop, dtype=np.float32).reshape(-1, 3) / 255.0
    hsv = np.asarray(hsv_img, dtype=np.float32).reshape(-1, 3) / 255.0
    n = max(1, int(len(rgb) * FRACTION))
    bright = np.zeros(len(rgb), bool)
    bright[np.argsort(hsv[:, 2])[-n:]] = True
    vivid = np.zeros(len(rgb), bool)
    vivid[np.argsort(hsv[:, 1] * hsv[:, 2])[-n:]] = True
    return {"pixels": len(rgb), "brightest": summarise(rgb, hsv, bright), "vivid": summarise(rgb, hsv, vivid)}


def circ_mean_deg(vals):
    a = np.radians(vals)
    return float(np.degrees(np.arctan2(np.sin(a).sum(), np.cos(a).sum())) % 360)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./Master_YOLO")
    ap.add_argument("--out", default="./laser_colour")
    a = ap.parse_args()
    if not os.path.isdir(a.data):
        sys.exit(f"Dataset not found: {a.data}")
    os.makedirs(a.out, exist_ok=True)

    rows, skipped = [], 0
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(a.data, split, "images")
        lbl_dir = os.path.join(a.data, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        for f in sorted(os.listdir(img_dir)):
            src = source_of(f)
            if src is None or not f.lower().endswith(IMG_EXT):
                continue
            box = read_box(os.path.join(lbl_dir, f.rsplit(".", 1)[0] + ".txt"))
            res = measure(os.path.join(img_dir, f), box) if box else None
            if res is None:
                skipped += 1
                continue
            for kind in ("brightest", "vivid"):
                d = res[kind]
                rows.append({"split": split, "file": f, "source": src, "selection": kind,
                             "box_pixels": res["pixels"], **{k: round(float(v), 4) for k, v in d.items()}})

    lines = []

    def say(t=""):
        print(t)
        lines.append(t)

    n_images = len({(r["split"], r["file"]) for r in rows})
    say(f"Measured {n_images} images from {a.data} ({skipped} skipped: no usable annotation box).")
    say(f"Laser pixels = top {int(FRACTION * 100)}% of pixels inside the annotated box, by two rules (see script header).")
    swatch = {}
    for kind, title in (("brightest", "BRIGHTEST 5% of pixels (core)"), ("vivid", "MOST VIVID 5% of pixels (halo)")):
        say(f"\n=== {title}: per source ===")
        say(f"{'source':22s}{'images':>7s}{'mean RGB':>16s}{'hue':>6s}  {'colour name':16s}{'sat':>6s}{'near-white':>12s}  names across images")
        for s in sorted(SOURCES):
            sub = [r for r in rows if r["source"] == s and r["selection"] == kind]
            if not sub:
                continue
            rgb = tuple(int(round(np.mean([r[c] for r in sub]))) for c in ("r", "g", "b"))
            hue = circ_mean_deg([r["hue_deg"] for r in sub])
            names = Counter(hue_name(r["hue_deg"]) for r in sub if r["near_white"] < 0.5)
            nw = np.mean([r["near_white"] for r in sub])
            share = ", ".join(f"{k} {v}" for k, v in names.most_common(3))
            if sum(1 for r in sub if r["near_white"] >= 0.5):
                share += f"; mostly near-white {sum(1 for r in sub if r['near_white'] >= 0.5)}"
            say(f"{s:22s}{len(sub):>7d}{str(rgb):>16s}{hue:>6.0f}  {hue_name(hue):16s}{np.mean([r['sat'] for r in sub]):>6.2f}{nw:>12.2f}  {share}")
            swatch[(kind, s)] = rgb
    say("\nHow to read: 'hue' is in degrees (0 red, 60 yellow, 120 green, 180 cyan, 240 blue, 300 magenta). "
        "A high near-white share means the spot is saturated towards white in the photograph. These are apparent "
        "colours in the images, not laser wavelengths.")

    with open(os.path.join(a.out, "laser_colour_per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "laser_colour_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        srcs = sorted(SOURCES)
        fig, axes = plt.subplots(2, 1, figsize=(8, 4.6))
        for ax, (kind, title) in zip(axes, (("brightest", "Brightest 5% of pixels in the annotated box"),
                                            ("vivid", "Most vivid 5% of pixels in the annotated box"))):
            for i, s in enumerate(srcs):
                c = swatch.get((kind, s))
                if c:
                    ax.add_patch(plt.Rectangle((i, 0), 0.9, 1, color=np.array(c) / 255.0))
            ax.set_xlim(0, len(srcs))
            ax.set_ylim(0, 1)
            ax.set_xticks([i + 0.45 for i in range(len(srcs))])
            ax.set_xticklabels(srcs, fontsize=8)
            ax.set_yticks([])
            ax.set_title(title, fontsize=10)
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "laser_colour_swatches.png"), dpi=200)
        plt.close(fig)
    except Exception as e:  # the swatch figure is optional
        print(f"(swatch figure not written: {e})")
    print(f"\nWrote {a.out}/laser_colour_summary.txt, laser_colour_per_image.csv and laser_colour_swatches.png")


if __name__ == "__main__":
    main()
