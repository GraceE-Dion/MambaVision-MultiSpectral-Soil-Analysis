# Step 68 (local) = NOT an original Kaggle step. Publication figures for the five-source
# rerun, built from the saved logs and result files. Descriptive titles, no internal
# training-target lines, no phase numbering. Read-only on every result; writes only to
# ./publication_figures/.
#
# Figures:
#   fig1_laser_region_vit_validation_accuracy.png   validation accuracy by epoch (originals only)
#   fig2_laser_region_vit_loss.png                   training and validation loss by epoch
#   fig3_laser_region_vit_confusion_matrix.png       test confusion matrix (runs the model; needs the GPU env)
#   fig4_seed_paired_accuracy.png                    noise-augmented vs weighted loss, per seed
#   fig5_summed_confusion_matrices.png               five seeds summed, both configurations
#   fig6_yolov8s_overall.png                         mAP@0.50 and mAP@0.50-0.95 by configuration
#   fig7_yolov8s_by_source.png                       mAP@0.50-0.95 by source dataset and configuration
#
# Usage, from /data/Grace/ViT_YOLO_5src with the vit_yolo env active:
#   python 68_publication_figures.py
#   python 68_publication_figures.py --skip-inference     # leave out fig3

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERMILION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#6B6B6B"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})
CLASSES = [f"Level {i}" for i in range(11)]
CONFIG_NAMES = {5: "Baseline, seed 1", 6: "Baseline, seed 0", 7: "Hue and mixup augmentation"}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def read_log(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    def num(r, k):
        v = r.get(k, "")
        return float(v) if v not in ("", None) else None

    ev = [r for r in rows if num(r, "eval_loss") is not None]
    tr = [r for r in rows if num(r, "loss") is not None]
    val_acc = [num(r, "eval_accuracy") for r in ev]
    val_loss = [num(r, "eval_loss") for r in ev]
    by_epoch = {}
    for r in tr:
        by_epoch.setdefault(int(np.ceil(num(r, "epoch"))), []).append(num(r, "loss"))
    train_loss = [float(np.mean(by_epoch[e])) for e in sorted(by_epoch)]
    return val_acc, val_loss, train_loss


def fig_curves(log_path, out):
    val_acc, val_loss, train_loss = read_log(log_path)
    ep = np.arange(1, len(val_acc) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ep, val_acc, color=BLUE, marker="o", ms=4, lw=1.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Laser-region ViT classification: validation accuracy")
    save(fig, out, "fig1_laser_region_vit_validation_accuracy.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(np.arange(1, len(train_loss) + 1), train_loss, color=BLUE, marker="o", ms=4, lw=1.6, label="Training")
    ax.plot(ep, val_loss, color=ORANGE, marker="s", ms=4, lw=1.6, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Laser-region ViT classification: loss")
    ax.legend(frameon=False)
    save(fig, out, "fig2_laser_region_vit_loss.png")


def draw_cm(ax, cm, title, fmt="d"):
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(11))
    ax.set_yticks(range(11))
    ax.set_xticklabels([str(i) for i in range(11)])
    ax.set_yticklabels([str(i) for i in range(11)])
    ax.set_xlabel("Predicted moisture level")
    ax.set_ylabel("True moisture level")
    ax.set_title(title)
    ax.grid(False)
    mx = cm.max() if cm.max() else 1
    for i in range(11):
        for j in range(11):
            if cm[i, j]:
                ax.text(j, i, format(int(cm[i, j]), fmt), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > mx * 0.55 else "black")


def fig_confusion_inference(model_dir, data_dir, out):
    import torch
    from PIL import Image
    from transformers import ViTForImageClassification, ViTImageProcessor

    proc = ViTImageProcessor.from_pretrained(model_dir)
    model = ViTForImageClassification.from_pretrained(model_dir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    paths, labels = [], []
    root = os.path.join(data_dir, "test")
    for lvl in sorted(os.listdir(root), key=lambda s: int(s)):
        for f in sorted(os.listdir(os.path.join(root, lvl))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(root, lvl, f))
                labels.append(int(lvl))
    preds = []
    for i in range(0, len(paths), 16):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + 16]]
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt").to(dev)
            preds += model(**x).logits.argmax(-1).cpu().tolist()
    cm = np.zeros((11, 11), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    acc = np.trace(cm) / cm.sum()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    draw_cm(ax, cm, f"Laser-region ViT classification: test confusion matrix\n"
                    f"({int(np.trace(cm))} of {int(cm.sum())} correct, accuracy {acc:.4f})")
    save(fig, out, "fig3_laser_region_vit_confusion_matrix.png")
    print(f"  fig3 check: {int(np.trace(cm))} of {int(cm.sum())} correct")


def fig_seed_pairs(panel_csv, out):
    with open(panel_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {c.lower(): c for c in rows[0]}
    for need in ("phase", "seed", "accuracy"):
        if need not in cols:
            print(f"  fig4 skipped: column '{need}' not found in {panel_csv} (columns: {list(rows[0])})")
            return
    data = {}
    for r in rows:
        data.setdefault(str(r[cols["phase"]]), {})[int(float(r[cols["seed"]]))] = float(r[cols["accuracy"]])
    keys = sorted(data)
    if len(keys) != 2:
        print(f"  fig4 skipped: expected two configurations, found {keys}")
        return
    a, b = keys
    seeds = sorted(set(data[a]) & set(data[b]))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for s in seeds:
        ax.plot([0, 1], [data[a][s], data[b][s]], color=GREY, alpha=0.6, marker="o", lw=1.2)
    ma, mb = np.mean([data[a][s] for s in seeds]), np.mean([data[b][s] for s in seeds])
    ax.plot([0, 1], [ma, mb], color=VERMILION, marker="D", lw=2.4, label="Mean over seeds")
    names = {"4A": "Noise-augmented", "4B": "Noise-augmented,\nclass-weighted loss"}
    ax.set_xticks([0, 1])
    ax.set_xticklabels([names.get(a, a), names.get(b, b)])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Laser-region ViT classification: per-seed test accuracy")
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig4_seed_paired_accuracy.png")


def fig_summed_cm(npz_path, out):
    z = np.load(npz_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, key, title in ((axes[0], "sum_4A", "Noise-augmented"), (axes[1], "sum_4B", "Noise-augmented, class-weighted loss")):
        if key not in z.files:
            print(f"  fig5 skipped: key {key} not in {npz_path} (keys: {z.files[:6]}...)")
            plt.close(fig)
            return
        draw_cm(ax, z[key].astype(int), f"{title}\n(summed over five seeds, same 90 test images)")
    save(fig, out, "fig5_summed_confusion_matrices.png")


def load_yolo(ws):
    res = {}
    for n in (5, 6, 7):
        p = os.path.join(ws, f"eval_by_source_Phase_{n}", f"source_stratified_results_Phase_{n}.json")
        if os.path.exists(p):
            res[n] = json.load(open(p))["results"]
    return res


def fig_yolo(res, out):
    if not res:
        print("  fig6/fig7 skipped: no by-source JSON found")
        return
    ns = sorted(res)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(ns))
    w = 0.36
    m50 = [res[n]["__overall__"]["mAP50"] for n in ns]
    m5095 = [res[n]["__overall__"]["mAP50_95"] for n in ns]
    b1 = ax.bar(x - w / 2, m50, w, color=BLUE, label="mAP@0.50")
    b2 = ax.bar(x + w / 2, m5095, w, color=ORANGE, label="mAP@0.50-0.95")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}",
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_NAMES[n] for n in ns])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean average precision")
    ax.set_title("YOLOv8s laser-region detection: held-out test set (90 images)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, out, "fig6_yolov8s_overall.png")

    sources = [s for s in res[ns[0]] if s != "__overall__"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.8 / len(ns)
    cols = [BLUE, ORANGE, GREEN]
    for k, n in enumerate(ns):
        vals = [res[n][s]["mAP50_95"] for s in sources]
        ax.bar(np.arange(len(sources)) + (k - (len(ns) - 1) / 2) * w, vals, w, color=cols[k], label=CONFIG_NAMES[n])
    ax.set_xticks(np.arange(len(sources)))
    ax.set_xticklabels([f"{s}\n(n={res[ns[0]][s]['image_count']})" for s in sources], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("mAP@0.50-0.95")
    ax.set_title("YOLOv8s laser-region detection by source dataset (test images)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(ns), fontsize=9)
    save(fig, out, "fig7_yolov8s_by_source.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--out", default="./publication_figures")
    ap.add_argument("--skip-inference", action="store_true")
    a = ap.parse_args()
    ws = os.path.abspath(a.workspace)
    os.makedirs(a.out, exist_ok=True)
    print(f"Building figures from {ws}")

    log = os.path.join(ws, "results_v4_originals", "training_log.csv")
    if os.path.exists(log):
        fig_curves(log, a.out)
    else:
        print(f"  fig1/fig2 skipped: {log} not found")

    if not a.skip_inference:
        model_dir = os.path.join(ws, "results_v4_originals", "final_model")
        data_dir = os.path.join(ws, "Master_Laser_Crops_Originals")
        if os.path.isdir(model_dir) and os.path.isdir(data_dir):
            fig_confusion_inference(model_dir, data_dir, a.out)
        else:
            print("  fig3 skipped: model or originals-only dataset not found")

    panel = os.path.join(ws, "multiseed_metrics_panel.csv")
    if os.path.exists(panel):
        fig_seed_pairs(panel, a.out)
    npz = os.path.join(ws, "confusion_matrices_multiseed.npz")
    if os.path.exists(npz):
        fig_summed_cm(npz, a.out)
    fig_yolo(load_yolo(ws), a.out)
    print(f"Done. Figures in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
