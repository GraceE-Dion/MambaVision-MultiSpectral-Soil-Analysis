# Step 40 (local) = NOT an original Kaggle step. Source-stratified
# evaluation script, built per the locked Phase 5/6/7 Migration Plan
# (claude/33_phase5_6_7_migration_plan.md), section 9 addendum
# (September Dataset Evaluation, Phase 6 vs. Phase 7) and peer
# review's explicit sequencing after Phase 6 training finished:
# "review the training curves, final detection metrics, and
# September-specific results before moving to Phase 7."
#
# Standard ultralytics .val() only reports metrics per CLASS (Level_0
# .. Level_10), never broken out by which of the 7 source datasets an
# image came from. This script fills that gap: it evaluates a trained
# model separately on each source dataset's test images (recovered via
# the "{source}_{original_filename}" naming convention that
# claude/31/claude/37 use), with soil_moisture_september and
# soil_moisture_stir_september specifically called out, since those are
# the two Dr. Zhang asked about.
#
# Per the addendum's locked small-sample caveat: the Phase 6 test split
# contains only 11 soil_moisture_september and 5
# soil_moisture_stir_september images (confirmed by
# claude/34_yolo_dataset_validator.py). Report raw counts AND
# percentages for these, and do not draw generalization conclusions
# from them.
#
# Reusable across phases -- pass --model and --label to point this at
# Phase 6's or Phase 7's trained weights. Both phases share the same
# underlying test images (Phase 7 reuses Phase 6's validated dataset),
# so the SAME held-out images are used for both, which is what makes a
# Phase 6 vs. Phase 7 comparison valid (locked plan addendum, point 4:
# "evaluate Phase 6 and Phase 7 on the SAME held-out September test
# images").
#
# ADDED October 11, 2026 (user request, after a terminal scrollback cut
# off the top of a long run's output): a compact markdown summary table
# is now printed at the very end, after the September-specific summary,
# listing every source + overall in one place (Images / Precision /
# Recall / mAP50 / mAP50-95). This does not replace the detailed
# per-source ultralytics output above it -- it is an additional,
# scroll-proof recap so the full per-source comparison is always
# visible even if the terminal buffer truncates the earlier detail.
#
# ADDED October 11, 2026 (closing two gaps in peer review's locked
# "main results table" / "per-class results" reporting structure,
# claude/33 section 12, before the September diagnostic script
# claude/42 runs): the OVERALL (full test split) evaluation call now
# also reports:
#   - Model parameters and GFLOPs (via model.info()) -- constant across
#     Phase 5/6/7 since all three use the identical YOLOv8s architecture
#     and class count, but recorded explicitly per phase rather than
#     assumed.
#   - Inference speed (ultralytics' own per-image ms breakdown --
#     preprocess/inference/loss/postprocess -- read from the overall
#     val() call's `.speed` dict), for the cross-phase latency
#     comparison peer review's main-results-table spec calls for. Per
#     the locked hardware caveat, this is for comparing the three
#     cluster runs to EACH OTHER, not to any Kaggle-reported timing.
#   - Per-class AP50 and AP50-95 for all 11 moisture levels (via the
#     overall val() call's `box.ap50` / `box.ap` / `box.ap_class_index`
#     arrays) -- on the TEST split specifically, which is what the
#     main-results and source-stratified tables already use (the
#     earlier per-class numbers in the results log came from each
#     phase's VALIDATION split, printed by the training script itself --
#     this closes that split-mismatch gap for Phase 5/6, and confirms
#     Phase 7's already-captured validation-split per-class AP50-95
#     against an independent test-split measurement).
#
# Usage on the cluster, after a phase has finished training:
#   python 40_yolov8_eval_by_source.py \
#       --model ./runs/detect/yolo_results/phase6_soil_moisture_yolo/weights/best.pt \
#       --yolo_dir ./Master_YOLO --label "Phase 6"
#
# For Phase 7 (once trained), point --model at its weights and
# --yolo_dir still at ./Master_YOLO (Phase 7 reuses Phase 6's dataset):
#   python 40_yolov8_eval_by_source.py \
#       --model ./runs/detect/yolo_results/phase7_soil_moisture_yolo/weights/best.pt \
#       --yolo_dir ./Master_YOLO --label "Phase 7"

import os
import json
import shutil
import argparse

from ultralytics import YOLO
import yaml

SEPTEMBER_SOURCES = ['soil_moisture_september', 'soil_moisture_stir_september']


def build_subset(yolo_dir, split, source_prefix, work_dir):
    """Build a flat subset dir (images/ + labels/) containing only the
    test-split files whose filename starts with `source_prefix + '_'`,
    recovered from the "{source}_{original_filename}" naming convention.
    Returns (subset_dir, image_count) -- image_count 0 means nothing
    matched (caller should skip evaluating that subset)."""
    src_img_dir = os.path.join(yolo_dir, split, 'images')
    src_lbl_dir = os.path.join(yolo_dir, split, 'labels')

    subset_dir = os.path.join(work_dir, source_prefix.replace('/', '_'))
    if os.path.exists(subset_dir):
        shutil.rmtree(subset_dir)
    sub_img_dir = os.path.join(subset_dir, 'images')
    sub_lbl_dir = os.path.join(subset_dir, 'labels')
    os.makedirs(sub_img_dir, exist_ok=True)
    os.makedirs(sub_lbl_dir, exist_ok=True)

    count = 0
    for fname in sorted(os.listdir(src_img_dir)):
        if not fname.startswith(source_prefix + '_'):
            continue
        if not fname.endswith(('.jpg', '.jpeg', '.png')):
            continue
        src_img = os.path.join(src_img_dir, fname)
        dst_img = os.path.join(sub_img_dir, fname)
        lbl_name = fname.rsplit('.', 1)[0] + '.txt'
        src_lbl = os.path.join(src_lbl_dir, lbl_name)
        dst_lbl = os.path.join(sub_lbl_dir, lbl_name)

        try:
            os.symlink(os.path.abspath(src_img), dst_img)
        except OSError:
            shutil.copy(src_img, dst_img)
        if os.path.exists(src_lbl):
            try:
                os.symlink(os.path.abspath(src_lbl), dst_lbl)
            except OSError:
                shutil.copy(src_lbl, dst_lbl)
        count += 1

    if count == 0:
        return subset_dir, 0

    data_yaml = {
        'path': subset_dir,
        'train': 'images',  # unused -- evaluation only
        'val': 'images',
        'test': 'images',
        'nc': 11,
        'names': {i: f"Level_{i}" for i in range(11)},
    }
    with open(os.path.join(subset_dir, 'data.yaml'), 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    return subset_dir, count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True,
                         help="Path to a trained phase's best.pt, e.g. "
                              "./runs/detect/yolo_results/phase6_soil_moisture_yolo/weights/best.pt")
    parser.add_argument('--yolo_dir', default='./Master_YOLO',
                         help="Dataset directory the model was trained/evaluated on "
                              "(default: Phase 6's ./Master_YOLO, which Phase 7 also reuses).")
    parser.add_argument('--split', default='test', choices=['test', 'valid'],
                         help="Which split's images to stratify and evaluate (default: test, "
                              "the held-out set referenced by the locked plan's addendum).")
    parser.add_argument('--label', default='model',
                         help='Label for this run in the printed report and output filename, '
                              'e.g. "Phase 6" or "Phase 7".')
    parser.add_argument('--source_data_dir', default='/data/Grace/ViT_YOLO/source_data',
                         help='Used only to discover the full list of source dataset names.')
    # Safeguard B (peer review, October 11, 2026): evaluation settings must be
    # explicit and IDENTICAL across every source subset and the overall run --
    # not left to implicit defaults that could silently differ by ultralytics
    # version, and specifically never varied for September vs. non-September
    # sources. These defaults match ultralytics' own standard validation
    # settings (imgsz matches training; conf/iou are ultralytics' .val()
    # defaults), made explicit here so they are recorded, not assumed.
    parser.add_argument('--imgsz', type=int, default=640,
                         help='Inference image size, applied identically to every source and '
                              'the overall evaluation (default: 640, matching training imgsz).')
    parser.add_argument('--conf', type=float, default=0.001,
                         help='Confidence threshold, applied identically to every source and '
                              'the overall evaluation (default: 0.001, ultralytics .val() default).')
    parser.add_argument('--iou', type=float, default=0.6,
                         help='IoU threshold for NMS, applied identically to every source and '
                              'the overall evaluation (default: 0.6, ultralytics .val() default).')
    parser.add_argument('--device', default=0,
                         help='Device for evaluation, applied identically to every source and '
                              'the overall evaluation (default: 0, the cluster GPU).')
    args = parser.parse_args()

    work_dir = f'./eval_by_source_{args.label.replace(" ", "_")}'
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    known_sources = sorted([
        d for d in os.listdir(args.source_data_dir)
        if os.path.exists(os.path.join(args.source_data_dir, d, 'data.yaml'))
    ])

    # Safeguard A (peer review): checkpoint selection must be the same rule for
    # every phase and recorded explicitly, not left implicit. This script does
    # not choose a checkpoint itself -- it evaluates whatever --model path is
    # passed in -- so the caller is responsible for always passing best.pt
    # (ultralytics' own best-validation-score checkpoint, saved automatically
    # under save=True), never last.pt, for every phase. Printed and written to
    # the output JSON below so the choice is on record for every run, not just
    # assumed consistent.
    if not os.path.basename(args.model) == 'best.pt':
        print(f"WARNING: --model does not end in 'best.pt' ({args.model}). Safeguard A "
              f"(peer review) requires the same checkpoint-selection rule -- ultralytics' "
              f"best.pt -- for every phase. Confirm this is intentional before trusting "
              f"cross-phase comparisons built from this run.\n")

    eval_settings = {'imgsz': args.imgsz, 'conf': args.conf, 'iou': args.iou, 'device': args.device}

    model = YOLO(args.model)

    print(f"=== Source-stratified evaluation — {args.label} ===")
    print(f"Model: {args.model}  (checkpoint-selection rule: best.pt, per safeguard A)")
    print(f"Dataset: {args.yolo_dir} (split: {args.split})")
    print(f"Evaluation settings (identical for every source and overall, per safeguard B): "
          f"{eval_settings}")
    print(f"Known sources: {known_sources}\n")

    results_summary = {}
    # Preserves insertion order (source-by-source, then __overall__) so the
    # final summary table below prints in the same order as the detailed
    # per-source output above it.
    source_order = []

    for source in known_sources:
        subset_dir, count = build_subset(args.yolo_dir, args.split, source, work_dir)
        if count == 0:
            print(f"--- {source}: 0 images in this split, skipping ---\n")
            continue

        is_september = source in SEPTEMBER_SOURCES
        tag = " *** SEPTEMBER SOURCE ***" if is_september else ""
        print(f"--- {source}: {count} images{tag} ---")

        subset_yaml = os.path.join(subset_dir, 'data.yaml')
        val_results = model.val(data=subset_yaml, split='val', verbose=False, plots=False,
                                 imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)

        metrics = {
            'image_count': count,
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
            'mAP50': float(val_results.box.map50),
            'mAP50_95': float(val_results.box.map),
        }
        results_summary[source] = metrics
        source_order.append(source)

        print(f"  Precision: {metrics['precision']:.3f}  Recall: {metrics['recall']:.3f}  "
              f"mAP50: {metrics['mAP50']:.3f}  mAP50-95: {metrics['mAP50_95']:.3f}")
        if is_september and count < 20:
            print(f"  SMALL-SAMPLE CAVEAT: only {count} images -- report both this percentage "
                  f"and the raw count; do not generalize from this subset alone.")
        print()

    # Overall (all sources combined, i.e. the standard full-split metric, for reference)
    full_yaml = os.path.join(args.yolo_dir, 'data.yaml')
    print(f"--- overall (all sources, full {args.split} split) ---")
    overall_results = model.val(data=full_yaml, split=args.split, verbose=False, plots=False,
                                 imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)
    overall_metrics = {
        'image_count': sum(m['image_count'] for m in results_summary.values()),
        'precision': float(overall_results.box.mp),
        'recall': float(overall_results.box.mr),
        'mAP50': float(overall_results.box.map50),
        'mAP50_95': float(overall_results.box.map),
    }
    results_summary['__overall__'] = overall_metrics
    print(f"  Precision: {overall_metrics['precision']:.3f}  Recall: {overall_metrics['recall']:.3f}  "
          f"mAP50: {overall_metrics['mAP50']:.3f}  mAP50-95: {overall_metrics['mAP50_95']:.3f}\n")

    # --- Gap 1 (added Oct 11, 2026): model parameters, GFLOPs, inference latency ---
    try:
        n_layers, n_params, n_grad, gflops = model.info(verbose=False)
    except Exception as e:
        n_layers = n_params = n_grad = gflops = None
        print(f"  (model.info() unavailable: {e})")

    speed = dict(getattr(overall_results, 'speed', {}) or {})
    overall_metrics['model_info'] = {
        'layers': n_layers, 'parameters': n_params, 'gradients': n_grad, 'GFLOPs': gflops,
    }
    overall_metrics['speed_ms_per_image'] = speed
    # Printing of model info/latency is deferred to the very end of the script
    # (see below) so it survives terminal scrollback truncation, same reasoning
    # as the scroll-proof summary table.

    # --- Gap 2 (added Oct 11, 2026): per-class AP50 / AP50-95, overall test split ---
    # Computed here (needs overall_results while it's in scope); PRINTED at the
    # very end of the script, for the same scroll-proofing reason as above.
    per_class_ap = {}
    try:
        names = overall_results.names
        ap50_arr = overall_results.box.ap50
        ap_arr = overall_results.box.ap
        class_idx = overall_results.box.ap_class_index
        for i, ci in enumerate(class_idx):
            per_class_ap[names[int(ci)]] = {
                'AP50': float(ap50_arr[i]),
                'AP50_95': float(ap_arr[i]),
            }
    except Exception as e:
        per_class_ap = {}
        print(f"  (per-class AP extraction unavailable: {e})")

    overall_metrics['per_class_ap'] = per_class_ap

    # September-specific summary, explicitly called out per the locked addendum
    print("=== September-specific summary ===")
    total_images = sum(v['image_count'] for k, v in results_summary.items()
                        if k != '__overall__')
    for source in SEPTEMBER_SOURCES:
        if source in results_summary:
            m = results_summary[source]
            pct_of_test = (m['image_count'] / total_images * 100) if total_images else 0.0
            print(f"  {source}: {m['image_count']} images ({pct_of_test:.1f}% of this "
                  f"evaluation's {total_images}-image test set) — mAP50 {m['mAP50']:.3f}, "
                  f"mAP50-95 {m['mAP50_95']:.3f}")
        else:
            print(f"  {source}: 0 images in this split")
    print("\nSMALL-SAMPLE CAVEAT (locked, per the addendum): both September sources are small "
          "subsets of the test split. Report raw counts and percentages as above; do not draw "
          "generalization conclusions from them alone.")

    # --- Scroll-proof markdown summary table (added October 11, 2026, user request) ---
    # Printed LAST, after everything else, specifically so it survives even if
    # a terminal's scrollback cuts off the earlier, longer per-source output.
    print(f"\n=== Summary table — {args.label} ({args.split} split) ===")
    header = "| Source | Images | Precision | Recall | mAP50 | mAP50-95 |"
    sep = "|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for source in source_order:
        m = results_summary[source]
        tag = " (SEPTEMBER)" if source in SEPTEMBER_SOURCES else ""
        print(f"| {source}{tag} | {m['image_count']} | {m['precision']:.3f} | "
              f"{m['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} |")
    om = results_summary['__overall__']
    print(f"| **overall** | {om['image_count']} | {om['precision']:.3f} | "
          f"{om['recall']:.3f} | {om['mAP50']:.3f} | {om['mAP50_95']:.3f} |")

    # --- Model info, inference latency, and per-class AP (printed LAST, after the
    # source summary table above, so they survive scrollback truncation too) ---
    print(f"\n=== Model info and inference latency — {args.label} (overall, {args.split} split) ===")
    print(f"  Layers: {n_layers}  Parameters: {n_params}  GFLOPs: {gflops}")
    print("  Speed (ms/image): " + ", ".join(f"{k}={v:.2f}" for k, v in speed.items()))
    print("  NOTE (locked hardware caveat): latency here is valid for comparing the three "
          "cluster runs to EACH OTHER. It is not directly comparable to any Kaggle-reported "
          "timing without matching hardware/measurement conditions.")

    if per_class_ap:
        print(f"\n=== Per-class AP50 / AP50-95 — {args.label} (overall, {args.split} split) ===")
        print("| Class | AP50 | AP50-95 |")
        print("|---|---|---|")
        for cls_name in sorted(per_class_ap.keys(), key=lambda n: (len(n), n)):
            m = per_class_ap[cls_name]
            print(f"| {cls_name} | {m['AP50']:.3f} | {m['AP50_95']:.3f} |")

    out_path = os.path.join(work_dir, f'source_stratified_results_{args.label.replace(" ", "_")}.json')
    with open(out_path, 'w') as f:
        json.dump({'label': args.label, 'model': args.model,
                   'checkpoint_selection_rule': 'best.pt (per safeguard A)',
                   'eval_settings': eval_settings, 'yolo_dir': args.yolo_dir,
                   'split': args.split, 'results': results_summary}, f, indent=2)
    print(f"\nFull results written to: {out_path}")
    print("Per the locked plan's addendum: once both Phase 6 and Phase 7 have been run through "
          "this script, compare their September-source rows directly -- same held-out images, "
          "same evaluation protocol -- and document whether Phase 7 improves, worsens, or leaves "
          "September performance unchanged, without presuming a cause.")


if __name__ == '__main__':
    main()
