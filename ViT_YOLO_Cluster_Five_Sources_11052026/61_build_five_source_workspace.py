# Step 61 (local) = NOT an original Kaggle step. Gate 2 builder for the
# five-source rerun (instructor request: exclude the September data).
#
# WHAT IT DOES
#   Builds a SEPARATE workspace (default /data/Grace/ViT_YOLO_5src) containing:
#     Master_Soil_Moisture/   whole-image ViT dataset, September removed
#     Master_Laser_Crops/     laser-crop ViT dataset, September removed
#                             (originals AND their existing noise-augmented copies)
#     Master_YOLO/            YOLO dataset, September removed, data.yaml rewritten
#     (all scripts at the workspace root)  path-patched copies of the repo's
#                             numbered scripts: ONLY the absolute dataset paths
#                             change, nothing else (diffs are saved for review)
#     provenance/             manifests, SHA-256 hashes, verification report,
#                             patch diffs, September-logic scan, RUN_PLAN.md
#
# DESIGN DECISIONS (read these before running)
#   1. Original splits are preserved by construction. Every retained file is
#      copied into the SAME split folder it occupies today. No new random split.
#   2. September is removed from every derived dataset directly, by source
#      prefix. The existing noise-augmented copies of retained images are kept
#      as they are (filenames keep the source prefix, so September-derived
#      augmented files are removed too). They are NOT regenerated: the
#      augmentation uses unseeded random noise, so regenerating would change
#      the retained images' training inputs for reasons unrelated to the
#      September exclusion. The check below proves that no September-derived
#      file survives anywhere.
#   3. Nothing in the original datasets, checkpoints or results is modified.
#      Sources are only read. The workspace must not already exist.
#   4. No hyperparameters are changed. The script patch only replaces the two
#      absolute dataset directories (and the repo directory path, which only the
#      orchestrator uses). Dataset-derived quantities (class counts, Phase 4B
#      inverse-frequency weights) are computed by the training scripts at run
#      time and pick up the new data automatically.
#   5. Safe by default: running without --execute is a dry run that scans,
#      verifies the counts against the Gate 1 audit, and reports what would be
#      copied and patched, without writing anything.
#
# VERIFICATION (run automatically after the build, and in the dry run where it
# applies to the source scan)
#   - retained counts equal the Gate 1 audit table exactly (exclude=both)
#   - zero files with an excluded source prefix anywhere in the workspace
#   - laser crops: every retained train original has exactly its two
#     augmented copies and no augmented file is orphaned
#   - ViT and YOLO datasets contain the same images per split
#   - YOLO label class equals the ViT class folder for every shared image
#   - every copied file matches its source by SHA-256
#   - informational cross-check against the archival ./Master_YOLO_Phase5
#     build (902 images) if it is present
#
# Usage on the cluster, from the repo root, in the vit_yolo env:
#   python 61_build_five_source_workspace.py                  # dry run
#   python 61_build_five_source_workspace.py --execute        # build
#   python 61_build_five_source_workspace.py --exclude september --workspace /data/Grace/ViT_YOLO_4src --execute
#       (September only; the per-class expected-count check is skipped because
#        the Gate 1 table was recorded for the both-sources scope)

import argparse
import csv
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

SOURCE_DATASETS = sorted([
    "soil-moisture-v4",
    "soil-moisture-v4-ir",
    "soil-moisture-v4-uv",
    "soil-moisture-ir",
    "soil-moisture-5sagf",
    "soil_moisture_september",
    "soil_moisture_stir_september",
], key=len, reverse=True)

EXCLUDE_SCOPES = {
    "both": ["soil_moisture_september", "soil_moisture_stir_september"],
    "september": ["soil_moisture_september"],
}

IMG_EXT = (".jpg", ".jpeg", ".png")
SPLIT_ALIASES = {"train": "train", "valid": "validation", "val": "validation",
                 "validation": "validation", "test": "test"}
SPLITS = ["train", "validation", "test"]
NUM_CLASSES = 11

# Gate 1 audit result for exclude_both_september (images per class), recorded
# from the cluster run: level -> (train, validation, test). Totals 632/180/90.
EXPECTED_BOTH = {
    0: (32, 12, 8), 1: (53, 23, 10), 2: (78, 17, 15), 3: (57, 15, 8),
    4: (108, 30, 14), 5: (104, 28, 8), 6: (42, 12, 10), 7: (42, 14, 4),
    8: (58, 11, 5), 9: (32, 4, 4), 10: (26, 14, 4),
}

DEFAULT_VIT_SRC = "/data/Grace/ViT_YOLO/Master_Soil_Moisture"
DEFAULT_LASER_SRC = "/data/Grace/ViT_YOLO/Master_Laser_Crops"
DEFAULT_WORKSPACE = "/data/Grace/ViT_YOLO_5src"
SKIP_SCRIPTS = {"61_build_five_source_workspace.py"}

# Only the scripts the Gate 3 run plan actually executes are copied into the
# workspace. Dataset-building, download, orchestration and fingerprint scripts
# (02, 03, 04, 11, 12, 15, 31, 37, 54, gate2_fingerprint ...) are deliberately
# NOT copied, so none of them can be launched from the workspace and none can
# touch the original seven-source project or reintroduce a September source.
RUN_SCRIPTS = [
    "09c_vit_training_phase1.py", "09d_evaluate_phase1.py",
    "09_vit_training_phase1_phase2.py", "09b_evaluate_phase1_phase2.py",
    "10_metrics_phase1_phase2.py",
    "13_vit_training_phase3.py", "14_vit_metrics_phase3.py",
    "20_class_weight_audit.py",
    "22_vit_training_phase4a_multiseed.py", "23_vit_training_phase4b_multiseed.py",
    "24_vit_metrics_multiseed.py", "25_paired_significance_multiseed.py",
    "26_vit_full_classification_report_multiseed.py",
    "32_yolov8_training_phase6.py", "38_yolov8_training_phase5.py",
    "39_yolov8_training_phase7.py", "40_yolov8_eval_by_source.py",
]
# Remaining absolute references that are permitted because they are read-only:
# (script, path). 40 only lists directory names under source_data to discover
# source labels; it never writes there, and the excluded sources simply
# produce 0 images and are skipped.
READ_ONLY_ABS = {("40_yolov8_eval_by_source.py", "/data/Grace/ViT_YOLO/source_data")}

LOG = []


def say(text=""):
    print(text)
    LOG.append(text)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identify_source(filename):
    for name in SOURCE_DATASETS:
        if filename.startswith(name + "_"):
            return name
    return "UNKNOWN"


def stem(filename):
    return os.path.splitext(filename)[0]


# ---------------------------------------------------------------- scanning ---

def scan_classfolders(root):
    """ViT-style dataset: root/<split>/<level>/<file>. Returns records."""
    recs = []
    for split_dir in sorted(os.listdir(root)):
        split = SPLIT_ALIASES.get(split_dir)
        split_path = os.path.join(root, split_dir)
        if split is None or not os.path.isdir(split_path):
            continue
        for level_folder in sorted(os.listdir(split_path)):
            level_path = os.path.join(split_path, level_folder)
            if not os.path.isdir(level_path):
                continue
            try:
                level = int(level_folder)
            except ValueError:
                continue
            for fname in sorted(os.listdir(level_path)):
                if fname.lower().endswith(IMG_EXT):
                    recs.append({
                        "split": split, "split_dir": split_dir, "level": level,
                        "level_folder": level_folder, "file": fname,
                        "source": identify_source(fname), "is_aug": "_aug_" in fname,
                        "path": os.path.join(level_path, fname),
                        "rel": os.path.join(split_dir, level_folder, fname),
                    })
    return recs


def scan_yolo(root):
    """YOLO dataset: root/<split>/images + labels. Returns (records, problems)."""
    recs, problems = [], []
    for split_dir in ("train", "valid", "test"):
        img_dir = os.path.join(root, split_dir, "images")
        lbl_dir = os.path.join(root, split_dir, "labels")
        if not os.path.isdir(img_dir):
            problems.append(f"missing directory {img_dir}")
            continue
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith(IMG_EXT):
                continue
            label_path = os.path.join(lbl_dir, stem(fname) + ".txt")
            classes = []
            if not os.path.exists(label_path):
                problems.append(f"missing label for {split_dir}/{fname}")
            else:
                with open(label_path) as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) == 5:
                            try:
                                classes.append(int(float(parts[0])))
                            except ValueError:
                                problems.append(f"bad class id in {label_path}")
                        elif parts:
                            problems.append(f"malformed label line in {label_path}")
            if not classes:
                problems.append(f"no usable boxes for {split_dir}/{fname}")
            recs.append({
                "split": SPLIT_ALIASES[split_dir], "split_dir": split_dir, "file": fname,
                "source": identify_source(fname), "classes": sorted(set(classes)),
                "path": os.path.join(img_dir, fname), "label_path": label_path,
            })
    return recs, problems


def level_split_counts(recs, originals_only=True):
    counts = Counter()
    for r in recs:
        if originals_only and r.get("is_aug"):
            continue
        if "level" in r:
            counts[(r["level"], r["split"])] += 1
        else:
            for c in r["classes"]:
                counts[(c, r["split"])] += 1
    return counts


def compare_expected(name, counts):
    problems = []
    for level, triple in EXPECTED_BOTH.items():
        for split, expected in zip(SPLITS, triple):
            got = counts.get((level, split), 0)
            if got != expected:
                problems.append(f"{name}: Level_{level} {split} has {got}, Gate 1 audit expects {expected}")
    return problems


def fmt_counts(counts):
    lines = [f"{'':10s}{'train':>8s}{'valid':>8s}{'test':>8s}{'total':>8s}"]
    tot = [0, 0, 0]
    for level in range(NUM_CLASSES):
        row = [counts.get((level, s), 0) for s in SPLITS]
        tot = [a + b for a, b in zip(tot, row)]
        lines.append(f"Level_{level:<4d}{row[0]:>8d}{row[1]:>8d}{row[2]:>8d}{sum(row):>8d}")
    lines.append(f"{'TOTAL':10s}{tot[0]:>8d}{tot[1]:>8d}{tot[2]:>8d}{sum(tot):>8d}")
    return "\n".join(lines)


# ----------------------------------------------------------- script patching ---

def plan_patches(repo_dir, subs, only, skip=SKIP_SCRIPTS):
    """Reads every top-level .py in repo_dir and computes the patched text.
    Returns a list of dicts; nothing is written here."""
    plans = []
    for fname in sorted(only):
        path = os.path.join(repo_dir, fname)
        if fname in skip or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
            old = f.read()
        new = old
        counts = {}
        # Two-pass substitution through placeholders, with a path-boundary guard,
        # so a shorter path (e.g. the repo directory) can never be rewritten
        # inside an already-substituted longer one, or inside a sibling name
        # such as ViT_YOLO_5src.
        tokens = {}
        for i, (label, (a, b)) in enumerate(sorted(subs.items(), key=lambda kv: -len(kv[1][0]))):
            token = f"@@PATH{i}@@"
            pattern = re.compile(re.escape(a) + r"(?![A-Za-z0-9_\-])")
            counts[label] = len(pattern.findall(new))
            new = pattern.sub(lambda m, t=token: t, new)
            tokens[token] = b
        for token, b in tokens.items():
            new = new.replace(token, b)
        other_abs = sorted(set(re.findall(r"/data/Grace/[A-Za-z0-9_./\-]*", new)))
        sept_lines = [(i, ln.strip()[:150]) for i, ln in enumerate(new.splitlines(), 1)
                      if re.search(r"septem", ln, re.I) and not ln.strip().startswith("#")]
        quoted_abs = sorted(set(re.findall(r"""['"](/(?:data|home|tmp|mnt|scratch|work|users)[A-Za-z0-9_.\-/]*)['"]""",
                                           new, re.I)))
        plans.append({"file": fname, "old": old, "new": new, "counts": counts,
                      "changed": old != new, "other_abs": other_abs, "september_lines": sept_lines,
                      "quoted_abs": quoted_abs})
    return plans


# ------------------------------------------------------------------- build ---

def copy_verified(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    digest = sha256_file(src)
    shutil.copy2(src, dst)
    if sha256_file(dst) != digest:
        raise RuntimeError(f"hash mismatch after copy: {src} -> {dst}")
    return digest


def git_commit(repo_dir):
    try:
        out = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "not-a-git-checkout"
    except Exception:
        return "not-a-git-checkout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", choices=list(EXCLUDE_SCOPES), default="both",
                    help="both = September and Stir-September (default); september = September only")
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--repo-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--vit-src", default=DEFAULT_VIT_SRC)
    ap.add_argument("--laser-src", default=DEFAULT_LASER_SRC)
    ap.add_argument("--yolo-src", default=None, help="default: <repo-dir>/Master_YOLO")
    ap.add_argument("--extra-scripts", nargs="*", default=[],
                    help="additional top-level scripts to copy and patch (default: run-plan scripts only)")
    ap.add_argument("--execute", action="store_true", help="actually build; default is a dry run")
    args = ap.parse_args()

    repo_dir = os.path.abspath(args.repo_dir)
    yolo_src = os.path.abspath(args.yolo_src or os.path.join(repo_dir, "Master_YOLO"))
    vit_src, laser_src = os.path.abspath(args.vit_src), os.path.abspath(args.laser_src)
    ws = os.path.abspath(args.workspace)
    excluded = EXCLUDE_SCOPES[args.exclude]

    say("=" * 72)
    say(f"GATE 2: FIVE-SOURCE WORKSPACE BUILDER ({'EXECUTE' if args.execute else 'DRY RUN'})")
    say("=" * 72)
    say(f"Exclusion scope : {args.exclude} -> {excluded}")
    say(f"ViT whole-image : {vit_src}")
    say(f"ViT laser crops : {laser_src}")
    say(f"YOLO            : {yolo_src}")
    say(f"Repo scripts    : {repo_dir}")
    say(f"Workspace       : {ws}")

    # ---- structural preconditions
    fatal = []
    for label, p in (("vit-src", vit_src), ("laser-src", laser_src), ("yolo-src", yolo_src),
                     ("repo-dir", repo_dir)):
        if not os.path.isdir(p):
            fatal.append(f"{label} not found: {p}")
    for p in (vit_src, laser_src, yolo_src, repo_dir):
        try:
            if os.path.commonpath([ws, p]) == p:
                fatal.append(f"workspace {ws} must not be inside {p}")
        except ValueError:
            pass
    if args.execute and os.path.exists(ws) and os.listdir(ws):
        fatal.append(f"workspace {ws} already exists and is not empty; this builder never writes "
                     f"into an existing workspace")
    if fatal:
        for m in fatal:
            say(f"FATAL: {m}")
        sys.exit(1)

    # ---- scan sources (read-only)
    vit = scan_classfolders(vit_src)
    laser = scan_classfolders(laser_src)
    yolo, yolo_problems = scan_yolo(yolo_src)

    say("\n--- Source scan (seven-source, read-only) ---")
    say(f"ViT whole-image images: {len(vit)}   laser-crop files: {len(laser)} "
        f"(originals {sum(1 for r in laser if not r['is_aug'])}, "
        f"augmented {sum(1 for r in laser if r['is_aug'])})   YOLO images: {len(yolo)}")

    problems = []
    for name, recs in (("ViT", vit), ("laser", laser), ("YOLO", yolo)):
        unk = [r["file"] for r in recs if r["source"] == "UNKNOWN"]
        if unk:
            problems.append(f"{name}: {len(unk)} file(s) with an unrecognised source prefix, e.g. {unk[:3]}")
    problems += yolo_problems[:20]

    def keep(r):
        return r["source"] not in excluded

    vit_k = [r for r in vit if keep(r)]
    laser_k = [r for r in laser if keep(r)]
    yolo_k = [r for r in yolo if keep(r)]

    say("\n--- After exclusion (originals only, per class and split) ---")
    c_vit = level_split_counts(vit_k)
    c_laser = level_split_counts(laser_k)
    c_yolo = level_split_counts(yolo_k)
    say("[ViT whole-image]\n" + fmt_counts(c_vit))
    say("\n[ViT laser crops, originals]\n" + fmt_counts(c_laser))
    say("\n[YOLO images]\n" + fmt_counts(c_yolo))

    if args.exclude == "both":
        problems += compare_expected("ViT whole-image", c_vit)
        problems += compare_expected("laser crops", c_laser)
        problems += compare_expected("YOLO", c_yolo)
    else:
        say("\nNOTE: per-class expected-count check skipped (the Gate 1 table covers the "
            "both-sources scope only).")

    # laser augmentation integrity on the source side (retained images only)
    aug_by_base = defaultdict(set)
    orig_keys = set()
    for r in laser_k:
        if r["split"] != "train":
            continue
        if r["is_aug"]:
            base = r["file"].split("_aug_")[0]
            aug_by_base[(r["level"], base)].add(r["file"].split("_aug_")[1])
        else:
            orig_keys.add((r["level"], stem(r["file"])))
    orphans = [k for k in aug_by_base if k not in orig_keys]
    bad_aug = [k for k in orig_keys if len(aug_by_base.get(k, ())) != 2]
    if orphans:
        problems.append(f"laser crops: {len(orphans)} augmented group(s) with no retained original")
    if bad_aug:
        problems.append(f"laser crops: {len(bad_aug)} retained train original(s) without exactly "
                        f"2 augmented copies, e.g. {bad_aug[:3]}")

    patch_subs = {
        "ViT whole-image path": (vit_src, os.path.join(ws, "Master_Soil_Moisture")),
        "laser-crop path": (laser_src, os.path.join(ws, "Master_Laser_Crops")),
        "repo directory path": (repo_dir, ws),
    }
    wanted = RUN_SCRIPTS + list(args.extra_scripts)
    missing = [f for f in wanted if not os.path.isfile(os.path.join(repo_dir, f))]
    if missing:
        problems.append(f"run-plan script(s) not found in {repo_dir}: {missing}")
    plans = plan_patches(repo_dir, patch_subs, wanted)
    say(f"\n--- Script patch plan ({len(plans)} run-plan scripts; all other scripts are NOT copied) ---")
    for p in plans:
        if p["changed"]:
            say(f"  PATCH  {p['file']}: " + ", ".join(f"{k} x{v}" for k, v in p["counts"].items() if v))
    unchanged = [p["file"] for p in plans if not p["changed"]]
    say(f"  unchanged (copied as is): {len(unchanged)} file(s)")
    other_abs = {p["file"]: [a for a in p["other_abs"] if not a.startswith(ws)]
                 for p in plans}
    other_abs = {k: v for k, v in other_abs.items() if v}

    # Absolute-path safety classification (peer review Gate 2 safety review).
    # Every /data/Grace reference left after patching must be on the read-only
    # allowlist; anything else could address the original seven-source project.
    say("\n--- Absolute-path classification (patched run-plan scripts) ---")
    abs_blockers = []
    for p in plans:
        refs = [a for a in p["other_abs"] if not a.startswith(ws)]
        for a in refs:
            a_clean = a.rstrip("/.")
            if (p["file"], a_clean) in READ_ONLY_ABS:
                say(f"  READ-ONLY  {p['file']}: {a_clean} (lists source names only; never written)")
            else:
                say(f"  BLOCKER    {p['file']}: {a}")
                abs_blockers.append(f"{p['file']} still references {a}")
        for q in p["quoted_abs"]:
            if q.startswith(ws) or (p["file"], q.rstrip("/")) in READ_ONLY_ABS:
                continue
            if q.startswith("/data/Grace/") and q in p["other_abs"]:
                continue  # already classified above
            say(f"  REVIEW     {p['file']}: absolute path literal {q}")
            abs_blockers.append(f"{p['file']} has absolute path literal {q}")
    if not abs_blockers:
        say("  No run-plan script can address the original project except the read-only "
            "source-name listing in 40.")
    problems += abs_blockers

    sept_scripts = {p["file"]: p["september_lines"] for p in plans if p["september_lines"]}
    say("\n--- 'september' in executable lines of run-plan scripts (comments ignored) ---")
    if sept_scripts:
        for fn, lines in sorted(sept_scripts.items()):
            for no, text in lines[:6]:
                say(f"  {fn} L{no}: {text}")
        say("  (Labels and summary printing only: they select no training inputs. With the "
            "sources absent, the by-source rows print '0 images' or are skipped.)")
    else:
        say("  none")

    # Laser-crop exclusion provenance (peer review item: explain the 294 files)
    ex_orig = [r for r in laser if not keep(r) and not r["is_aug"]]
    ex_aug = [r for r in laser if not keep(r) and r["is_aug"]]
    ex_orig_keys = {(r["level"], stem(r["file"])) for r in ex_orig}
    stray = [r["file"] for r in ex_aug
             if (r["level"], r["file"].split("_aug_")[0]) not in ex_orig_keys]
    ex_by = Counter((r["source"], "augmented" if r["is_aug"] else "original", r["split"])
                    for r in laser if not keep(r))
    say("\n--- Laser-crop exclusions: provenance ---")
    say(f"  Excluded {len(ex_orig)} originals + {len(ex_aug)} augmented copies = {len(ex_orig) + len(ex_aug)}")
    for k in sorted(ex_by):
        say(f"    {k[0]:32s} {k[1]:10s} {k[2]:11s} {ex_by[k]}")
    train_ex = sum(1 for r in ex_orig if r["split"] == "train")
    say(f"  Excluded train originals: {train_ex}; each has 2 augmented copies -> {2 * train_ex} expected.")
    if len(ex_aug) != 2 * train_ex:
        problems.append(f"laser exclusions: {len(ex_aug)} augmented files excluded, expected {2 * train_ex}")
    if stray:
        problems.append(f"laser exclusions: {len(stray)} excluded augmented file(s) derived from a "
                        f"RETAINED original, e.g. {stray[:3]}")
    else:
        say("  Every excluded augmented file derives from an excluded September original; "
            "no retained-source crop is removed.")
    kept_from_excl = [r["file"] for r in laser_k if r["source"] in excluded]
    if kept_from_excl:
        problems.append("laser crops: excluded-source file retained")

    # Phase 4B class weights: what the training script will compute
    tr = Counter(r["level"] for r in laser_k if r["split"] == "train")
    tot = sum(tr.values())
    say(f"\n--- Phase 4B weights the training scripts will compute (total={tot} laser-crop train images) ---")
    say("  Weights use the expanded set (originals + 2 augmented copies per image); the uniform "
        "3x factor cancels,\n  so they equal the weights from the 632 originals. Formula as in 17/23: "
        "total / (num_classes * count).")
    say("  " + "  ".join(f"L{lv}:{tot / (NUM_CLASSES * tr.get(lv, 1)):.3f}" for lv in range(NUM_CLASSES)))

    if problems:
        say("\nPREFLIGHT FAILED. Nothing was written.")
        for m in problems:
            say(f"  - {m}")
        say("\nSend this output back. A mismatch here means the datasets on disk differ from "
            "what the Gate 1 audit recorded.")
        sys.exit(1)

    say("\nPREFLIGHT PASSED: retained counts match the Gate 1 audit"
        + ("" if args.exclude == "both" else " (class check skipped for this scope)") + ".")

    n_copy = len(vit_k) + len(laser_k) + 2 * len(yolo_k)
    say(f"Would copy {n_copy} files and exclude "
        f"{len(vit) - len(vit_k)} whole-image, {len(laser) - len(laser_k)} laser-crop, "
        f"{len(yolo) - len(yolo_k)} YOLO images (+ labels).")

    if not args.execute:
        say("\nDRY RUN ONLY. Nothing was written. Re-run with --execute to build the workspace.")
        return

    # ------------------------------------------------------------- execute ---
    prov = os.path.join(ws, "provenance")
    os.makedirs(prov, exist_ok=True)
    manifest_rows, excluded_rows = [], []

    say("\n--- Copying (each file hash-verified against its source) ---")
    for r in vit_k:
        d = copy_verified(r["path"], os.path.join(ws, "Master_Soil_Moisture", r["rel"]))
        manifest_rows.append(("vit_whole_image", r["split"], r["level"], r["source"], r["file"], d))
    for r in laser_k:
        d = copy_verified(r["path"], os.path.join(ws, "Master_Laser_Crops", r["rel"]))
        manifest_rows.append(("vit_laser_crops", r["split"], r["level"], r["source"], r["file"], d))
    for r in yolo_k:
        d = copy_verified(r["path"], os.path.join(ws, "Master_YOLO", r["split_dir"], "images", r["file"]))
        copy_verified(r["label_path"], os.path.join(ws, "Master_YOLO", r["split_dir"], "labels",
                                                    stem(r["file"]) + ".txt"))
        manifest_rows.append(("yolo", r["split"], ",".join(map(str, r["classes"])), r["source"], r["file"], d))
    for name, recs in (("vit_whole_image", vit), ("vit_laser_crops", laser), ("yolo", yolo)):
        for r in recs:
            if not keep(r):
                excluded_rows.append((name, r["split"], r.get("level", ",".join(map(str, r.get("classes", [])))),
                                      r["source"], r["file"]))

    import yaml
    data_yaml = {"path": "./Master_YOLO", "train": "train/images", "val": "valid/images",
                 "test": "test/images", "nc": NUM_CLASSES,
                 "names": {i: f"Level_{i}" for i in range(NUM_CLASSES)}}
    with open(os.path.join(ws, "Master_YOLO", "data.yaml"), "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    with open(os.path.join(prov, "retained_files.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "level_or_classes", "source", "file", "sha256"])
        w.writerows(manifest_rows)
    with open(os.path.join(prov, "excluded_files.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "level_or_classes", "source", "file"])
        w.writerows(excluded_rows)

    # ---- patched scripts
    script_hashes = {}
    diff_lines = []
    for p in plans:
        out_path = os.path.join(ws, p["file"])
        with open(out_path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(p["new"])
        script_hashes[p["file"]] = {
            "original_sha256": hashlib.sha256(p["old"].encode("utf-8", "surrogateescape")).hexdigest(),
            "workspace_sha256": sha256_file(out_path), "patched": p["changed"],
        }
        if p["changed"]:
            diff_lines.append(f"##### {p['file']}  " + ", ".join(f"{k} x{v}" for k, v in p["counts"].items() if v))
            diff = list(difflib.unified_diff(p["old"].splitlines(keepends=True),
                                             p["new"].splitlines(keepends=True),
                                             f"repo/{p['file']}", f"workspace/{p['file']}", n=0))
            diff_lines.extend(diff)
            diff_lines.append("\n")
    with open(os.path.join(prov, "path_patch_report.txt"), "w") as f:
        f.writelines(ln if ln.endswith("\n") else ln + "\n" for ln in diff_lines)
    with open(os.path.join(prov, "september_logic_scan.txt"), "w") as f:
        for fn, lines in sorted(sept_scripts.items()):
            f.write(f"{fn}: {len(lines)} line(s)\n")
            for no, text in lines[:5]:
                f.write(f"    L{no}: {text}\n")
        f.write("\nScripts with remaining absolute /data/Grace paths (unchanged):\n")
        for fn, paths in other_abs.items():
            f.write(f"    {fn}: {paths}\n")

    # ------------------------------------------------------- verification ---
    say("\n--- Post-build verification (workspace re-scanned from disk) ---")
    v_problems, v_notes = [], []
    w_vit = scan_classfolders(os.path.join(ws, "Master_Soil_Moisture"))
    w_laser = scan_classfolders(os.path.join(ws, "Master_Laser_Crops"))
    w_yolo, w_yolo_problems = scan_yolo(os.path.join(ws, "Master_YOLO"))
    v_problems += w_yolo_problems[:20]

    for name, recs, exp in (("ViT whole-image", w_vit, len(vit_k)), ("laser crops", w_laser, len(laser_k)),
                            ("YOLO", w_yolo, len(yolo_k))):
        if len(recs) != exp:
            v_problems.append(f"{name}: workspace has {len(recs)} files, expected {exp}")
        left = [r["file"] for r in recs if r["source"] in excluded or r["source"] == "UNKNOWN"]
        if left:
            v_problems.append(f"{name}: {len(left)} excluded/unknown-source file(s) present, e.g. {left[:3]}")
        else:
            v_notes.append(f"{name}: no file from an excluded source ({excluded}) is present")

    if args.exclude == "both":
        v_problems += compare_expected("workspace ViT whole-image", level_split_counts(w_vit))
        v_problems += compare_expected("workspace laser crops (originals)", level_split_counts(w_laser))
        v_problems += compare_expected("workspace YOLO", level_split_counts(w_yolo))

    # laser: every train original has its two augmented copies
    wa, wo = defaultdict(set), set()
    for r in w_laser:
        if r["split"] != "train":
            continue
        if r["is_aug"]:
            wa[(r["level"], r["file"].split("_aug_")[0])].add(r["file"].split("_aug_")[1])
        else:
            wo.add((r["level"], stem(r["file"])))
    if any(k not in wo for k in wa) or any(len(wa.get(k, ())) != 2 for k in wo):
        v_problems.append("laser crops: augmented-copy structure is not 'exactly 2 per train original'")
    else:
        v_notes.append(f"laser crops: all {len(wo)} train originals have exactly 2 augmented copies, no orphans")

    # ViT vs YOLO: same images per split, same class
    vit_by = {(r["split"], stem(r["file"])): r for r in w_vit}
    yolo_by = {(r["split"], stem(r["file"])): r for r in w_yolo}
    only_vit = set(vit_by) - set(yolo_by)
    only_yolo = set(yolo_by) - set(vit_by)
    if only_vit or only_yolo:
        v_problems.append(f"ViT and YOLO image sets differ: {len(only_vit)} only in ViT, "
                          f"{len(only_yolo)} only in YOLO (examples {sorted(only_vit)[:2]} / {sorted(only_yolo)[:2]})")
    else:
        v_notes.append("ViT whole-image and YOLO contain exactly the same images in every split")
    label_mismatch = [k for k in set(vit_by) & set(yolo_by)
                      if yolo_by[k]["classes"] != [vit_by[k]["level"]]]
    if label_mismatch:
        v_problems.append(f"{len(label_mismatch)} image(s) where the YOLO label class differs from the "
                          f"ViT class folder, e.g. {sorted(label_mismatch)[:3]}")
    else:
        v_notes.append("YOLO label class equals the ViT class folder for every shared image")

    # hash re-check of everything recorded
    bad_hash = 0
    ws_root = {"vit_whole_image": "Master_Soil_Moisture", "vit_laser_crops": "Master_Laser_Crops"}
    for ds, split, lvl, src, fname, digest in manifest_rows:
        if ds in ws_root:
            sp = [d for d in ("train", "validation", "valid", "val", "test") if SPLIT_ALIASES.get(d) == split]
            for d in sp:
                cand = os.path.join(ws, ws_root[ds], d, str(lvl), fname)
                if os.path.exists(cand):
                    bad_hash += sha256_file(cand) != digest
                    break
    if bad_hash:
        v_problems.append(f"{bad_hash} workspace file(s) no longer match their recorded SHA-256")
    else:
        v_notes.append("all class-folder files re-hashed in the workspace match their recorded SHA-256")

    # informational: archival 902-image YOLO build
    arch = os.path.join(repo_dir, "Master_YOLO_Phase5")
    if os.path.isdir(arch) and args.exclude == "both":
        a_recs, _ = scan_yolo(arch)
        a_set = {(r["split"], r["file"]) for r in a_recs}
        w_set = {(r["split"], r["file"]) for r in w_yolo}
        if a_set == w_set:
            v_notes.append(f"cross-check: identical to the archival Master_YOLO_Phase5 build ({len(a_set)} images)")
        else:
            v_notes.append(f"cross-check (informational): differs from archival Master_YOLO_Phase5 -- "
                           f"{len(a_set - w_set)} only in archive, {len(w_set - a_set)} only in workspace")

    for n in v_notes:
        say(f"  OK   {n}")
    for p in v_problems:
        say(f"  FAIL {p}")

    # scripts: no original dataset path may remain
    leftovers = [p["file"] for p in plans
                 if vit_src in p["new"] or laser_src in p["new"]]
    if leftovers:
        say(f"  FAIL original dataset path still present in patched script(s): {leftovers}")
        v_problems.append("patched scripts still contain an original dataset path")
    else:
        say("  OK   no patched script contains an original dataset path")

    status = "VERIFIED" if not v_problems else "FAILED"
    manifest = {
        "status": status, "created_utc": datetime.now(timezone.utc).isoformat(),
        "exclude_scope": args.exclude, "excluded_sources": excluded,
        "paths": {"workspace": ws, "vit_src": vit_src, "laser_src": laser_src, "yolo_src": yolo_src,
                  "repo_dir": repo_dir},
        "git_commit_of_repo": git_commit(repo_dir), "python": sys.version,
        "counts": {"vit_whole_image": len(w_vit), "laser_crops": len(w_laser), "yolo_images": len(w_yolo)},
        "verification_notes": v_notes, "verification_problems": v_problems,
        "scripts": script_hashes,
    }
    with open(os.path.join(prov, "build_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    plan_md = f"""# Gate 3 run plan (five-source rerun)

All commands run from the workspace root with the vit_yolo env active:

    cd {ws}
    pwd        # must print {ws}; every output path in these scripts is relative to this directory
    conda activate vit_yolo

The datasets are already built here. Only the scripts listed below were copied into the workspace;
the download, consolidation, crop, augmentation, YOLO-prep, orchestrator and fingerprint scripts are
deliberately absent, so they cannot be launched here.
The existing noise-augmented copies were filtered, not regenerated, so step 15 is not run either.
Existing seven-source results are untouched; everything below writes inside this workspace only.

## ViT training (fixed configurations, unchanged hyperparameters)
    python 09c_vit_training_phase1.py                      # Phase 1
    python 09_vit_training_phase1_phase2.py                # Phase 2
    python 13_vit_training_phase3.py                       # Phase 3
    for s in 42 123 456 789 1024; do python 22_vit_training_phase4a_multiseed.py $s; done   # Phase 4A
    for s in 42 123 456 789 1024; do python 23_vit_training_phase4b_multiseed.py $s; done   # Phase 4B

## ViT evaluation
    python 09d_evaluate_phase1.py
    python 09b_evaluate_phase1_phase2.py
    python 10_metrics_phase1_phase2.py
    python 14_vit_metrics_phase3.py
    python 24_vit_metrics_multiseed.py
    python 25_paired_significance_multiseed.py
    python 26_vit_full_classification_report_multiseed.py

## YOLOv8 training and evaluation
    python 38_yolov8_training_phase5.py
    python 32_yolov8_training_phase6.py
    python 39_yolov8_training_phase7.py
    for n in 5 6 7; do python 40_yolov8_eval_by_source.py --model ./runs/detect/yolo_results/phase${{n}}_soil_moisture_yolo/weights/best.pt --label "Phase $n"; done

## Review before relying on any output
- provenance/september_logic_scan.txt: scripts that mention September (diagnostics 42 and 53 and
  parts of 49 to 52 are September-specific and are not part of a September-free rerun).
- provenance/path_patch_report.txt: the exact diff of every patched script (paths only).
- Class weights for Phase 4B are computed at run time from the new training data; check the printed
  weights against the Gate 1 preview.
"""
    with open(os.path.join(prov, "RUN_PLAN.md"), "w") as f:
        f.write(plan_md)
    with open(os.path.join(prov, "build_log.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")

    say(f"\nWORKSPACE STATUS: {status}")
    say(f"Provenance written to {prov}/ (build_manifest.json, retained_files.csv, excluded_files.csv, "
        f"path_patch_report.txt, september_logic_scan.txt, RUN_PLAN.md, build_log.txt)")
    if status != "VERIFIED":
        say("Verification failed. Do not start any training. Send this output back.")
        sys.exit(1)
    say(f"\nNext: review {prov}/RUN_PLAN.md, then start the Gate 3 runs from {ws}.")


if __name__ == "__main__":
    main()
