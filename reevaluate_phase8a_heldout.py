#!/usr/bin/env python3
"""Read-only Phase 8A.4 checkpoint reevaluation; no training or source changes.

Reproduces the recovered 13_confound_characterization.py held-out cohort
construction, preprocessing, model head and numeric training label convention.
Reports the historical extra remap as a diagnostic, not as a valid accuracy.
The stored checkpoint may represent the final epoch (shallow state_dict bug).
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = {"v4": (471, 351), "v4-UV": (575, 202), "September": (671, 68)}
SPLITS = ("train", "validation", "test")
CLASSES = list(range(11))
SOURCE_SHA = "39f6550c7011ebdbb4131f4b6f86fe6e6a8028e8e85d9201bc171846d9f42097"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def source_name(f):
    if f.startswith("Soil-Moisture-v4-") and "-IR-" not in f and "-UV-" not in f:
        return "v4"
    for prefix, name in (
        ("Soil-Moisture-v4-IR-", "v4-IR"),
        ("Soil-Moisture-v4-UV-", "v4-UV"),
        ("Soil-Moisture-IR-", "IR"),
        ("Soil-Moisture-1_", "5sagf"),
        ("Soil_Moisture_September-", "September"),
        ("Soil_Moisture_Stir_September-", "Stir-Sept"),
    ):
        if f.startswith(prefix):
            return name
    return "Unknown"

def inventory(root):
    rows = []
    for split in SPLITS:
        for label in CLASSES:
            folder = root / split / str(label)
            if not folder.is_dir():
                # Match original HeldOutDataset, which skipped absent class dirs.
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    if not p.is_file():
                        raise RuntimeError(f"Not a file: {p}")
                    rows.append((split, label, p, source_name(p.name)))
    return rows

def summarize(rows, pred_key):
    from collections import Counter
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, confusion_matrix, cohen_kappa_score)
    import numpy as np
    y = [r["true_label"] for r in rows]
    p = [r[pred_key] for r in rows]
    if not y:
        raise RuntimeError("Empty evaluation cohort")
    delta = np.abs(np.asarray(y) - np.asarray(p))
    qwk = float(cohen_kappa_score(y, p, labels=CLASSES, weights="quadratic"))
    present = sorted(set(y))
    return {
        "n": len(y), "correct": sum(a == b for a, b in zip(y, p)),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy_observed_classes": float(balanced_accuracy_score(y, p)),
        "macro_f1_all_11_classes": float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)),
        "macro_f1_observed_true_classes": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "mae": float(delta.mean()), "within_1_accuracy": float((delta <= 1).mean()),
        "quadratic_weighted_kappa": qwk if np.isfinite(qwk) else None,
        "classes_present": present, "class_counts": dict(sorted(Counter(y).items())),
        "confusion_matrix_labels_0_to_10": confusion_matrix(y, p, labels=CLASSES).tolist(),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data", type=Path, default=Path("/data/Grace/Master_Soil_Moisture"))
    parser.add_argument("--mambavision", type=Path, default=Path("/data/Grace/MambaVision"))
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "paper2_evidence_exports")
    args = parser.parse_args()
    repo, data = args.repo.resolve(), args.data.resolve()
    original = repo / "13_confound_characterization.py"
    original_sha = sha256(original)
    if original_sha != SOURCE_SHA:
        raise RuntimeError("Original script hash differs from recovered evidence. Stop and review source version.")
    for split in SPLITS:
        if not (data / split).is_dir():
            raise RuntimeError(f"Missing split: {data / split}")
    names = sorted(p.name for p in (data / "train").iterdir())
    if sorted(names) != sorted(str(i) for i in CLASSES):
        raise RuntimeError(f"Unexpected training-folder mapping: {names}")
    legacy = {i: int(n) for i, n in enumerate(names)}
    rows = inventory(data)
    if any(r[3] == "Unknown" for r in rows):
        raise RuntimeError("Unrecognized acquisition prefix: inspect inventory before proceeding.")
    if len(rows) != 1026:
        raise RuntimeError(f"Unexpected original cohort size: {len(rows)} (expected 1026).")
    cohorts = {}
    for source, expected in EXPECTED.items():
        train = [r for r in rows if r[0] == "train" and r[3] != source]
        val = [r for r in rows if r[0] == "validation" and r[3] != source]
        heldout = [r for r in rows if r[3] == source]
        if (len(train), len(heldout)) != expected:
            raise RuntimeError(f"{source}: cohort counts {(len(train), len(heldout))} differ from {expected}")
        path = repo / "results" / "phase8a" / f"heldout_{source}_model.pth"
        historic_path = repo / "results" / "phase8a" / f"heldout_{source}.json"
        historic = json.loads(historic_path.read_text())
        if historic["held_out_dataset"] != source or historic["n_test_images"] != len(heldout) or historic["train_set_size"] != len(train):
            raise RuntimeError(f"Historical JSON cohort mismatch: {source}")
        if not path.is_file():
            raise RuntimeError(f"Missing checkpoint: {path}")
        cohorts[source] = (path, historic_path, historic, train, val, heldout)

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    sys.path.insert(0, str(args.mambavision.resolve()))
    import torch
    from torch import nn
    from torchvision import transforms
    from mambavision import models
    import cv2
    from PIL import Image
    torch.backends.cudnn.enabled = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run in mambavision environment on cluster.")
    device = torch.device("cuda")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def predict(model, samples, batch_size):
        result = []
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                batch = samples[start:start + batch_size]
                tensors = []
                for split, label, path, source in batch:
                    im = cv2.imread(str(path))
                    if im is None:
                        raise RuntimeError(f"Unreadable image: {path}")
                    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                    im = cv2.resize(im, (224, 224))
                    tensors.append(transform(Image.fromarray(im)))
                logits = model(torch.stack(tensors).to(device))
                if logits.shape != (len(batch), 11) or not torch.isfinite(logits).all().item():
                    raise RuntimeError("Invalid output shape or nonfinite logits")
                preds = logits.argmax(dim=1).cpu().tolist()
                for (split, label, path, source), pred in zip(batch, preds):
                    result.append({"split": split, "path": str(path.relative_to(data)),
                                   "source": source, "true_label": label,
                                   "numeric_prediction": pred, "legacy_remapped_prediction": legacy[pred]})
        return result

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Evaluation of existing saved weights only; not retraining or best-epoch recovery.",
        "limitations": [
            "Original best_state = model.state_dict() may alias live weights. Saved checkpoint cannot be assumed to represent the best validation epoch.",
            "Historical extra alphabetical-folder remapping is evaluated only to check reproduction, not as a scientifically valid prediction convention.",
            "Image-level, single-source held-outs do not establish physical-sample independence.",
            "Validation batches are ordered deterministically; original filesystem ordering may differ.",
        ],
        "original_script_sha256": original_sha,
        "reevaluation_script_sha256": sha256(Path(__file__).resolve()),
        "data_root": str(data), "inventory_n": len(rows),
        "inventory_sha256_paths_and_labels": hashlib.sha256(
            json.dumps([(s, y, str(p.relative_to(data)), src) for s, y, p, src in rows]).encode()
        ).hexdigest(),
        "legacy_mapping": legacy, "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "opencv_version": cv2.__version__, "cudnn_enabled": torch.backends.cudnn.enabled,
        "runs": {},
    }
    for source, (path, historic_path, historic, train, val, heldout) in cohorts.items():
        print(f"\n{source}: train={len(train)}, validation={len(val)}, heldout={len(heldout)}", flush=True)
        model = models.mamba_vision_S(pretrained=False)
        model.head = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.head.in_features, 11))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.to(device).eval()
        # Original held-out inference was single-image, validation batch size 16.
        test_rows = predict(model, heldout, 1)
        val_rows = predict(model, val, 16)
        corrected = summarize(test_rows, "numeric_prediction")
        remapped = summarize(test_rows, "legacy_remapped_prediction")
        current_val = summarize(val_rows, "numeric_prediction")
        old_acc = historic["held_out_accuracy"]
        matched = abs(remapped["accuracy"] - old_acc) < 1e-10
        report["runs"][source] = {
            "checkpoint": str(path), "checkpoint_sha256": sha256(path),
            "historical_result": historic, "historical_json_sha256": sha256(historic_path),
            "corrected_heldout": corrected, "legacy_remapped_heldout_diagnostic": remapped,
            "legacy_accuracy_matches_historical": matched,
            "saved_checkpoint_in_domain_validation": current_val,
            "heldout_predictions": test_rows, "validation_predictions": val_rows,
        }
        print(f"  historical={old_acc*100:.2f}% | reproduced legacy={remapped['accuracy']*100:.2f}% | corrected={corrected['accuracy']*100:.2f}%", flush=True)
        print(f"  legacy match={matched} | saved checkpoint validation={current_val['accuracy']*100:.2f}% | observed classes={corrected['classes_present']}", flush=True)
        del model
        torch.cuda.empty_cache()

    report["all_legacy_accuracies_reproduced"] = all(v["legacy_accuracy_matches_historical"] for v in report["runs"].values())
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = outdir / f"phase8a_heldout_reevaluation_{stamp}.json"
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"\nUPLOAD REPORT: {out}", flush=True)
    if not report["all_legacy_accuracies_reproduced"]:
        print("WARNING: historical accuracy reproduction mismatch; investigate before replacing manuscript values.", flush=True)

if __name__ == "__main__":
    main()
