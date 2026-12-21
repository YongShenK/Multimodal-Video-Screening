"""Benchmark local, independently labelled videos against the deployed screening pipeline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import sys

import av
import numpy as np

from external_eval import (
    FP_VERSION,
    PROJECT,
    fingerprints,
    overlap_exclusions,
    reference_fingerprints,
    save_json,
    wilson,
)
from model import LABELS, sha256
from screening_pipeline import screen


def read_labels(manifest):
    collection_hash = sha256(manifest)
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"path", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns path,label.")
        for number, row in enumerate(reader, 2):
            label = (row["label"] or "").strip().lower()
            filename = (row["path"] or "").strip()
            if not filename or label not in LABELS:
                raise ValueError(
                    f"Row {number} needs a local path and one reference label from {', '.join(LABELS)}."
                )
            # Include row number in the identifier so same-file copies resolve independently in the audit.
            key = hashlib.sha256(f"{collection_hash}:{number}".encode()).hexdigest()
            rows.append({"id": key, "truth": label, "path": (manifest.parent / filename).resolve()})
    if not rows:
        raise ValueError("The supplied CSV contains no labelled clips.")
    return rows, collection_hash


def pipeline_identity(model, mode, audience="general"):
    with np.load(model, allow_pickle=False) as f:
        config = json.loads(str(f["metadata"]))
    files = {"classifier": model, "audience_settings": model.with_name("audience.metrics.json")}
    if config.get("weights_file"):
        files["visual_encoder"] = model.with_name(config["weights_file"])
    modules = ["model", "video_orientation", "screening_pipeline", "audience", "review_policy"]
    revised = model.name == "clip.npz" and model.with_name("video-head.npz").is_file()
    if revised:
        files["video_head"] = model.with_name("video-head.npz")
        files["whole_clip_rule"] = model.with_name("whole-clip-rule.json")
        modules.append("video_head")
    if config["encoder"] == "clip":
        files["fight_cue"] = model.with_name("violence-cue.npz")
        files["fight_cutoff"] = model.with_name("violence-cutoff.json")
        modules.append("violence_cue")
    if mode != "frames":
        files[f"fusion-{mode}"] = model.with_name(
            ("video-fusion-" if revised else "fusion-") + mode + ".npz"
        )
        if audience == "general":
            files["text_operating_point"] = model.with_name("text-operating-point.json")
        modules.extend(["modality_study", "text_branch", "prepare_text"])
        assets = model.parent.parent / "weights" / "text"
        for component in ("hate", "speech"):
            for path in sorted((assets / component).glob("*")):
                if path.is_file():
                    files[f"text/{component}/{path.name}"] = path
        spec = util.find_spec("rapidocr")
        if mode == "all" and spec and spec.origin:
            for path in sorted((Path(spec.origin).parent / "models").glob("*.onnx")):
                files[f"ocr/{path.name}"] = path
    for module in modules:
        spec = util.find_spec(module)
        if spec and spec.origin:
            files[module + ".py"] = Path(spec.origin)
    hashes = {key: sha256(path) if path.is_file() else None for key, path in sorted(files.items())}
    versions = {"python": sys.version.split()[0]}
    for package in (
        "av",
        "numpy",
        "scipy",
        "torch",
        "torchvision",
        "ultralytics",
        "transformers",
        "rapidocr",
        "onnxruntime",
        "py3langid",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    identity = {"audience": audience, "modalities": mode, "sha256": hashes, "versions": versions}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return signature, identity


def assess(args):
    rows, collection_hash = read_labels(args.manifest)
    progress = getattr(args, "progress", False)
    if progress:
        print(f"Checking dataset overlap for {len(rows)} submitted clips…", flush=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    ref_digest, refs = reference_fingerprints(args.tikharm, args.cache, args.workers)
    audience = getattr(args, "audience", "general")
    model_id, pipeline = pipeline_identity(args.model, args.mode, audience)
    local, exclusions = [], []

    def excluded(row, reason):
        exclusions.append(
            {"id": row["id"], "sha256": row.get("sha256"), "truth": row["truth"], "reason": reason}
        )

    for row in rows:
        try:
            row["sha256"] = sha256(row["path"])
        except (OSError, PermissionError):
            excluded(row, "missing_or_unreadable_file")
            continue
        local.append(row)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        prints = list(pool.map(lambda r: fingerprints(r["path"]), local))
    duplicates = overlap_exclusions(local, prints, refs)
    predictions, eligible = [], []
    total = len(local) - len(duplicates)
    for i, row in enumerate(local):
        if i in duplicates:
            excluded(row, duplicates[i])
            continue
        eligible.append(row)
        if progress:
            print(f"Screening clip {len(eligible)} of {total}…", flush=True)
        try:
            result = screen(row["path"], args.model, audience=audience, modalities=args.mode)
        except (ValueError, RuntimeError, OSError, av.FFmpegError) as err:
            excluded(row, "inference_failed:" + type(err).__name__)
            continue
        if result["model_sha256"] != pipeline["sha256"]["classifier"]:
            raise RuntimeError("Model changed during evaluation.")
        if result.get("category_model_sha256") != pipeline["sha256"].get("video_head"):
            raise RuntimeError("The intended four-category classifier was not used.")
        policy = result.get("review_policy", {})
        predictions.append(
            {
                "id": row["id"],
                "sha256": row["sha256"],
                "truth": row["truth"],
                "label": result["label"],
                "branch_coverage": result["coverage"],
                "four_class_source": result["four_class_source"],
                "scores": result["scores"],
                "category_model_sha256": result.get("category_model_sha256"),
                "fusion_model_sha256": result.get("fusion_model_sha256"),
                "whole_clip_rule_sha256": result.get("whole_clip_rule_sha256"),
                "content_review": result["review_recommended"],
                "review_state": policy.get("state"),
                "evidence_sources": policy.get("evidence_sources", []),
                "technical_retry": policy.get("technical_retry"),
                "analysis_complete": result.get("analysis_complete"),
            }
        )
    supported = {r["truth"] for r in predictions}
    confusion, per_class, recalls = {}, {}, []
    for label in LABELS:
        members = [r for r in predictions if r["truth"] == label]
        counts = Counter(r["label"] for r in members)
        if members:
            confusion[label] = {k: counts[k] for k in LABELS}
            recalls.append(counts[label] / len(members))
            per_class[label] = {
                "scored": len(members),
                "recall": recalls[-1],
                "wilson_95": wilson(counts[label], len(members)),
            }
    correct = sum(r["label"] == r["truth"] for r in predictions)
    n = len(predictions)
    tp = sum(r["content_review"] and r["truth"] != "safe" for r in predictions)
    fp = sum(r["content_review"] and r["truth"] == "safe" for r in predictions)
    fn = sum(not r["content_review"] and r["truth"] != "safe" for r in predictions)
    tn = n - tp - fp - fn
    result = {
        "task": "user_labelled_external_videos",
        "audience": audience,
        "modalities": args.mode,
        "pipeline_sha256": model_id,
        "pipeline": pipeline,
        "manifest_sha256": collection_hash,
        "reference_manifest_sha256": ref_digest,
        "reference_clips": len(refs),
        "reference_clips_with_visual_fingerprints": sum(v is not None for v in refs.values()),
        "fingerprint_version": FP_VERSION,
        "overlap_screen": "SHA-256 plus three time-aligned dHashes, channel means and duration across all indexed TikHarm splits and within the upload set. Cropped, edited or related scenes may remain.",
        "submitted": len(rows),
        "eligible": len(eligible),
        "scored": n,
        "submitted_by_class": dict(Counter(r["truth"] for r in rows)),
        "eligible_by_class": dict(Counter(r["truth"] for r in eligible)),
        "scored_classes": [lab for lab in LABELS if lab in supported],
        "unassessed_classes": [lab for lab in LABELS if lab not in supported],
        "accuracy": correct / n if n else None,
        "macro_recall_on_scored_classes": sum(recalls) / len(recalls) if recalls else None,
        "accuracy_wilson_95": wilson(correct, n),
        "per_class": per_class,
        "content_review_by_source_safe_unsafe": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
        },
        "review_state_counts": dict(
            Counter(r["review_state"] or "unreported" for r in predictions)
        ),
        "confusion_actual_by_predicted": confusion,
        "predicted_columns": list(LABELS),
        "coverage_counts": {
            s: dict(Counter(r["branch_coverage"].get(s, "unreported") for r in predictions))
            for s in ("visual", "speech", "ocr")
        },
        "category_decision_source_counts": dict(
            Counter(r["four_class_source"] for r in predictions)
        ),
        "exclusion_counts": dict(Counter(r["reason"] for r in exclusions)),
        "interpretation": "Metrics use scored clips with independently supplied reference labels. Unobserved truth classes have no recall estimate. Wilson intervals assume independent clips. Branch coverage reports what ran; it does not establish transcription or OCR accuracy.",
    }
    if pipeline_identity(args.model, args.mode, audience)[0] != model_id:
        raise RuntimeError("Screening code, settings or weights changed during evaluation.")
    save_json(
        args.output.with_name(args.output.stem + ".audit.json"),
        {"exclusions": exclusions, "predictions": predictions},
    )
    save_json(args.output, result)
    print(
        f"Scored {n}/{len(rows)} submitted clips across {len(supported)} truth classes. Report: {args.output}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="CSV path,label. Relative video paths resolve beside this CSV."
    )
    parser.add_argument("--model", type=Path, default=PROJECT / "models/clip.npz")
    parser.add_argument("--mode", choices=("all", "frames", "speech"), default="all")
    parser.add_argument("--audience", choices=("general", "under16"), default="general")
    parser.add_argument("--tikharm", type=Path, default=PROJECT / "data/manifest.csv")
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT / "data/external-rlvs",
        help="Local directory for reusable TikHarm overlap fingerprints",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "reports/user-uploads.metrics.json"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 17), metavar="1-16", default=6)
    parser.add_argument(
        "--progress", action="store_true", help="Print the current evaluation phase and clip count."
    )
    try:
        assess(parser.parse_args())
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
