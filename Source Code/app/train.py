"""Train a frame classifier with clip labels; choose a threshold on validation videos."""
import argparse
import csv
import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import (FEATURE_VERSION, LABELS, PROJECT, FrameEncoder, classify, frame_scores,
                   pool_scores, sample_frames, sha256)


SPLITS = ("train", "val", "test")


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".npz") as dest:
        name = dest.name
    try:
        np.savez_compressed(name, **arrays)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_manifest(manifest, limit, seed):
    records, seen = [], defaultdict(list)
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"path", "label", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs path, label and split columns.")
        for row in reader:
            path = manifest.parent / row["path"]
            label, split = row["label"], row["split"]
            if split not in SPLITS or label not in LABELS or not path.is_file():
                raise ValueError(f"Invalid manifest row {reader.line_num}: check path, label and split.")
            digest = row.get("sha256") or sha256(path)
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"Invalid SHA-256 for row {reader.line_num}.")
            seen[digest].append((path, label, split, digest))
    excluded_duplicates = 0
    for copies in seen.values():
        if len({(label, split) for _, label, split, _ in copies}) == 1:
            records.append(copies[0])
            excluded_duplicates += len(copies) - 1
        else:
            excluded_duplicates += len(copies)
    rng = np.random.default_rng(seed)
    chosen = []
    for split in SPLITS:
        for label in LABELS:
            subset = sorted((r for r in records if r[1:3] == (label, split)), key=lambda r: r[3])
            if not subset:
                raise ValueError(f"No distinct {label} videos in {split}. Check split assignments.")
            if limit and len(subset) > limit:
                subset = [subset[i] for i in sorted(rng.choice(len(subset), limit, replace=False))]
            chosen.extend(subset)
    return chosen, excluded_duplicates


def prepare_clip(record, config, cache):
    path, _, _, digest = record
    cached = cache / f"{digest}.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as saved:
            return cached, saved["features"], None, None
    try:
        frames, timestamps, duration, _ = sample_frames(path, config["sample_interval"], config["max_frames"])
    except ValueError as exc:
        if not str(exc).startswith(("Cannot decode video", "No readable frames", "This file contains no video stream")):
            raise
        return cached, None, None, str(exc)
    return cached, None, (frames, timestamps, duration), None


def iter_clips(records, config, cache, workers):
    # Bound queued images; share the encoder only on the calling thread.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = iter(records)
        waiting = deque()
        for record in items:
            waiting.append((record, pool.submit(prepare_clip, record, config, cache)))
            if len(waiting) == workers:
                break
        while waiting:
            record, future = waiting.popleft()
            prepared = future.result()
            following = next(items, None)
            if following is not None:
                waiting.append((following, pool.submit(prepare_clip, following, config, cache)))
            yield record, prepared


def fit_head(videos, seed):
    # Give each video equal weight within its class regardless of frame count.
    totals = Counter(label for _, label, _ in videos)
    features = np.concatenate([x for _, _, x in videos])
    labels = np.concatenate([np.full(len(x), label) for _, label, x in videos])
    weights = np.concatenate([np.full(len(x), 1 / (len(x) * totals[label])) for _, label, x in videos])
    weights *= len(videos) / weights.sum()
    scaler = StandardScaler().fit(features, sample_weight=weights)
    head = LogisticRegression(C=1., max_iter=500, random_state=seed)
    head.fit(scaler.transform(features), labels, sample_weight=weights)
    return {k: np.array(v, dtype=np.float32) for k, v in
            dict(mean=scaler.mean_, scale=scaler.scale_, coef=head.coef_, intercept=head.intercept_).items()}


def evaluate(videos, arrays, threshold):
    predictions = []
    for digest, true_label, features in videos:
        observations = frame_scores(features, arrays)
        scores = pool_scores(observations)
        pred = classify(scores, threshold)
        predictions.append({"sha256": digest, "actual": LABELS[true_label], "predicted": LABELS[pred],
                            "review_recommended": bool(pred or np.any(1 - observations[:, 0] >= threshold)),
                            "scores": dict(zip(LABELS, map(float, scores)))})
    truth, predicted = ([p[k] for p in predictions] for k in ("actual", "predicted"))
    report = classification_report(truth, predicted, labels=list(LABELS), output_dict=True, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=list(LABELS))
    review_matrix = confusion_matrix([p["actual"] != "safe" for p in predictions],
                                     [p["review_recommended"] for p in predictions], labels=[False, True])
    return {"n_videos": len(truth), "accuracy": float(accuracy_score(truth, predicted)),
            "macro_f1": report["macro avg"]["f1-score"], "per_class": {k: report[k] for k in LABELS},
            "confusion_matrix_actual_by_predicted": matrix.tolist(),
            "safe_false_flag_rate": float(matrix[0, 1:].sum() / matrix[0].sum()),
            "harmful_content_miss_rate": float(matrix[1:, 0].sum() / matrix[1:].sum()),
            "review_action": {"safe_clips_sent_for_review_rate": float(review_matrix[0, 1] / review_matrix[0].sum()),
                              "unsafe_clips_missed_rate": float(review_matrix[1, 0] / review_matrix[1].sum()),
                              "matrix_actual_by_action_safe_unsafe_order": review_matrix.tolist()}}, predictions


def train(args):
    if (not np.isfinite(args.sample_interval) or args.sample_interval <= 0 or args.max_frames < 2
            or args.limit_per_class < 0 or not (1 <= args.workers <= 32)):
        raise ValueError("Use a positive sample interval, at least two frames, a nonnegative limit and 1–32 workers.")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = None
    config = dict(feature_version=FEATURE_VERSION, labels=LABELS, encoder=args.encoder,
                  sample_interval=args.sample_interval, max_frames=args.max_frames)
    if args.encoder in {"yolo", "clip"}:
        if args.weights is None or not args.weights.is_file():
            raise ValueError("Supply --weights with the local checkpoint for the selected encoder.")
        digest = sha256(args.weights)
        checkpoint = output.parent / f"encoder-{digest[:16]}{args.weights.suffix}"
        if not checkpoint.is_file() or sha256(checkpoint) != digest:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                shutil.copyfile(args.weights, temp_path)
                os.replace(temp_path, checkpoint)
            finally:
                temp_path.unlink(missing_ok=True)
        config.update(weights_file=checkpoint.name, weights_sha256=digest)
    manifest_hash = sha256(args.manifest)
    records, duplicates = read_manifest(args.manifest, args.limit_per_class, args.seed)
    cache = args.cache / f"v{FEATURE_VERSION}-{args.encoder}-{config.get('weights_sha256', '')[:16]}-{args.sample_interval:g}s-{args.max_frames}f"
    encoder = FrameEncoder(args.encoder, checkpoint, args.device)
    clips, skipped = defaultdict(list), []
    started = time.perf_counter()
    for index, (record, prepared) in enumerate(iter_clips(records, config, cache, args.workers), 1):
        _, label, split, digest = record
        cached, features, frames, problem = prepared
        if problem:
            skipped.append(dict(sha256=digest, split=split, label=label, reason=problem))
        else:
            if features is None:
                images, timestamps, duration = frames
                features = encoder.encode(images)
                atomic_npz(cached, features=features, timestamps=timestamps, duration=duration)
            clips[split].append((digest, LABELS.index(label), features))
        if index == 1 or index % 25 == 0 or index == len(records):
            print(f"Extracted/loaded {index}/{len(records)} clips; unreadable {len(skipped)}", flush=True)
    for split in SPLITS:
        if {y for _, y, _ in clips[split]} != set(range(len(LABELS))):
            raise ValueError(f"At least one class has no decodable videos in {split}.")
    arrays = fit_head(clips["train"], args.seed)
    val_labels = [label for _, label, _ in clips["val"]]
    val_scores = [pool_scores(frame_scores(x, arrays)) for _, _, x in clips["val"]]
    def val_objective(t):
        pred = [classify(p, t) for p in val_scores]
        return f1_score(val_labels, pred, labels=list(range(4)), average="macro", zero_division=0), -abs(t - 0.5)
    config["threshold"] = float(max(np.linspace(0.05, 0.95, 91), key=val_objective))
    config.update(manifest_sha256=manifest_hash, limit_per_class=args.limit_per_class, seed=args.seed)
    metrics = {
        "model_config": config, "evaluation_unit": "video", "label_order": LABELS,
        "split_counts": {s: dict(Counter(LABELS[y] for _, y, _ in clips[s])) for s in SPLITS},
        "duplicate_entries_excluded_in_training": duplicates, "unreadable_videos": skipped,
        "threshold_selection": "Maximum validation video-level macro F1, ties closest to 0.5.",
        "segment_validation": "Whole-video labels provide no reference segment boundaries.",
    }
    metrics["validation"], _ = evaluate(clips["val"], arrays, config["threshold"])
    metrics["test"], predictions = evaluate(clips["test"], arrays, config["threshold"])
    metrics["elapsed_seconds_including_cache_reads"] = time.perf_counter() - started
    atomic_npz(output, metadata=json.dumps(config), **arrays)
    metrics["model_sha256"] = sha256(output)
    output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    output.with_suffix(".test.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    print(f"Saved {output}; test n={len(predictions)}, macro F1={metrics['test']['macro_f1']:.3f}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "data/manifest.csv")
    parser.add_argument("--output", type=Path, default=PROJECT / "models/screening.npz")
    parser.add_argument("--cache", type=Path, default=PROJECT / "data/features")
    parser.add_argument("--encoder", choices=("baseline", "yolo", "clip"), default="baseline")
    parser.add_argument("--weights", type=Path, help="Local pretrained visual encoder checkpoint")
    parser.add_argument("--device", default="cpu", help="Encoder device, e.g. cpu or 0")
    parser.add_argument("--sample-interval", type=float, default=2.)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--workers", "--decode-workers", type=int, default=4, help="Number of CPU video decoders to prefetch")
    parser.add_argument("--limit-per-class", type=int, default=0, help="Optional seeded cap per class per split")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=4):
            train(args)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
