"""Resume local transcript, OCR and feature extraction by video content hash."""

import argparse
import csv
import json
import os
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from prepare_text import TEXT_VERSION as VERSION

ROOT = Path(__file__).resolve().parent


def ordered_rows(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as inp:
        rows = list(csv.DictReader(inp))
    groups = {}
    for r in rows:
        groups.setdefault((r["split"], r["label"]), []).append(r)
    for key, group in groups.items():
        group.sort(key=lambda r: r["sha256"])
        random.Random("capstone-paired-2026-" + "-".join(key)).shuffle(group)
    return [
        g[i]
        for i in range(max(map(len, groups.values())))
        for _, g in sorted(groups.items())
        if i < len(g)
    ]


def init_worker():
    import torch, cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def process(item):
    from text_branch import analyze_text, score_features

    src, digest, assets, scratch, keep_text, record_errors = item
    folder = scratch / VERSION
    dest = folder / (digest + ".npz")
    if dest.is_file():
        return "cached"
    result = analyze_text(src, "all", assets, include_text=keep_text)
    if result["errors"] and not record_errors:
        return "error:" + json.dumps(result["errors"])
    arrays = {
        "coverage": json.dumps(result["coverage"]),
        "errors": json.dumps(result["errors"]),
        "languages": json.dumps(result["languages"]),
        "observations": json.dumps(result["observations"]),
    }
    for s in ("speech", "ocr"):
        arrays[s] = np.array(result["embeddings"][s] + score_features(result, s), dtype=np.float32)
    if keep_text:
        arrays["recognized_text"] = json.dumps(result["recognized_text"], ensure_ascii=False)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.csv")
    parser.add_argument(
        "--external-rlvs",
        action="store_true",
        help="Process every clip in a frozen external holdout.csv instead of internal splits",
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "data/text-features")
    parser.add_argument("--assets", type=Path, default=ROOT / "weights/text")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--limit-per-stratum",
        type=int,
        default=0,
        help="Maximum per class and data split; zero processes all",
    )
    parser.add_argument(
        "--keep-recognized-text",
        action="store_true",
        help="Store English speech and OCR text privately inside the feature cache",
    )
    parser.add_argument(
        "--record-errors",
        action="store_true",
        help="Persist explicit missing-branch statuses for clips with repeatable decode failures",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.limit_per_stratum < 0:
        parser.error("Invalid worker count or stratum limit.")
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[env] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    folder = args.cache / VERSION
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    jobs = []
    if args.external_rlvs:
        from model import sha256

        metadata = json.loads(args.manifest.with_suffix(".json").read_text(encoding="utf-8"))
        if sha256(args.manifest) != metadata["holdout_manifest_sha256"] or args.limit_per_stratum:
            parser.error("The external evaluation requires the complete verified holdout.")
        with args.manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = ordered_rows(args.manifest)
    for row in rows:
        key = (row.get("split"), row.get("label"))
        counts[key] = counts.get(key, 0) + 1
        if args.limit_per_stratum and counts[key] > args.limit_per_stratum:
            continue
        if (folder / (row["sha256"] + ".npz")).is_file():
            continue
        jobs.append(
            (
                args.manifest.parent / row["path"],
                row["sha256"],
                args.assets,
                args.cache,
                args.keep_recognized_text,
                args.record_errors,
            )
        )
    print(f"Queued {len(jobs)} new clips, {args.workers} workers", flush=True)
    started = time.perf_counter()
    errors = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for i, outcome in enumerate(pool.map(process, jobs), 1):
            if outcome.startswith("error"):
                errors[outcome] = errors.get(outcome, 0) + 1
            if i == 1 or i % 24 == 0 or i == len(jobs):
                print(
                    f"{i}/{len(jobs)} in {time.perf_counter()-started:.1f}s, errors={errors}",
                    flush=True,
                )
    if errors:
        raise SystemExit("Some video analyses failed; completed cache entries are reusable.")


if __name__ == "__main__":
    main()
