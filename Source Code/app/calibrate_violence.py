"""Fix the physical-fighting cue cutoff using safe TikHarm validation videos."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from external_eval import save_json
from model import PROJECT, sha256
from violence_cue import PROMPTS, WEIGHT, load_anchors, score_cue


def calibrate(manifest, model, cue, cache, output):
    manifest_id = sha256(manifest)
    with np.load(model, allow_pickle=False) as f:
        cfg = json.loads(str(f["metadata"]))
    if (
        cfg["encoder"] != "clip"
        or cfg["weights_sha256"] != WEIGHT
        or cfg["manifest_sha256"] != manifest_id
        or cfg["limit_per_class"]
    ):
        raise ValueError(
            "Calibration requires the complete matching TikHarm CLIP model and manifest."
        )
    if sha256(model.parent / cfg["weights_file"]) != WEIGHT:
        raise ValueError("The installed visual checkpoint differs from the cue image encoder.")
    anchors = load_anchors(cue, cue.stat().st_mtime_ns, WEIGHT)
    with np.load(cue, allow_pickle=False) as f:
        if json.loads(str(f["protocol"])) != PROMPTS or anchors.shape != (2, 512):
            raise ValueError(
                "Frozen cue vectors or prompt set do not match the specified protocol."
            )
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and r["label"] == "safe"]
    if not rows or len(set(r["sha256"] for r in rows)) != len(rows):
        raise ValueError("No unique safe validation sample.")
    folder = cache / (
        f"v{cfg['feature_version']}-clip-{WEIGHT[:16]}-"
        f"{cfg['sample_interval']:g}s-{cfg['max_frames']}f"
    )
    margins = []
    for r in rows:
        with np.load(folder / (r["sha256"] + ".npz"), allow_pickle=False) as f:
            embeddings, times = f["features"], f["timestamps"]
        if (
            embeddings.shape != (len(times), 512)
            or not len(times)
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Invalid frozen embedding cache for a safe validation video.")
        margins.append(score_cue(embeddings, times, anchors)["similarity_margin"])
    margins = np.asarray(margins)
    threshold = float(np.quantile(margins, 0.90, method="higher"))
    false_positives = int(np.count_nonzero(margins > threshold))
    report = {
        "dataset": "TikHarm",
        "split": "val",
        "source_label": "safe",
        "target_false_flag_rate": 0.10,
        "quantile": 0.90,
        "quantile_method": "higher",
        "decision": "Flag a clip only when its top-quarter mean similarity margin strictly exceeds the cutoff.",
        "threshold": threshold,
        "n": len(rows),
        "false_positives": false_positives,
        "achieved_false_flag_rate": false_positives / len(rows),
        "manifest_sha256": manifest_id,
        "model_sha256": sha256(model),
        "encoder_sha256": WEIGHT,
        "cue_sha256": sha256(cue),
    }
    save_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "data/manifest.csv")
    parser.add_argument("--model", type=Path, default=PROJECT / "models/clip.npz")
    parser.add_argument("--cue", type=Path, default=PROJECT / "models/violence-cue.npz")
    parser.add_argument("--cache", type=Path, default=PROJECT / "data/features")
    parser.add_argument("--output", type=Path, default=PROJECT / "models/violence-cutoff.json")
    args = parser.parse_args()
    calibrate(args.manifest, args.model, args.cue, args.cache, args.output)
