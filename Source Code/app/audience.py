"""Fit two nested visual review settings using validation video labels only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from model import LABELS, frame_scores, sha256


def boundaries(times, duration):
    return np.r_[0.0, (times[:-1] + times[1:]) / 2.0, duration]


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def qualified(scores, edges, setting):
    above = (1 - scores[:, 0]) >= setting["threshold"]
    selected = np.zeros(len(above), dtype=bool)
    for a, b in runs(above):
        if edges[b] - edges[a] >= setting["min_seconds"]:
            selected[a:b] = True
    return selected


def operating_metrics(truth, decisions):
    tn, fp, fn, tp = map(int, confusion_matrix(truth, decisions, labels=[False, True]).ravel())
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        n=tn + fp + fn + tp,
        recall=tp / (tp + fn),
        precision=tp / (tp + fp) if tp + fp else 0.0,
        false_positive_rate=fp / (tn + fp),
        missed_rate=fn / (fn + tp),
    )


def load_cached(model_path, manifest, cache, subsets, fight_rule=None):
    from train import read_manifest

    with np.load(model_path, allow_pickle=False) as model:
        cfg = json.loads(str(model["metadata"]))
        arrays = {key: model[key] for key in ("coef", "intercept", "mean", "scale")}
    if cfg["manifest_sha256"] != sha256(manifest):
        raise ValueError("The classifier was trained with a different manifest.")
    items, _ = read_manifest(manifest, 0, cfg["seed"])
    features_dir = (
        cache
        / f"v{cfg['feature_version']}-{cfg['encoder']}-{cfg['weights_sha256'][:16]}-{cfg['sample_interval']:g}s-{cfg['max_frames']}f"
    )
    with model_path.with_suffix(".metrics.json").open() as f:
        unreadable = {r["sha256"] for r in json.load(f)["unreadable_videos"]}
    for _, label, split, digest in items:
        if split not in subsets or digest in unreadable:
            continue
        with np.load(features_dir / (digest + ".npz"), allow_pickle=False) as f:
            vectors, times = f["features"], f["timestamps"]
            fight = False
            if fight_rule is not None:
                from violence_cue import score_cue

                anchors, cutoff = fight_rule
                fight = score_cue(vectors, times, anchors)["similarity_margin"] > cutoff
            yield split, digest, LABELS.index(label), frame_scores(vectors, arrays), boundaries(
                times, float(f["duration"])
            ), fight


def compare_settings(model, manifest, cache):
    datasets = {"val": [], "test": []}
    for split, _, label, scores, edges, _ in load_cached(model, manifest, cache, datasets):
        datasets[split].append((label != 0, scores, edges))

    def measure(items, s):
        return operating_metrics(
            [i[0] for i in items], [qualified(v, e, s).any() for _, v, e in items]
        )

    grid = []
    for threshold in np.round(np.arange(0.05, 1.0, 0.025), 3):
        for dwell in (1.0, 2.0, 3.0):
            s = dict(threshold=float(threshold), min_seconds=dwell)
            grid.append((s, measure(datasets["val"], s)))
    settings = {}
    for audience, cost in (("general", 1), ("under16", 3)):
        allowed = grid
        if audience == "under16":
            g = settings["general"]["setting"]
            allowed = [
                (s, m)
                for s, m in grid
                if s["threshold"] < g["threshold"] and s["min_seconds"] <= g["min_seconds"]
            ] or [(g, settings["general"]["validation"])]
        s, m = min(
            allowed,
            key=lambda x: (
                cost * x[1]["missed_rate"] + x[1]["false_positive_rate"],
                x[1]["false_positive_rate"],
                -x[0]["min_seconds"],
            ),
        )
        settings[audience] = {
            "setting": s,
            "validation": m,
            "test": measure(datasets["test"], s),
            "miss_cost_weight": cost,
        }
    return {
        "model_sha256": sha256(model),
        "scope": "Visual segment review only",
        "settings": settings,
    }


def add_multimodal_results(result, model, manifest, cache, predictions_path):
    metadata = json.loads(
        predictions_path.with_name("ablation.metrics.json").read_text(encoding="utf-8")
    )
    if metadata["model_sha256"] != result["model_sha256"] or metadata["subset"] != "full":
        raise ValueError("Full, model-matched ablation predictions are required.")
    rows = json.loads(predictions_path.read_text(encoding="utf-8"))
    by_id = {row["sha256"]: row for row in rows}
    rule = None
    cutoff_path = model.with_name("violence-cutoff.json")
    if cutoff_path.is_file():
        cutoff = json.loads(cutoff_path.read_text(encoding="utf-8"))
        anchors_path = model.with_name("violence-cue.npz")
        if cutoff["model_sha256"] != result["model_sha256"] or cutoff["cue_sha256"] != sha256(
            anchors_path
        ):
            raise ValueError("The supplemental cue and its calibration do not match this model.")
        with np.load(anchors_path, allow_pickle=False) as f:
            rule = (f["anchors"], cutoff["threshold"])
        result["fight_cutoff_sha256"] = sha256(cutoff_path)
    cases = list(load_cached(model, manifest, cache, {"test"}, rule))
    if len(by_id) != len(rows) or {item[1] for item in cases} != set(by_id):
        raise ValueError("Visual and text test sets differ.")
    complete = {"ok", "no_signal", "no_audio", "no_text", "no_speech"}
    for profile in result["settings"].values():
        truth, flagged, review, incomplete = [], [], [], []
        for _, digest, label, scores, edges, fight in cases:
            row = by_id[digest]
            if row["actual"] != LABELS[label]:
                raise ValueError("Visual and text reference labels differ.")
            flag = (
                bool(qualified(scores, edges, profile["setting"]).any())
                or row["text_flag"]
                or fight
            )
            unavailable = any(
                row["coverage"][source] not in complete for source in ("speech", "ocr")
            )
            truth.append(label != 0)
            flagged.append(flag)
            incomplete.append(unavailable)
            review.append(flag or unavailable)
        profile["all_signals_test"] = {
            "content_flags": operating_metrics(truth, flagged),
            "review_including_incomplete": operating_metrics(truth, review),
            "clips_with_partial_or_unavailable_coverage": sum(incomplete),
        }
    result["scope"] = (
        "Visual settings tuned on validation. Test metrics separate visual flags, all content flags, and manual-review referrals including incomplete coverage."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/clip.npz"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/features"))
    parser.add_argument(
        "--ablation-predictions",
        type=Path,
        help="Full ablation predictions for all-signals review decisions",
    )
    args = parser.parse_args()
    result = compare_settings(args.model, args.manifest, args.cache)
    if args.ablation_predictions:
        add_multimodal_results(
            result, args.model, args.manifest, args.cache, args.ablation_predictions
        )
    args.model.with_name("audience.metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
