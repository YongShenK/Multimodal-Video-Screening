"""Local visual and English text screening with audience-specific segment decisions."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from audience import boundaries, qualified, runs
from model import LABELS, _cached_model, classify, frame_scores, pool_scores, sample_frames, sha256
from review_policy import assess_review, whole_clip_finding


@lru_cache(maxsize=8)
def _model_id(path, modified):
    return sha256(path)


def file_id(path):
    return _model_id(path, path.stat().st_mtime_ns)


def visual_segments(scores, edges, selected):
    labels = np.argmax(scores[:, 1:], axis=1) + 1
    events = []
    for i, label in enumerate(LABELS[1:], 1):
        for start, end in runs(selected & (labels == i)):
            events.append(
                dict(
                    start_seconds=float(edges[start]),
                    end_seconds=float(edges[end]),
                    score=float(scores[start:end, i].max()),
                    label=label,
                    source="visual",
                    reason=f"Visual samples favoured {label} during a qualifying run.",
                )
            )
    return events


def fuse_intervals(events):
    """Split overlapping observations once while preserving the signals active in each interval."""
    changes = defaultdict(list)
    for i, event in enumerate(events):
        changes[event["start_seconds"]].append((i, True))
        changes[event["end_seconds"]].append((i, False))
    active = set()
    fused = []
    points = sorted(changes)
    for left, right in zip(points, points[1:]):
        for i, starts in changes[left]:
            if starts:
                active.add(i)
            else:
                active.discard(i)
        if not active:
            continue
        category_scores = {}
        sources = set()
        for i in active:
            event = events[i]
            key = event["label"]
            category_scores[key] = max(category_scores.get(key, 0.0), event["score"])
            sources.add(event["source"])
        fused.append(
            dict(
                start_seconds=left,
                end_seconds=right,
                labels=sorted(category_scores),
                sources=sorted(sources),
                category_scores=category_scores,
            )
        )
    return fused


def screen(video_path, model_path, audience="general", modalities="frames"):
    if audience not in ("general", "under16") or modalities not in ("frames", "speech", "all"):
        raise ValueError("Unknown audience or analysis mode.")
    start = time.perf_counter()
    path = Path(model_path).resolve()
    model_id = file_id(path)
    config, arrays, encoder = _cached_model(path, path.stat().st_mtime_ns)
    profile = path.with_name("audience.metrics.json")
    policies = json.loads(profile.read_text(encoding="utf-8")) if profile.is_file() else {}
    if policies.get("model_sha256") == model_id:
        setting = policies["settings"][audience]["setting"]
    elif audience == "general":
        setting = {"threshold": config["threshold"], "min_seconds": 0.0}
    else:
        raise ValueError(
            "This classifier has no validated under-16 setting. Select the current CLIP model or general audience."
        )
    text = None
    revised = path.name == "clip.npz" and path.with_name("video-head.lock.json").is_file()
    if revised:
        required = ["video-head.npz", "audience.metrics.json", "whole-clip-rule.json",
                    "violence-cue.npz", "violence-cutoff.json"]
        if modalities != "frames":
            required += [f"video-fusion-{modalities}.npz", "text-operating-point.json"]
        missing = [name for name in required if not path.with_name(name).is_file()]
        if missing:
            raise ValueError("The selected model is missing supporting files. Restore " + ", ".join(missing) + ".")
    with ExitStack() as workers:
        text_job = None
        if modalities != "frames":
            from text_branch import TEXT_VERSION, analyze_text

            worker = workers.enter_context(ThreadPoolExecutor(max_workers=1))
            text_job = worker.submit(
                analyze_text, video_path, modalities, path.parent.parent / "weights" / "text"
            )
        frames, times, duration, step = sample_frames(
            video_path, config["sample_interval"], config["max_frames"]
        )
        embeddings = encoder.encode(frames)
        scores = frame_scores(embeddings, arrays)
        if text_job is not None:
            text = text_job.result()
    pooled = pool_scores(scores)
    category_threshold = config["threshold"]
    head_id = None
    head_path = path.with_name("video-head.npz")
    if config["encoder"] == "clip" and head_path.is_file() and path.name == "clip.npz":
        from video_head import load_video_head, predict_visual
        head = load_video_head(head_path, model_id)
        head_id = file_id(head_path)
        pooled = predict_visual(embeddings, scores, head)
        category_threshold = float(head["threshold"])
    cue = None
    cue_path = path.with_name("violence-cue.npz")
    cutoff_path = path.with_name("violence-cutoff.json")
    if config["encoder"] == "clip" and cue_path.is_file() and cutoff_path.is_file():
        from violence_cue import WEIGHT, load_anchors, score_cue

        cutoff = json.loads(cutoff_path.read_text(encoding="utf-8"))
        cue_id = file_id(cue_path)
        if (
            config["weights_sha256"] == WEIGHT
            and cutoff["model_sha256"] == model_id
            and cutoff["cue_sha256"] == cue_id
        ):
            anchors = load_anchors(cue_path, cue_path.stat().st_mtime_ns, WEIGHT)
            cue = score_cue(embeddings, times, anchors)
            cue.update(
                cue_sha256=cue_id,
                threshold=cutoff["threshold"],
                flagged=cue["similarity_margin"] > cutoff["threshold"],
            )
    edges = boundaries(times, duration)
    selected = qualified(scores, edges, setting)
    events = visual_segments(scores, edges, selected)
    coverage = {"visual": "ok", "speech": "not_requested", "ocr": "not_requested"}
    four_class_source = "frames"
    text_threshold = 0.5
    fusion_id = None
    point_file = path.with_name("text-operating-point.json")
    if text is not None:
        coverage.update(text["coverage"])
        if audience == "general" and point_file.is_file():
            point = json.loads(point_file.read_text(encoding="utf-8"))
            text_weights = path.parent.parent / "weights/text/hate/model.safetensors"
            if text["observations"] and file_id(text_weights) != point["weights_sha256"]:
                raise ValueError("The speech and text review setting belongs to different model weights.")
            text_threshold = float(point["threshold"])
        for e in text["observations"]:
            if e["score"] < text_threshold:
                continue
            a, b = max(0.0, float(e["start_seconds"])), min(duration, float(e["end_seconds"]))
            if b > a:
                events.append(
                    dict(
                        start_seconds=a,
                        end_seconds=b,
                        label="hate",
                        score=float(e["score"]),
                        source=e["source"],
                        reason="English text classifier flagged this passage for hate-speech review.",
                    )
                )
        fusion_path = path.with_name(("video-fusion-" if head_id else "fusion-") + modalities + ".npz")
        if fusion_path.is_file():
            from modality_study import apply_fusion, modality_vector

            with np.load(fusion_path, allow_pickle=False) as f:
                if (str(f["model_sha256"]) == model_id and str(f["text_version"]) == TEXT_VERSION
                        and str(f["mode"]) == modalities
                        and (head_id is None or str(f["video_head_sha256"]) == head_id)):
                    fusion_id = file_id(fusion_path)
                    vector = modality_vector(text, modalities)
                    pooled = apply_fusion(pooled, vector, f)
                    if float(f["weight"]) > 0 and np.any(vector):
                        used_sources = {obs["source"] for obs in text["observations"]}
                        if used_sources:
                            four_class_source = (
                                "all" if len(used_sources) > 1 else used_sources.pop()
                            )
    events.sort(key=lambda e: (e["start_seconds"], e["end_seconds"], e["source"]))
    fused = fuse_intervals(events)
    flagged = sum(e["end_seconds"] - e["start_seconds"] for e in fused)
    label = LABELS[classify(pooled, category_threshold)]
    category_scores = dict(zip(LABELS, map(float, pooled)))
    rule_file = path.with_name("whole-clip-rule.json")
    finding = rule_id = None
    if head_id and rule_file.is_file():
        rule = json.loads(rule_file.read_text(encoding="utf-8"))
        matches = (
            rule["model_sha256"] == model_id
            and rule["head_sha256"] == head_id
            and profile.is_file() and rule["audience_settings_sha256"] == file_id(profile)
            and cue is not None and rule["cue_sha256"] == cue["cue_sha256"]
            and rule["cutoff_sha256"] == file_id(cutoff_path)
        )
        if modalities != "frames":
            matches = (matches and rule["fusion_sha256"][modalities] == fusion_id
                       and rule["text_thresholds"][audience] == text_threshold
                       and point_file.is_file() and rule["text_operating_point_sha256"] == file_id(point_file))
        if not matches:
            raise ValueError("The review settings and classifier files belong to different model versions.")
        rule_id = file_id(rule_file)
        if rule["enabled"]:
            finding = whole_clip_finding(category_scores, label, rule)
    policy = assess_review(events, coverage, modalities, cue, category_finding=finding)
    elapsed = time.perf_counter() - start
    ranked = np.sort(pooled)
    return dict(
        label=label,
        scores=category_scores,
        segments=events,
        fused_intervals=fused,
        coverage=coverage,
        modalities=modalities,
        audience=audience,
        verdict=policy["verdict"],
        review_recommended=policy["content_review"],
        audience_verdict=policy["verdict"],
        analysis_complete=policy["analysis_complete"],
        review_policy=policy,
        category_model_sha256=head_id,
        fusion_model_sha256=fusion_id,
        whole_clip_rule_sha256=rule_id,
        text_review_threshold=text_threshold if modalities != "frames" else None,
        model_sha256=model_id,
        encoder=config["encoder"],
        four_class_source=four_class_source,
        violence_cue=cue,
        setting=setting,
        audience_guidance=policy["next_action"] or policy["verdict"],
        age_guidance=policy["next_action"] or policy["verdict"],
        duration_seconds=duration,
        frames_sampled=len(times),
        sample_interval_seconds=step,
        processing_seconds=elapsed,
        statistics=dict(
            duration_seconds=duration,
            flagged_seconds=flagged,
            flagged_fraction=flagged / duration,
            review_segments=len(events),
            flagged_samples=int(selected.sum()),
            top_score_margin=float(ranked[-1] - ranked[-2]),
            real_time_factor=elapsed / duration,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).resolve().parent / "models/clip.npz"
    )
    parser.add_argument("--audience", choices=("general", "under16"), default="general")
    parser.add_argument("--modalities", choices=("frames", "speech", "all"), default="all")
    args = parser.parse_args()
    print(json.dumps(screen(args.video, args.model, args.audience, args.modalities), indent=2))
