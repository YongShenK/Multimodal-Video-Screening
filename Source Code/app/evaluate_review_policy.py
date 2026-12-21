"""Replay local screening evidence and compare legacy and evidence-based referral decisions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from review_policy import COMPLETED, POLICY_VERSION, REQUESTED, assess_review, whole_clip_finding


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(count, n):
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if not n:
        return None
    z = 1.959963984540054
    p = count / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    radius = z / scale * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return [max(0, centre - radius), min(1, centre + radius)]


def indicators(counts):
    tn, fp, fn, tp = [counts[(truth, decision)] for truth, decision in (
        (False, False), (False, True), (True, False), (True, True))]
    n = tn + fp + fn + tp
    fractions = {"unsafe_recall": (tp, tp + fn), "safe_false_positive_rate": (fp, fp + tn),
                 "precision": (tp, tp + fp), "referral_rate": (tp + fp, n)}
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "referred": tp + fp, "missed": fn,
        **{k: a / b if b else None for k, (a, b) in fractions.items()},
        "wilson_95": {k: interval(a, b) for k, (a, b) in fractions.items()},
    }


def summarize(rows):
    legacy = indicators(Counter((r["unsafe"], r["old"]) for r in rows))
    old_content = indicators(Counter((r["unsafe"], r["old_content"]) for r in rows))
    event_rules = indicators(Counter((r["unsafe"], r["event_rules"]) for r in rows))
    revised = indicators(Counter((r["unsafe"], r["new"]) for r in rows))
    released = [r for r in rows if r["old"] and not r["new"]]
    return {
        "legacy_referrals": legacy, "content_at_original_text_point": old_content,
        "content_at_event_rules": event_rules, "content_referrals": revised,
        "coverage_or_fault_referral_removed_at_original_text_point_by_label": dict(Counter(
            r["label"] for r in rows if r["old"] and not r["old_content"])),
        "content_removed_by_text_point_by_label": dict(Counter(
            r["label"] for r in rows if r["old_content"] and not r["event_rules"])),
        "content_added_by_text_point_by_label": dict(Counter(
            r["label"] for r in rows if not r["old_content"] and r["event_rules"])),
        "whole_clip_recoveries_by_label": dict(Counter(r["label"] for r in rows if r["new"] and not r["event_rules"])),
        "legacy_only_by_reference_label": dict(Counter(r["label"] for r in released)),
        "content_only_by_reference_label": dict(Counter(r["label"] for r in rows if r["new"] and not r["old"])),
        "no_content_referral_by_reference_label": dict(Counter(r["label"] for r in rows if not r["new"])),
        "coverage_only_count": sum(r["state"] == "coverage_limited" for r in rows),
        "technical_failure_without_evidence": sum(r["state"] == "technical_failure" for r in rows),
        "clips_with_language_limit": sum(r["language_limit"] for r in rows),
        "clips_with_branch_failure": sum(r["failed"] for r in rows),
        "content_plus_language_limit": sum(r["new"] and r["language_limit"] for r in rows),
        "content_plus_branch_failure": sum(r["new"] and r["failed"] for r in rows),
        "states": dict(Counter(r["state"] for r in rows)),
        "evidence": {
            "raw_interval_events": sum(r["events"] for r in rows),
            "merged_playback_windows": sum(r["windows"] for r in rows),
            "clips_with_consolidated_intervals": sum(r["windows"] < r["events"] for r in rows),
            "clips_with_fight_cue": sum(r["fight"] for r in rows),
            "clips_with_fight_cue_only": sum(r["fight"] and not r["events"] for r in rows),
            "source_combinations": dict(Counter(r["sources"] for r in rows if r["new"])),
        },
    }


def fit_rule(cases, provenance):
    candidates = []
    for threshold in (.80, .85, .90, .95, .975, .99):
        added = {}
        for profile, modes in cases.items():
            added[profile] = {}
            for mode, rows in modes.items():
                additions = [r for r in rows if not r["event_rules"] and r["category_score"] is not None
                             and r["category_score"] >= threshold]
                added[profile][mode] = {
                    "additional_safe": sum(not r["unsafe"] for r in additions),
                    "recovered_unsafe": sum(r["unsafe"] for r in additions),
                }
        candidates.append({"threshold": threshold, "changes": added})
    first = next((c for c in candidates if all(
        count["additional_safe"] <= 1 for modes in c["changes"].values() for count in modes.values()
    )), None)
    threshold = None
    if first:
        default = first["changes"]["general"]["all"]
        if default["recovered_unsafe"] > default["additional_safe"]:
            threshold = first["threshold"]
    return {
        **provenance, "threshold": threshold, "enabled": threshold is not None,
        "dataset": "TikHarm", "calibration_split": "val", "n": len(cases["general"]["all"]),
        "rule": "Use the highest unsafe category score only for clips with a non-safe predicted label and no timed or fight evidence. Refer when score >= threshold.",
        "method": "Take the smallest listed threshold adding at most one safe referral per audience and mode on validation. Disable unless it recovers more unsafe than newly referred safe clips for general/all. No test clips participate.",
        "candidates": candidates,
    }


def collect(project, support, operating_point, head_dir, rule_path, fitting):
    # The standalone CLI can also evaluate an installed project from a staging directory.
    sys.path.append(str(project))
    from audience import load_cached, qualified
    from model import LABELS, sha256
    from prepare_text import TEXT_VERSION
    from screening_pipeline import visual_segments

    models, data = project / "models", project / "data"
    manifest, model = data / "manifest.csv", models / "clip.npz"
    profile_path = models / "audience.metrics.json"
    profiles = read(profile_path)
    cue_path, cutoff_path = models / "violence-cue.npz", models / "violence-cutoff.json"
    cutoff = read(cutoff_path)
    old_threshold = 0.5
    new_threshold = float(read(operating_point)["threshold"]) if operating_point else old_threshold
    if not 0 <= new_threshold <= 1:
        raise ValueError("Expected a finite English hate event threshold from zero to one.")
    thresholds = {"general": new_threshold, "under16": old_threshold}
    manifest_hash, model_hash = sha256(manifest), sha256(model)
    if not (profiles["model_sha256"] == cutoff["model_sha256"] == model_hash
            and profiles["fight_cutoff_sha256"] == sha256(cutoff_path)
            and cutoff["manifest_sha256"] == manifest_hash and cutoff["cue_sha256"] == sha256(cue_path)):
        raise ValueError("Audience settings, classifier, fight calibration and manifest must match.")
    with np.load(cue_path, allow_pickle=False) as cue:
        fight_rule = cue["anchors"], cutoff["threshold"]
    text_cache = data / "text-features" / TEXT_VERSION
    text_cache_hash = hashlib.sha256()
    profile_names = ("general", "under16")
    splits = ("val",) if fitting else ("val", "test")
    cases = {split: {profile: {m: [] for m in REQUESTED} for profile in profile_names} for split in splits}
    head_lock = read(head_dir / "video-head.lock.json")
    head_id = sha256(head_dir / "video-head.npz")
    fusion_hashes = {m: sha256(head_dir / f"video-fusion-{m}.npz") for m in ("speech", "all")}
    if (head_lock["video_head_sha256"] != head_id or head_lock["base_model_sha256"] != model_hash
        or head_lock["manifest_sha256"] != manifest_hash
        or any(head_lock["text_heads"][m]["sha256"] != h for m, h in fusion_hashes.items())):
        raise ValueError("Whole-clip classifier, fusion heads, or manifest differs from the locked run.")
    rule_inputs = {
        "model_sha256": model_hash, "head_sha256": head_id, "fusion_sha256": fusion_hashes,
        "manifest_sha256": manifest_hash, "validation_predictions_sha256": sha256(head_dir / "video-head.val.json"),
        "audience_settings_sha256": sha256(profile_path), "cue_sha256": sha256(cue_path),
        "cutoff_sha256": sha256(cutoff_path), "text_thresholds": thresholds,
        "text_operating_point_sha256": sha256(operating_point) if operating_point else None,
    }
    rule = None if fitting else read(rule_path)
    if rule and any(rule.get(k) != v for k, v in rule_inputs.items()):
        raise ValueError("Frozen whole-clip rule does not correspond to these model inputs.")
    predictions = {}
    for split in splits:
        rows = read(head_dir / f"video-head.{split}.json")
        by_id = {r["sha256"]: r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError("Duplicate video-head predictions.")
        predictions[split] = by_id
    seen = set()
    for split, digest, label_index, scores, edges, fight in load_cached(
        model, manifest, data / "features", cases, fight_rule
    ):
        if digest in seen:
            raise ValueError("A clip occurs more than once across validation and test.")
        seen.add(digest)
        head = predictions[split].pop(digest)
        if head["actual"] != LABELS[label_index]:
            raise ValueError("Different target labels in joined model predictions.")
        path = text_cache / (digest + ".npz")
        text_cache_hash.update((digest + sha256(path)).encode("ascii"))
        with np.load(path, allow_pickle=False) as text:
            coverage = {"visual": "ok", **json.loads(str(text["coverage"]))}
            observations = json.loads(str(text["observations"]))
        texts = []
        for obs in observations:
            start, end = max(0, obs["start_seconds"]), min(float(edges[-1]), obs["end_seconds"])
            if obs["score"] >= min(new_threshold, old_threshold) and start < end:
                texts.append(dict(obs, start_seconds=start, end_seconds=end))
        for name in profile_names:
            setting = profiles["settings"][name]["setting"]
            visual = visual_segments(scores, edges, qualified(scores, edges, setting))
            for mode, branches in REQUESTED.items():
                mode_text = [e for e in texts if e["source"] in branches]
                events = sorted(visual + [e for e in mode_text if e["score"] >= thresholds[name]],
                                key=lambda e: (e["start_seconds"], e["end_seconds"], e["source"]))
                candidate = whole_clip_finding(head["scores"][mode], head["predicted"][mode], {"threshold": 0.0})
                finding = whole_clip_finding(head["scores"][mode], head["predicted"][mode], rule)
                policy = assess_review(events, coverage, mode, {"flagged": fight}, finding)
                incomplete = any(coverage.get(s) not in COMPLETED for s in branches)
                old_content = bool(visual) or bool(fight) or any(e["score"] >= old_threshold for e in mode_text)
                old = old_content or incomplete
                cases[split][name][mode].append({
                    "unsafe": bool(label_index), "label": LABELS[label_index], "old": old, "old_content": old_content,
                    "event_rules": bool(events) or bool(fight),
                    "category_score": candidate["score"] if candidate else None,
                    "new": policy["content_review"], "state": policy["state"],
                    "language_limit": bool(policy["language_limited_branches"]),
                    "failed": policy["technical_retry"], "events": len(events),
                    "windows": len(policy["review_windows"]), "fight": bool(fight),
                    "sources": "+".join(policy["evidence_sources"]),
                })
    if any(predictions.values()):
        raise ValueError("Unused head predictions in the split join.")
    if fitting:
        return fit_rule(cases["val"], rule_inputs)
    summary = {split: {profile: {m: summarize(rows) for m, rows in modes.items()}
                       for profile, modes in groups.items()} for split, groups in cases.items()}
    for profile in profile_names:
        result = summary["test"][profile]["all"]
        original = profiles["settings"][profile]["all_signals_test"]
        for previous, recomputed in [("content_flags", "content_at_original_text_point"),
                                     ("review_including_incomplete", "legacy_referrals")]:
            for key in ("n", "tp", "fp", "tn", "fn"):
                if original[previous][key] != result[recomputed][key]:
                    raise ValueError(f"Legacy replay mismatch: {profile}/{previous}/{key}.")
    return {
        "version": POLICY_VERSION, "model_sha256": model_hash, "manifest_sha256": manifest_hash,
        "audience_settings_sha256": sha256(profile_path), "cue_sha256": sha256(cue_path),
        "cutoff_sha256": sha256(cutoff_path), "text_cache_version": TEXT_VERSION,
        "matched_text_cache_sha256": text_cache_hash.hexdigest(),
        "policy_sha256": sha256(support), "evaluation_script_sha256": sha256(Path(__file__)),
        "original_text_threshold": old_threshold, "text_threshold": new_threshold,
        "whole_clip_threshold": rule["threshold"], "whole_clip_rule_sha256": sha256(rule_path),
        "head_sha256": head_id, "head_test_predictions_sha256": sha256(head_dir / "video-head.test.json"),
        "text_threshold_by_audience": thresholds,
        "text_operating_point_sha256": sha256(operating_point) if operating_point else None,
        "reference_labels": {"negative": "safe", "positive": list(LABELS[1:])},
        "comparison": "Four matched decisions distinguish legacy routing, observed content at original text settings, profile-specific event rules and the final queue with validation-calibrated whole-video fallback. The under-16 audience retains 0.50 for greater sensitivity to English hate.",
        "selection": "This replay fitted no thresholds on TikHarm test. Audience visual settings and physical-fight calibration were previously selected on TikHarm validation. Clip-level labels evaluate retrieval for review. They do not establish segment boundaries or age suitability.",
        "intervals": "95% Wilson score intervals per clip. TikHarm sample prevalence influences referral rates and precision.",
        "readable_only": "Previously unreadable visual media have no scored result; branch-error counts here describe only requested signals on decoded clips.",
        "profiles": {name: profiles["settings"][name]["setting"] for name in profile_names},
        "val": summary["val"], "test": summary["test"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path)
    p.add_argument("--head-dir", type=Path, help="Directory containing the locked video head and predictions.")
    p.add_argument("--whole-clip-rule", type=Path, help="Frozen fallback rule used for evaluation.")
    p.add_argument("--fit-whole-clip-rule", action="store_true",
                   help="Read only validation predictions and write a whole-clip rule instead of test metrics.")
    p.add_argument("--text-operating-point", type=Path,
                   help="Locked text operating point JSON. Defaults to the installed artifact when present.")
    args = p.parse_args()
    root = args.root.resolve()
    head_dir = args.head_dir or root / "models"
    rule_path = args.whole_clip_rule or head_dir / "whole-clip-rule.json"
    output = args.output or (rule_path if args.fit_whole_clip_rule else root / "models/review-policy.metrics.json")
    with threadpool_limits(limits=1):
        operating_point = args.text_operating_point
        installed = root / "models/text-operating-point.json"
        if operating_point is None and installed.is_file():
            operating_point = installed
        report = collect(root, Path(__file__).with_name("review_policy.py"), operating_point, head_dir,
                         rule_path, args.fit_whole_clip_rule)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fit_whole_clip_rule:
        print(f"Validation-only whole-video rule frozen: threshold={report['threshold']}, n={report['n']}.")
        sys.exit(0)
    for name, modes in report["test"].items():
        a, b = (modes["all"][k] for k in ("legacy_referrals", "content_referrals"))
        print(f"{name}: {a['referred']} previous referrals, {b['referred']} evidence referrals, "
              f"{b['missed']} unsafe misses, {b['fp']} safe referrals.")
