"""Separate observed content, language limitations and unsuccessful screening requests."""

from math import isfinite


POLICY_VERSION = "evidence-queue-v2"
REQUESTED = {
    "frames": ("visual",),
    "speech": ("visual", "speech"),
    "all": ("visual", "speech", "ocr"),
}
COMPLETED = {"ok", "no_signal", "no_audio", "no_text", "no_speech"}
LANGUAGE_LIMITED = {"non_english", "partial_english"}


def review_windows(events, fight_peak):
    """Group overlapping or touching evidence for playback. Point cues retain point precision."""
    windows = []
    for index, event in sorted(enumerate(events), key=lambda pair: pair[1]["start_seconds"]):
        start, end = float(event["start_seconds"]), float(event["end_seconds"])
        if not (isfinite(start) and isfinite(end) and 0 <= start < end):
            raise ValueError("Review evidence requires a finite, positive-duration interval.")
        if not windows or start > windows[-1]["end_seconds"]:
            windows.append(dict(start_seconds=start, end_seconds=end, labels=set(), sources=set(),
                                event_indices=[], includes_fight_peak=False))
        window = windows[-1]
        window["end_seconds"] = max(window["end_seconds"], end)
        window["labels"].add(event["label"])
        window["sources"].add(event["source"])
        window["event_indices"].append(index)
    for window in windows:
        window["labels"] = sorted(window["labels"])
        window["sources"] = sorted(window["sources"])
        window["includes_fight_peak"] = (
            fight_peak is not None and window["start_seconds"] <= fight_peak <= window["end_seconds"]
        )
    return windows


def whole_clip_finding(scores, label, rule):
    """Return a candidate video-level finding when this model passes its locked rule."""
    if not rule or rule.get("threshold") is None or label == "safe":
        return None
    categories = ("adult", "harmful", "suicide")
    if label not in categories:
        raise ValueError("Unknown whole-video prediction.")
    category = max(categories, key=scores.__getitem__)
    score = float(scores[category])
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Expected a finite category score from zero to one.")
    return {"label": category, "score": score} if score >= rule["threshold"] else None


def assess_review(events, coverage, modalities, violence_cue=None, category_finding=None):
    """Route a clip after existing audience, text and fighting detectors have run."""
    branches = REQUESTED[modalities]
    limited = [s for s in branches if coverage.get(s) in LANGUAGE_LIMITED]
    failed = [s for s in branches if coverage.get(s) not in COMPLETED | LANGUAGE_LIMITED]
    fight = bool(violence_cue and violence_cue.get("flagged"))
    peak = violence_cue.get("peak_seconds") if fight else None
    if peak is not None and (not isfinite(peak) or peak < 0):
        raise ValueError("The fighting cue peak must be a finite, nonnegative timestamp.")
    windows = review_windows(events, peak)
    whole = category_finding if not windows and not fight else None
    flagged = bool(windows) or fight or whole is not None
    if whole is not None:
        state, verdict = "evidence", "Review the whole video"
        next_action = "The category classifier flagged this video as a whole. Check the clip in context."
    elif flagged:
        state = "evidence"
        verdict = "Review flagged content" if windows else "Review possible physical fighting"
        next_action = "Open the marked evidence and check its context."
    elif failed:
        state, verdict = "technical_failure", "Retry unavailable screening signals"
        next_action = "Retry the failed signals before relying on this screening."
    elif limited:
        state, verdict = "coverage_limited", "No flags in the signals assessed"
        next_action = "If the unassessed language matters, ask a reviewer who understands it."
    else:
        state, verdict = "no_flags", "No flags at this setting"
        next_action = ""
    notes = []
    if limited:
        names = {"speech": "speech", "ocr": "on-screen text"}
        name = " and ".join(names.get(s, s) for s in limited)
        notes.append(f"Some {name} was outside the English classifier’s coverage.")
    if failed:
        names = {"speech": "speech", "ocr": "on-screen text", "visual": "frames"}
        name = " and ".join(names.get(s, s) for s in failed)
        notes.append(f"Screening failed for {name}. Retry those signals.")
    return dict(
        policy_version=POLICY_VERSION, state=state, content_review=flagged,
        review_recommended=flagged, technical_retry=bool(failed),
        language_limited_branches=limited, failed_branches=failed,
        analysis_complete=not (limited or failed), coverage_note=" ".join(notes),
        next_action=next_action, verdict=verdict, review_windows=windows,
        evidence_sources=sorted({e["source"] for e in events} | ({"fight_cue"} if fight else set())
                                | ({"whole_clip"} if whole is not None else set())),
        fight_peak_seconds=peak, whole_clip_finding=whole,
    )
