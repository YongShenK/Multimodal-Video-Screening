"""Interactive segment timeline and score display for local screening reports."""

import tkinter as tk
from tkinter import ttk
from pathlib import Path
from ui_widgets import (
    AMBER,
    BG,
    DARK,
    INK,
    LINE,
    MUTED,
    PALE,
    TEAL,
    WHITE,
    font,
    frame,
    label,
    line,
    paragraph,
)

LABELS = {
    "safe": "Safe",
    "adult": "Adult content",
    "harmful": "Harmful content",
    "suicide": "Suicide-related",
    "hate": "Possible hate speech",
}
COLORS = {
    "safe": "#458B76",
    "adult": "#9C6093",
    "harmful": "#BB683E",
    "suicide": "#7062A4",
    "hate": "#387B91",
}
SOURCES = {
    "visual": "Frames",
    "frame": "Frames",
    "frames": "Frames",
    "ocr": "On-screen text",
    "speech": "Speech",
    "asr": "Speech",
    "fight": "Fight check",
}


def fmt_time(seconds):
    ticks = round(float(seconds) * 10)
    minutes, ticks = divmod(ticks, 600)
    return f"{minutes:02d}:{ticks // 10:02d}.{ticks % 10}"


def human(value, mapping):
    return mapping.get(value, str(value).replace("_", " ").capitalize())


def clear(parent):
    for child in parent.winfo_children():
        child.destroy()


class SegmentTimeline(tk.Canvas):
    """Click a colored range or use the arrow keys to focus the corresponding table row."""

    def __init__(self, parent, duration, segments, on_select):
        self.duration = max(float(duration), 0.001)
        self.segments = segments
        self.lanes = list(dict.fromkeys(s.get("source", "visual") for s in segments)) or ["visual"]
        self.on_select = on_select
        self.selected = None
        super().__init__(
            parent,
            bg=WHITE,
            bd=0,
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=TEAL,
            height=35 + 22 * len(self.lanes),
            takefocus=1,
        )
        self.bind("<Configure>", lambda _: self.redraw())
        self.bind("<Button-1>", self.pick)
        self.bind("<Left>", lambda _: self.step(-1))
        self.bind("<Right>", lambda _: self.step(1))
        self.bind("<Home>", lambda _: self.on_select(0) if self.segments else None)
        self.bind(
            "<End>", lambda _: self.on_select(len(self.segments) - 1) if self.segments else None
        )

    def step(self, direction):
        if self.segments:
            index = 0 if self.selected is None else self.selected + direction
            self.on_select(min(len(self.segments) - 1, max(0, index)))
        return "break"

    def pick(self, event):
        self.focus_set()
        for item in reversed(
            self.find_overlapping(event.x - 1, event.y - 1, event.x + 1, event.y + 1)
        ):
            for tag in self.gettags(item):
                if tag.startswith("seg-"):
                    self.on_select(int(tag[4:]))
                    return

    def redraw(self):
        self.delete("all")
        left, right = 105, max(108, self.winfo_width() - 14)
        x = lambda t: left + (right - left) * max(0, min(1, t / self.duration))
        for i, source in enumerate(self.lanes):
            y = 16 + i * 22
            self.create_text(
                9, y, text=human(source, SOURCES), anchor="w", fill=MUTED, font=font(12)
            )
            self.create_rectangle(left, y - 4, right, y + 4, fill="#DFE7E4", width=0)
        for i, segment in enumerate(self.segments):
            y = 16 + self.lanes.index(segment.get("source", "visual")) * 22
            x1 = x(segment["start_seconds"])
            x2 = min(right, max(x1 + 3, x(segment["end_seconds"])))
            self.create_rectangle(
                x1,
                y - 6,
                x2,
                y + 6,
                fill=COLORS.get(segment["label"], TEAL),
                outline=DARK if i == self.selected else "",
                width=2 if i == self.selected else 0,
                tags=(f"seg-{i}",),
            )
        axis = 16 + len(self.lanes) * 22
        for fraction, anchor in ((0, "w"), (0.5, "center"), (1, "e")):
            self.create_text(
                x(fraction * self.duration),
                axis,
                anchor=anchor,
                text=fmt_time(fraction * self.duration),
                fill=MUTED,
                font=font(11),
            )


AUDIENCES = {"general": "General audience", "under16": "Under 16"}
STATUS = {
    "ok": "Checked",
    "not_requested": "Not selected",
    "no_audio": "No audio track",
    "no_speech": "No speech detected",
    "no_signal": "No signal detected",
    "no_text": "No text detected",
    "non_english": "Outside the English language check",
    "partial_english": "Only English portions checked",
    "error": "Check failed",
}
ISSUES = {
    "adult": "Possible adult content",
    "harmful": "Possible harmful content",
    "suicide": "Possible suicide-related content",
    "hate": "Possible hate speech",
    "fight": "Possible physical fighting",
}


def join_words(words):
    words = list(words)
    if len(words) <= 2:
        return " and ".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def time_span(moment):
    if moment.get("point"):
        return fmt_time(moment["focus_seconds"])
    return f"{fmt_time(moment['start_seconds'])} – {fmt_time(moment['end_seconds'])}"


def review_moments(result):
    """Present merged review windows and true point detections from the report."""
    events = result.get("segments", [])
    policy = result.get("review_policy", result)
    cue = result.get("violence_cue") or {}
    peak = policy.get("fight_peak_seconds")
    if peak is None and cue.get("flagged"):
        peak = cue.get("peak_seconds")
    windows = policy.get("review_windows")
    if windows is None:
        # Reports from the previous release contain only per-source observations.
        from review_policy import review_windows

        windows = review_windows(events, peak)
    moments = []
    has_peak = False
    for window in windows:
        start, end = window["start_seconds"], window["end_seconds"]
        hit = peak is not None and start <= peak <= end and not has_peak
        labels, sources = list(window["labels"]), list(window["sources"])
        if hit:
            if "fight" not in labels:
                labels.append("fight")
            has_peak = True
        members = [events[i] for i in window.get("event_indices", []) if 0 <= i < len(events)]
        moments.append(
            dict(
                start_seconds=start,
                end_seconds=end,
                labels=labels,
                sources=sources,
                events=members,
                focus_seconds=peak if hit else start,
                has_peak=hit,
                point=False,
            )
        )
    if peak is not None and not has_peak:
        moments.append(
            dict(
                start_seconds=peak,
                end_seconds=peak,
                focus_seconds=peak,
                labels=["fight"],
                sources=["visual"],
                events=[],
                has_peak=True,
                point=True,
            )
        )
    return sorted(moments, key=lambda item: item["start_seconds"])


def starting_moment(moments):
    # Scores from different detectors have different meanings. Prefer corroboration
    # or a known peak, and rank by score only when comparing one detector and label.
    n_sources = max(len(m["sources"]) for m in moments)
    choices = [i for i, m in enumerate(moments) if len(m["sources"]) == n_sources]
    with_peak = [i for i in choices if moments[i]["has_peak"]]
    if with_peak:
        return with_peak[0]
    signals = {
        (e.get("source", "visual"), e["label"]) for i in choices for e in moments[i]["events"]
    }
    if len(signals) == 1:
        return max(
            choices,
            key=lambda i: max((e.get("score") or 0 for e in moments[i]["events"]), default=0),
        )
    return choices[0]


def describe_moment(moment):
    labels = moment["labels"]
    title = " · ".join(human(key, ISSUES) for key in labels)
    reasons, actions = [], []
    for key in labels:
        if key == "fight":
            reasons.append("A sampled frame matched the physical-fighting check.")
            actions.append("Watch the surrounding action to decide whether it shows a fight.")
        elif key == "hate":
            channels = {
                e.get("source") for e in moment["events"] if e.get("label") == "hate"
            } or set(moment["sources"])
            channels = [x for x in ("speech", "ocr") if x in channels]
            origin = join_words(human(x, SOURCES).lower() for x in channels) or "text"
            reasons.append(f"The English language check marked wording in the {origin}.")
            actions.append(
                "Check who the words refer to and whether they are quoted or directed at someone."
            )
        else:
            reasons.append(
                f"The visual check marked sampled frames for {human(key, LABELS).lower()} review."
            )
            actions.append(
                {
                    "adult": "Check whether the imagery is suitable for the selected audience.",
                    "suicide": "Check whether the video encourages self-harm, reports on it, or offers support.",
                    "harmful": "Watch for harmful activity and check what happens around it.",
                }.get(key, "Review the surrounding video for context.")
            )
    return title, " ".join(dict.fromkeys(reasons)), " ".join(dict.fromkeys(actions))


def coverage_advice(result):
    coverage = result.get("coverage", {})
    policy = result.get("review_policy", result)
    failed = policy.get(
        "failed_branches", [s for s, status in coverage.items() if status == "error"]
    )
    limited = policy.get(
        "language_limited_branches",
        [s for s, status in coverage.items() if status in {"partial_english", "non_english"}],
    )
    notes = []
    if failed:
        names = join_words(human(s, SOURCES).lower() for s in failed)
        notes.append(
            f"The {names} check could not finish. Run screening again or check that part manually."
        )
    if limited:
        names = join_words(human(s, SOURCES).lower() for s in limited)
        notes.append(
            f"The {names} check covers English. Review portions in other languages manually."
        )
    if not notes and result.get("analysis_complete") is False:
        notes.append(
            "One or more selected checks could not finish. Check the coverage details below."
        )
    return notes


def decision(result, moments, notes):
    policy = result.get("review_policy", result)
    if moments:
        return f"Review {len(moments)} {'moment' if len(moments) == 1 else 'moments'}"
    if policy.get("whole_clip_finding"):
        return "Review the whole video"
    if (
        policy.get("technical_retry")
        or policy.get("state") == "technical_failure"
        or (
            not policy.get("state")
            and any(s == "error" for s in result.get("coverage", {}).values())
        )
    ):
        return "Some checks could not finish"
    if notes:
        return "No flags in the content assessed"
    return "No review flags"


def marked_time(moments, duration):
    """Report the union of positive-length evidence windows, excluding point cues and playback context."""
    length = sum(m["end_seconds"] - m["start_seconds"] for m in moments if not m["point"])
    return f"Marked time  {fmt_time(length)} of {fmt_time(duration)}" if length > 0 else ""


NO_FLAGS = "None of the selected checks reached a review threshold for this audience."


def make_summary(result):
    moments = review_moments(result)
    notes = coverage_advice(result)
    audience = human(result.get("audience", "general"), AUDIENCES)
    lines = [
        decision(result, moments, notes),
        f"{audience} · Video length {fmt_time(result['duration_seconds'])}",
    ]
    full = result.get("review_policy", result).get("whole_clip_finding")
    if full:
        lines.append(whole_video_note(full))
    if timed := marked_time(moments, result["duration_seconds"]):
        lines.append(timed)
    for moment in moments:
        title, reason, action = describe_moment(moment)
        lines.extend(("", f"{time_span(moment)}  {title}", reason, action))
    lines.extend(notes)
    if not notes and not moments and not full:
        lines.append(NO_FLAGS)
    lines.append(
        "Checks  ·  "
        + " · ".join(
            f"{human(s, SOURCES)} — {human(t, STATUS)}"
            for s, t in result.get("coverage", {}).items()
        )
    )
    return "\n".join(lines)


def whole_video_note(finding):
    issue = human(finding["label"], ISSUES).lower()
    return f"The whole-video check flagged {issue}. It did not locate a specific moment. Watch the full video before deciding whether to share it."


def moment_scores(moment, cue):
    scores = {}
    for event in moment["events"]:
        if event.get("score") is not None:
            key = (event.get("source", "visual"), event["label"])
            scores[key] = max(scores.get(key, float("-inf")), event["score"])
    lines = []
    for (source, label_key), value in scores.items():
        measure = "text classifier" if source in ("speech", "ocr", "asr") else "frame category"
        lines.append(
            f"{human(source,SOURCES)} · Highest {measure} score for {human(label_key,LABELS).lower()}  {value:.1%}"
        )
    if moment["has_peak"] and cue and cue.get("similarity_margin") is not None:
        lines.append(f"Fight check · Similarity margin  {cue['similarity_margin']:.4f}")
    return "\n".join(lines) or "No detector score was recorded for this moment."


def heading(parent, text, size=22, color=INK):
    item = label(parent, text, size, True, color)
    item.pack(fill="x")
    item.bind("<Configure>", lambda e: item.configure(wraplength=max(50, e.width - 2)))
    return item


def disclosure(parent, title, populate):
    outer = frame(parent)
    outer.pack(fill="x", pady=(10, 0))
    body = frame(outer)

    def toggle():
        if body.winfo_manager():
            body.pack_forget()
            button.configure(text=f"+   {title}")
        else:
            if not body.winfo_children():
                populate(body)
            body.pack(fill="x", pady=(6, 0))
            button.configure(text=f"−   {title}")

    button = ttk.Button(outer, text=f"+   {title}", command=toggle)
    button.pack(anchor="w")


def show_empty(parent, busy=False, error=None, video_ready=False, model_ready=True):
    clear(parent)
    surface = frame(parent, WHITE, highlightthickness=1, highlightbackground=LINE, padx=22, pady=22)
    surface.pack(fill="x")
    if error:
        title, message = "The video could not be screened", str(error)
    elif busy:
        title, message = (
            "Checking your video…",
            "The report will appear here when the selected checks finish.",
        )
    elif not model_ready:
        title, message = (
            "Choose a screening model",
            "Open Model settings and select a trained .npz file.",
        )
    elif video_ready:
        title, message = "Your video is ready", "Choose the audience, then select Screen video."
    else:
        title, message = (
            "Check a video",
            "Choose a video from your device. The report shows which moments may need a closer look, why they were flagged and where to start watching.",
        )
    heading(surface, title, 25)
    paragraph(surface, message, top=6)
    if error:
        paragraph(surface, "Try another local video or check the selected model.", top=8)


def show_results(parent, result, export, video_path=None, retry=None):
    clear(parent)
    moments = review_moments(result)
    notes = coverage_advice(result)
    audience = human(result.get("audience", "general"), AUDIENCES)
    file_label = Path(video_path).name if video_path is not None else "Video"
    heading(parent, file_label, 16)
    paragraph(parent, f"{audience}   ·   {fmt_time(result['duration_seconds'])} long", top=0)
    full = result.get("review_policy", result).get("whole_clip_finding")
    warning = bool(notes or moments or full)
    card = frame(parent, WHITE, highlightthickness=1, highlightbackground=LINE)
    card.pack(fill="x", pady=(13, 0))
    strip = frame(card, "#AC6B24" if warning else TEAL, width=5)
    strip.pack(side="left", fill="y")
    inside = frame(card, WHITE, padx=18, pady=14)
    inside.pack(side="left", fill="both", expand=True)
    heading(inside, decision(result, moments, notes), 26)
    if moments:
        paragraph(
            inside,
            "Check the flagged content in context before deciding whether to share this video.",
            top=3,
        )
        if timed := marked_time(moments, result["duration_seconds"]):
            paragraph(inside, timed, color=INK, top=5)
    elif full:
        paragraph(inside, whole_video_note(full), color=INK, top=4)
    elif not notes:
        paragraph(inside, NO_FLAGS, top=4)
    for note in notes:
        paragraph(inside, note, color=AMBER, top=6)

    def open_full():
        from ui_preview import FramePreview

        FramePreview(
            parent.winfo_toplevel(),
            video_path,
            {
                "start_seconds": 0,
                "end_seconds": result["duration_seconds"],
                "whole_clip": True,
                "labels": [result.get("label", "safe")],
            },
        )

    policy = result.get("review_policy", result)
    if not moments and video_path is not None and full:
        ttk.Button(inside, text="Open full video", command=open_full, style="Run.TButton").pack(
            anchor="w", pady=(9, 0)
        )
    if full:
        disclosure(
            inside,
            "Show evidence scores",
            lambda pane: paragraph(
                pane,
                f"Whole-video category score · {human(full['label'], LABELS)}  {full['score']:.1%}",
            ),
        )
    if retry and policy.get("technical_retry"):
        ttk.Button(
            inside,
            text="Retry checks",
            command=retry,
            style="TButton" if (full or moments) else "Run.TButton",
        ).pack(anchor="w", pady=(6, 0))
    if (
        not moments
        and not full
        and video_path is not None
        and policy.get("language_limited_branches")
    ):
        ttk.Button(inside, text="Open for language review", command=open_full).pack(
            anchor="w", pady=(6, 0)
        )

    if moments:
        initial = starting_moment(moments)
        moment_card = frame(
            parent, WHITE, highlightthickness=1, highlightbackground=LINE, padx=18, pady=14
        )
        moment_card.pack(fill="x", pady=(9, 0))
        eyebrow = label(moment_card, "", 13, True, TEAL)
        eyebrow.pack(anchor="w")
        title_field = heading(moment_card, "", 21)
        reason = paragraph(moment_card, "", color=INK, top=4)
        action = paragraph(moment_card, "", top=4)
        selected = [initial]

        def preview():
            from ui_preview import FramePreview

            m = moments[selected[0]]
            segment = dict(
                start_seconds=max(0.0, m["start_seconds"] - 2.0),
                end_seconds=min(result["duration_seconds"], m["end_seconds"] + 2.0),
                focus_seconds=m["focus_seconds"],
                labels=m["labels"],
                sources=m["sources"],
            )
            FramePreview(parent.winfo_toplevel(), video_path, segment)

        play = ttk.Button(moment_card, style="Run.TButton", command=preview)
        if video_path is not None:
            play.pack(anchor="w", pady=(10, 0))
        score_text = tk.StringVar(master=moment_card)

        def show_scores(container):
            field = paragraph(container, "", color=INK)
            field.configure(textvariable=score_text)
            paragraph(container, "Each score uses its own detector’s scale.")

        disclosure(moment_card, "Show evidence scores", show_scores)

        def select(index):
            selected[0] = index
            current = moments[index]
            title, why, next_step = describe_moment(current)
            eyebrow.configure(
                text=f"{time_span(current)}   ·   {join_words(human(s, SOURCES) for s in current['sources'])}"
            )
            title_field.configure(text=title)
            reason.configure(text=why)
            action.configure(text=next_step)
            score_text.set(moment_scores(current, result.get("violence_cue")))
            play.configure(text=f"Open at {fmt_time(current['focus_seconds'])}")

        select(initial)
        if len(moments) > 1:

            def show_list(container):
                # Sorted by time so a reviewer can work from beginning to end.
                def select_mark(i):
                    table.selection_set(str(i))
                    table.see(str(i))

                markers = [
                    dict(
                        start_seconds=m["start_seconds"],
                        end_seconds=m["end_seconds"],
                        label=m["labels"][0],
                        source="marked moments",
                    )
                    for m in moments
                ]
                timeline = SegmentTimeline(
                    container, result["duration_seconds"], markers, select_mark
                )
                timeline.pack(fill="x", pady=(0, 4))
                table_frame = frame(container)
                table_frame.pack(fill="x")
                table = ttk.Treeview(
                    table_frame,
                    columns=("when", "issue"),
                    show="headings",
                    height=min(7, len(moments)),
                )
                table.heading("when", text="Time")
                table.heading("issue", text="What to check")
                table.column("when", width=136, minwidth=106, stretch=False)
                table.column("issue", width=120, minwidth=80)
                scroll = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
                table.configure(yscrollcommand=scroll.set)
                scroll.pack(side="right", fill="y")
                table.pack(fill="x", expand=True)
                for i, m in enumerate(moments):
                    table.insert(
                        "", "end", iid=str(i), values=(time_span(m), describe_moment(m)[0])
                    )

                def choose(_=None):
                    if table.selection():
                        index = int(table.selection()[0])
                        select(index)
                        timeline.selected = index
                        timeline.redraw()

                table.bind("<<TreeviewSelect>>", choose)
                if video_path is not None:
                    table.bind(
                        "<Double-1>",
                        lambda e: (choose(), preview()) if table.identify_row(e.y) else None,
                    )
                    table.bind("<Return>", lambda _: preview())
                table.selection_set(str(selected[0]))
                table.see(str(selected[0]))

            disclosure(parent, f"All {len(moments)} review moments", show_list)
    coverage = result.get("coverage", {})
    if coverage:
        line(parent, 11)
        heading(parent, "What was checked", 16)
        entries = [
            f"{human(s, SOURCES)} · {human(t, STATUS).lower()}"
            for s, t in coverage.items()
            if t != "not_requested"
        ]
        paragraph(parent, "    /    ".join(entries), top=3)

    def show_details(container):
        pane = frame(
            container, WHITE, highlightthickness=1, highlightbackground=LINE, padx=14, pady=10
        )
        pane.pack(fill="x")
        heading(pane, "Whole-video category", 16)
        basis = {
            "frames": "frames",
            "speech": "frames and speech",
            "ocr": "frames and on-screen text",
            "all": "frames, speech and on-screen text",
        }.get(result.get("four_class_source"), "frames")
        paragraph(
            pane,
            f"The classifier assigned “{human(result['label'], LABELS)}” to the video using {basis}.",
            color=INK,
        )
        if not full and result["label"] != "safe":
            paragraph(
                pane,
                "This category prediction did not trigger a whole-video review. Individual moments have their own review rules.",
            )
        for key, value in sorted(result.get("scores", {}).items(), key=lambda item: -item[1]):
            row = frame(pane)
            row.pack(fill="x", pady=1)
            label(row, human(key, LABELS), 13).pack(side="left")
            label(row, f"{value:.1%}", 13, True).pack(side="right")
        paragraph(
            pane,
            "Percentages show the model’s relative support for each category. It adds the three risk scores. "
            "If their total reaches its cutoff, it chooses the highest-scoring risk category. Otherwise it chooses Safe.",
        )
        line(pane, 7)
        paragraph(
            pane,
            f"{result['frames_sampled']} frames sampled · {result['processing_seconds']:.1f} seconds to process. Flagged times are estimates.",
        )
        if "setting" in result:
            rule = result["setting"]
            paragraph(
                pane,
                f"The visual review rule requires a combined unsafe score of {rule['threshold']:.1%} for at least {rule['min_seconds']:g} seconds.",
            )
        if result.get("text_review_threshold") is not None:
            paragraph(
                pane,
                f"English speech and on-screen text use a review threshold of {result['text_review_threshold']:.1%} for the selected audience.",
            )
        ttk.Button(pane, text="Save JSON report…", command=export).pack(anchor="w", pady=(6, 0))

    disclosure(parent, "Model details and JSON report", show_details)

    def copy_summary():
        parent.clipboard_clear()
        parent.clipboard_append(make_summary(result))
        copied.set("Summary copied")

    copied = tk.StringVar(value="Copy summary")
    ttk.Button(parent, textvariable=copied, command=copy_summary).pack(anchor="w", pady=(9, 0))
