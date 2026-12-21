"""Display validation results for the classifiers installed with the selected model."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from ui_results import LABELS, clear
from ui_widgets import AMBER, LINE, WHITE, frame, label, line, metrics_row, paragraph


def read_json(path):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


@lru_cache(maxsize=24)
def _digest(path, modified, size):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(path):
    try:
        stat = path.stat()
        return _digest(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def bound(report, **files):
    return bool(report) and all(
        report.get(key) and report[key] == digest(path) for key, path in files.items()
    )


def heading(parent, text):
    widget = label(parent, text, 19, True)
    widget.pack(fill="x", pady=(4, 0))
    widget.bind("<Configure>", lambda event: widget.configure(wraplength=max(100, event.width - 5)))


def unavailable(parent):
    paragraph(parent, "No matching benchmark is available for the selected model.", AMBER)


class Evidence:
    def __init__(self, model_path):
        self.model = Path(model_path)
        self.folder = self.model.parent
        self.head = self.folder / "video-head.npz"
        self.fusion = self.folder / "video-fusion-all.npz"
        self.rule = self.folder / "whole-clip-rule.json"
        self.cue = self.folder / "violence-cue.npz"
        self.cutoff = self.folder / "violence-cutoff.json"
        self.point = self.folder / "text-operating-point.json"
        self.category = read_json(self.folder / "video-head.metrics.json")
        self.external = read_json(self.folder / "video-head.external.json")
        self.workload = read_json(self.folder / "review-policy.metrics.json")
        self.fighting = read_json(self.folder / "violence-final.json")
        self.phone = read_json(self.folder / "phone-orientation.json")
        if not bound(self.phone, model_sha256=self.model, category_model_sha256=self.head,
                     fusion_sha256=self.fusion, cue_sha256=self.cue, cutoff_sha256=self.cutoff,
                     orientation_code_sha256=Path(__file__).with_name("video_orientation.py")):
            self.phone = {}

    def category_test(self):
        if self.model.name == "clip.npz" and bound(
            self.category, base_model_sha256=self.model, video_head_sha256=self.head
        ) and self.category["text_heads"]["all"]["sha256"] == digest(self.fusion):
            return self.category["modes"]["all"]["test"]
        return None

    def overview(self, parent):
        test = self.category_test()
        if not test:
            report = read_json(self.model.with_suffix(".metrics.json"))
            if (bound(report, model_sha256=self.model) and report.get("test")
                    and (self.model.name != "clip.npz" or not self.head.is_file())):
                heading(parent, "Selected visual classifier")
                test = report["test"]
                metrics_row(parent, [("TikHarm test clips", f"{test['n_videos']:,}"),
                                     ("Correct category", f"{test['accuracy']:.1%}")])
            else:
                unavailable(parent)
            return
        heading(parent, "How often does the video category match?")
        n = test["n_videos"]
        correct = round(n * test["accuracy"])
        metrics_row(parent, [("Correct category", f"{test['accuracy']:.1%}"), ("Matching labels", f"{correct} / {n}")])
        previous = self.category["modes"]["all"]["previous"]
        paragraph(parent, f"The previous model matched {round(n * previous['accuracy'])} labels on the same TikHarm videos. Both versions were tested on whole videos withheld from training.")
        line(parent)
        heading(parent, "How does it do on other videos?")
        if bound(self.external, base_model_sha256=self.model, video_head_sha256=self.head,
                 fusion_all_sha256=self.fusion):
            total = self.external["evaluated"]
            if self.phone:
                current = self.phone["external_category"]
                paragraph(parent, f"Using the broad harmful-content category to identify violence matched {current['correct']} of {current['n']} outside labels ({current['correct']/current['n']:.2%}). Before the phone-rotation fix it matched {current['previous_correct']}.")
            else:
                accuracy = self.external["modes"]["all"]["metrics"]["accuracy"]
                paragraph(parent, f"Using the broad harmful-content category to identify violence was {accuracy:.1%} accurate on {total} outside clips.")
        if self.fight_matches():
            n = self.fighting["evaluated"]
            accuracy = self.fighting_result()["accuracy"]
            paragraph(parent, f"The dedicated fighting check scored {accuracy:.1%} on a separate {n:,}-clip test. Outside accuracy for the other three categories is still unknown.")
        line(parent)
        heading(parent, "What do the timestamps mean?")
        paragraph(parent, "A timestamp marks a sampled frame, spoken passage or text seen on screen. Watch the surrounding action. The study has whole-video labels and has yet to measure how closely its timestamps match human annotations.")

    def categories(self, parent):
        test = self.category_test()
        if not test:
            unavailable(parent)
            return
        heading(parent, "Which categories were hardest?")
        paragraph(parent, "These counts show how many videos with each TikHarm label received that same prediction, using picture, speech and on-screen text.")
        for name in self.category["labels"]:
            row = test["per_class"][name]
            count = int(row["support"])
            label(parent, LABELS.get(name, name), 15, True).pack(anchor="w", pady=(11, 0))
            paragraph(parent, f"{round(row['recall'] * count)} of {count} identified ({row['recall']:.1%}). When the model predicted this category, it was correct {row['precision']:.1%} of the time.")
        paragraph(parent, f"Macro F1 (equal weight per category): {test['macro_f1']:.3f}.", top=15)

    def fight_matches(self):
        return bound(self.fighting, model_sha256=self.model, cue_sha256=self.cue, cutoff_sha256=self.cutoff)

    def fighting_result(self):
        return self.phone.get("dedicated_fighting", self.fighting["calibrated_cue"])

    def fights(self, parent):
        if not self.fight_matches():
            unavailable(parent)
            return
        heading(parent, "How often did the fight check catch violence?")
        result = self.fighting_result()
        c = result["confusion"]
        metrics_row(parent, [("Violent clips flagged", f"{c['tp']} / {c['tp'] + c['fn']}"),
                             ("Nonviolent clips flagged", f"{c['fp']} / {c['fp'] + c['tn']}")])
        paragraph(parent, f"The check missed {c['fn']} clips labelled violent. When it flags a video, the player opens at the strongest visual match.")
        line(parent)
        paragraph(parent, f"These {self.fighting['evaluated']:,} clips came from Real Life Violence Situations. They were held back from the two earlier outside tests. The threshold was set using TikHarm validation videos. The source labels describe the whole video.")

    def workload_tab(self, parent):
        if not bound(self.workload, model_sha256=self.model, head_sha256=self.head, whole_clip_rule_sha256=self.rule):
            unavailable(parent)
            return
        heading(parent, "What goes into the review queue?")
        paragraph(parent, "A flagged moment, a fighting cue or a strong whole-video finding sends a video for content review. Unchecked languages and failed checks appear separately.")
        for key, name in (("general", "General audience"), ("under16", "Under 16")):
            group = self.workload["test"][key]["all"]
            new = group["content_referrals"]
            old = group["legacy_referrals"]
            label(parent, name, 16, True).pack(anchor="w", pady=(14, 0))
            metrics_row(parent, [("Sent to review", f"{new['referred']} / {new['n']}"),
                                 ("Unsafe clips missed", f"{new['fn']} / {new['tp'] + new['fn']}")])
            paragraph(parent, f"The previous version sent {old['referred']} videos to review and missed {old['fn']} unsafe clips. Safe videos flagged fell from {old['fp']} to {new['fp']}.")
        paragraph(parent, "Both settings were tested on the same TikHarm clips. Under 16 uses a more sensitive setting. The dataset has no age-suitability labels.", top=12)
        outside = read_json(self.folder / "external-review-queue.json")
        if bound(outside, model_sha256=self.model, category_model_sha256=self.head,
                 fusion_model_sha256=self.fusion, whole_clip_rule_sha256=self.rule):
            line(parent)
            heading(parent, "What happened on outside footage?")
            violent = outside["groups"]["violence"]
            other = outside["groups"]["nonviolence"]
            paragraph(parent, f"General audience sent {violent['content_referrals']} of {violent['n']} videos labelled violent to review. It also sent {other['content_referrals']} of {other['n']} labelled nonviolent. These source labels only describe violence, so some of the other referrals may have a valid reason.")

    def english(self, parent):
        data = read_json(self.point)
        if not bound(self.workload, model_sha256=self.model, text_operating_point_sha256=self.point) or not data:
            unavailable(parent)
            return
        heading(parent, "How reliable is an English hate-speech flag?")
        paragraph(parent, f"The text classifier was tested on {data['test']['n']:,} English written posts from HateXplain. Actual video performance also depends on recognising speech and reading captions.")
        for name, row in (("General audience", data["test"]), ("Under 16", data["original_test"])):
            label(parent, name, 16, True).pack(anchor="w", pady=(14, 0))
            metrics_row(parent, [("Flags correctly labelled hate", f"{row['precision']:.1%}"),
                                 ("Hate posts detected", f"{row['recall']:.1%}")])
        paragraph(parent, "Review the words in context. English-only screening can miss meaning in other languages.", top=12)


def model_summary(parent, model_path, open_evidence):
    evidence = Evidence(Path(model_path))
    test = evidence.category_test()
    if test:
        paragraph(parent, f"Whole-video category matched on {round(test['accuracy'] * test['n_videos'])} of {test['n_videos']} TikHarm clips.")
    ttk.Button(parent, text="See model evidence", command=open_evidence).pack(anchor="w", pady=6)


def show_evidence(parent, model_path, default="Overview", on_upload_test=None):
    clear(parent)
    model = Evidence(Path(model_path))
    label(parent, "Model evidence", 26, True).pack(anchor="w")
    sections = {"Overview": model.overview, "Video categories": model.categories,
                "Physical fighting": model.fights, "Review workload": model.workload_tab,
                "English speech and text": model.english}
    name = tk.StringVar(parent, value=default if default in sections else "Overview")
    paragraph(parent, "Choose a result")
    controls = frame(parent)
    controls.pack(fill="x", pady=(4, 12))
    control = ttk.Combobox(controls, textvariable=name, values=list(sections), state="readonly", width=21)
    control.pack(side="left")
    if on_upload_test:
        ttk.Button(controls, text="Test my own videos", command=on_upload_test).pack(side="left", padx=(8, 0))
    card = frame(parent, WHITE, padx=16, pady=14, highlightthickness=1, highlightbackground=LINE)
    card.pack(fill="x")

    def show(_=None):
        clear(card)
        try:
            sections[name.get()](card)
        except (TypeError, ValueError, KeyError, OSError):
            clear(card)
            unavailable(card)

    control.bind("<<ComboboxSelected>>", show)
    show()
