"""Local capstone screening dashboard. Select a clip, review segments and export the assessment."""

import argparse
import json
import os
import queue
import tempfile
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from ui_widgets import (
    BG,
    DARK,
    INK,
    LINE,
    MUTED,
    PALE,
    TEAL,
    WHITE,
    ScrollPage,
    configure_style,
    font,
    frame,
    label,
    line,
    paragraph,
)
from ui_results import show_empty, show_results
from ui_evidence import show_evidence


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = next(
    (
        p
        for p in (PROJECT_ROOT / "models" / "clip.npz", PROJECT_ROOT / "models" / "screening.npz")
        if p.is_file()
    ),
    PROJECT_ROOT / "models" / "screening.npz",
)
VIDEO_FILES = [
    ("Video files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.mpeg *.wmv"),
    ("All files", "*.*"),
]
AUDIENCES = {"General audience": "general", "Under 16": "under16"}
MODALITIES = {
    "Picture only": "frames",
    "Picture and speech": "speech",
    "Picture, speech and text": "all",
}


def report_document(result):
    """Export the assessment without source media, local paths, or recognized text."""
    keys = (
        "label",
        "scores",
        "duration_seconds",
        "sample_interval_seconds",
        "frames_sampled",
        "processing_seconds",
        "review_recommended",
        "age_guidance",
        "audience_guidance",
        "audience",
        "modalities",
        "coverage",
        "statistics",
        "verdict",
        "audience_verdict",
        "encoder",
        "analysis_complete",
        "four_class_source",
        "model_sha256",
        "setting",
        "fused_intervals",
        "violence_cue",
        "state",
        "content_review",
        "technical_retry",
        "failed_branches",
        "language_limited_branches",
        "review_windows",
        "fight_peak_seconds",
        "coverage_note",
        "next_action",
        "review_policy",
        "category_model_sha256",
        "fusion_model_sha256",
        "whole_clip_rule_sha256",
        "text_review_threshold",
    )
    report = {key: result[key] for key in keys if key in result}
    segment_keys = ("start_seconds", "end_seconds", "label", "score", "source", "reason")
    report["segments"] = [
        {key: s[key] for key in segment_keys if key in s} for s in result["segments"]
    ]
    report["timestamp_note"] = (
        "Screening ranges are approximate. Review flagged segments in context."
    )
    return report


def save_report(destination, result):
    destination = Path(destination)
    content = (
        json.dumps(report_document(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ScreeningWindow:
    def __init__(self, root, model_path=DEFAULT_MODEL, video_path=None):
        self.root = root
        root.title("Video screening · Capstone II")
        root.configure(bg=BG)
        root.geometry(
            f"{min(1160,root.winfo_screenwidth()-40)}x{min(812,root.winfo_screenheight()-85)}"
        )
        root.minsize(475, 400)
        configure_style(root)
        style = ttk.Style(root)
        style.configure(
            "SwitchOn.TButton",
            background=PALE,
            foreground=TEAL,
            bordercolor=TEAL,
            lightcolor=PALE,
            darkcolor=PALE,
            font=font(14, True),
        )
        self.model = tk.StringVar(value=str(model_path))
        self.video = tk.StringVar(value=str(video_path or ""))
        self.audience = tk.StringVar(value=next(iter(AUDIENCES)))
        initial_mode = (
            "Picture, speech and text" if Path(model_path).name == "clip.npz" else "Picture only"
        )
        self.mode = tk.StringVar(value=initial_mode)
        self.status = tk.StringVar()
        self.model_name = tk.StringVar()
        self.video_name = tk.StringVar()
        self.events = queue.Queue()
        self.busy = False
        self.result = None
        self.error = None
        self.compact = False
        self.show_setup = True

        head = frame(root, DARK, padx=20, pady=12)
        head.pack(fill="x")
        glyph = tk.Canvas(head, width=42, height=35, bg=DARK, highlightthickness=0)
        glyph.pack(side="left", padx=(0, 12))
        glyph.create_rectangle(1, 4, 36, 29, outline="#81D2B4", width=2)
        glyph.create_rectangle(7, 9, 41, 34, outline="#DCF0E8", width=1)
        glyph.create_polygon(16, 12, 16, 25, 27, 18, fill="#DCF0E8", outline="")
        label(head, "Video screening", 23, True, WHITE).pack(side="left")
        label(head, "Runs on your device", 13, color="#C6E6DB").pack(side="right")

        nav = frame(root, WHITE, padx=16)
        nav.pack(fill="x")
        self.nav = {}
        for name, caption in (
            ("Screening", "Screen a video"),
            ("Model evidence", "How accurate is it?"),
        ):
            section = frame(nav)
            section.pack(side="left", padx=(0, 10))
            button = tk.Button(
                section,
                text=caption,
                bd=0,
                relief="flat",
                bg=WHITE,
                fg=MUTED,
                activebackground=PALE,
                activeforeground=TEAL,
                font=font(14, True),
                padx=9,
                pady=8,
                highlightthickness=1,
                highlightbackground=WHITE,
                highlightcolor=TEAL,
                cursor="hand2",
                command=lambda name=name: self.navigate(name),
            )
            button.pack()
            underline = frame(section, WHITE, height=3)
            underline.pack(fill="x")
            self.nav[name] = (button, underline)
        self.panel_switch = ttk.Button(nav, text="View report", command=self.switch_panel)
        frame(root, LINE, height=1).pack(fill="x")
        self.workspace = frame(root, BG)
        self.workspace.pack(fill="both", expand=True)
        self.workspace.grid_propagate(False)
        self.workspace.rowconfigure(0, weight=1)
        self.workspace.columnconfigure(2, weight=1)
        self.sidebar = ScrollPage(self.workspace, WHITE, (16, 14))
        self.sidebar.configure(width=270, height=320)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.sidebar.grid_propagate(False)
        self.sidebar.pack_propagate(False)
        self.divider = frame(self.workspace, LINE, width=1)
        self.divider.grid(row=0, column=1, sticky="ns")
        self.review = ScrollPage(self.workspace, BG, (20, 14))
        self.review.grid(row=0, column=2, sticky="nsew")
        self.evidence = ScrollPage(self.workspace, BG, (20, 14))
        self.build_settings()
        self.current = "Screening"
        self.reset_result()
        self.navigate("Screening")
        root.bind("<Configure>", self.resize, add="+")
        root.bind_all("<MouseWheel>", self.wheel, add="+")
        root.protocol("WM_DELETE_WINDOW", root.destroy)

    def wheel(self, event):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None or not event.delta:
            return
        units = (
            -max(1, abs(event.delta) // 120) if event.delta > 0 else max(1, abs(event.delta) // 120)
        )
        for scroll in (self.sidebar, self.review, self.evidence):
            if scroll.scroll_widget(widget, units * 2):
                return "break"

    def build_settings(self):
        parent = self.sidebar.body
        label(parent, "Video setup", 22, True).pack(anchor="w")
        line(parent, 10)
        self.file_button = self.picker(
            parent, "Local video", self.video_name, "Choose a video…", self.choose_video
        )
        line(parent, 12)
        self.audience_box = self.combobox(parent, "Who will watch?", self.audience, AUDIENCES)
        self.mode_box = self.combobox(parent, "What to check", self.mode, MODALITIES)
        self.run_button = ttk.Button(
            parent, text="Screen video", command=self.start, style="Run.TButton"
        )
        self.run_button.pack(fill="x", pady=(10, 4))
        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.status_label = label(parent, textvariable=self.status, size=13, color=MUTED)
        self.status_label.configure(wraplength=212)
        self.status_label.pack(fill="x", pady=(5, 0))
        line(parent, 12)
        self.model_panel = frame(parent)
        self.model_toggle = ttk.Button(parent, text="+   Model settings", command=self.toggle_model)
        self.model_toggle.pack(anchor="w")
        self.model_button = self.picker(
            self.model_panel,
            "Trained visual model",
            self.model_name,
            "Choose model…",
            self.choose_model,
        )
        if not Path(self.model.get()).is_file():
            self.toggle_model()
        self.controls = [self.file_button, self.model_button, self.audience_box, self.mode_box]

    def toggle_model(self):
        if self.model_panel.winfo_manager():
            self.model_panel.pack_forget()
            self.model_toggle.configure(text="+   Model settings")
        else:
            self.model_panel.pack(fill="x", pady=(6, 0))
            self.model_toggle.configure(text="−   Model settings")

    def picker(self, parent, title, name, button_title, command):
        label(parent, title, 13, True).pack(anchor="w")
        filename = label(parent, textvariable=name, size=13, color=MUTED)
        filename.configure(wraplength=210)
        filename.pack(fill="x", pady=(2, 4))
        button = ttk.Button(parent, text=button_title, command=command)
        button.pack(fill="x", pady=(0, 8))
        return button

    def combobox(self, parent, title, variable, options):
        label(parent, title, 13, True).pack(anchor="w")
        box = ttk.Combobox(
            parent,
            textvariable=variable,
            values=list(options),
            state="readonly",
            width=18,
            font=font(13),
        )
        box.pack(fill="x", pady=(3, 9))
        box.bind("<<ComboboxSelected>>", lambda _: self.reset_result())
        return box

    def navigate(self, name):
        self.current = name
        for key, (button, bar) in self.nav.items():
            button.configure(fg=TEAL if key == name else MUTED)
            bar.configure(bg=TEAL if key == name else WHITE)
        if name == "Screening":
            self.evidence.grid_remove()
            self.layout_screening()
        else:
            self.panel_switch.pack_forget()
            self.sidebar.grid_remove()
            self.divider.grid_remove()
            self.review.grid_remove()
            self.evidence.grid(row=0, column=0, columnspan=3, sticky="nsew")
            show_evidence(self.evidence.body, Path(self.model.get()), on_upload_test=self.test_uploads)
            self.evidence.canvas.yview_moveto(0)

    def test_uploads(self):
        if self.busy:
            messagebox.showinfo("Screening in progress", "Wait for the current video to finish, then start this test.", parent=self.root)
            return
        from ui_upload_test import open_upload_test

        open_upload_test(self.root, Path(self.model.get()), AUDIENCES[self.audience.get()], MODALITIES[self.mode.get()])

    def resize(self, event):
        if event.widget is self.root and (event.width < 850) != self.compact:
            self.compact = event.width < 850
            if self.current == "Screening":
                self.layout_screening()

    def switch_panel(self):
        self.show_setup = not self.show_setup
        self.layout_screening()

    def layout_screening(self):
        if not self.compact:
            self.panel_switch.pack_forget()
            self.sidebar.grid(row=0, column=0, columnspan=1, sticky="ns")
            self.divider.grid()
            self.review.grid(row=0, column=2, columnspan=1, sticky="nsew")
            return
        self.panel_switch.configure(text="View report" if self.show_setup else "Video setup")
        self.panel_switch.pack(side="right", pady=3)
        self.divider.grid_remove()
        visible, hidden = (
            (self.sidebar, self.review) if self.show_setup else (self.review, self.sidebar)
        )
        hidden.grid_remove()
        visible.grid(row=0, column=0, columnspan=3, sticky="nsew")

    def choose_video(self):
        current = Path(self.video.get())
        launch_dir = Path(os.environ.get("SCREENING_LAUNCH_DIR", PROJECT_ROOT))
        examples = launch_dir / "Showcase"
        initial = current.parent if current.is_file() else examples if examples.is_dir() else None
        path = filedialog.askopenfilename(
            title="Choose a local video", filetypes=VIDEO_FILES, parent=self.root, initialdir=initial
        )
        if path:
            self.video.set(path)
            self.reset_result()

    def choose_model(self):
        path = filedialog.askopenfilename(
            title="Choose a trained visual model",
            parent=self.root,
            initialdir=Path(self.model.get()).parent,
            filetypes=[("Screening models", "*.npz")],
        )
        if path:
            self.model.set(path)
            self.reset_result()

    def reset_result(self):
        self.result = None
        self.error = None
        self.video_name.set(Path(self.video.get()).name if self.video.get() else "No file selected")
        self.model_name.set(Path(self.model.get()).name)
        video_ok = Path(self.video.get()).is_file()
        model_ok = Path(self.model.get()).is_file()
        self.run_button.configure(state="normal" if video_ok and model_ok else "disabled")
        self.status.set(
            "Choose a trained .npz model."
            if not model_ok
            else ("Ready to screen." if video_ok else "Choose a video file to enable screening.")
        )
        show_empty(self.review.body, video_ready=video_ok, model_ready=model_ok)
        self.review.canvas.yview_moveto(0)

    def start(self):
        if self.busy:
            return
        video, model = Path(self.video.get()), Path(self.model.get())
        if not video.is_file() or not model.is_file():
            self.reset_result()
            return
        self.busy = True
        self.result = None
        self.error = None
        self.run_button.configure(state="disabled")
        for control in self.controls:
            control.configure(state="disabled")
        self.progress.pack(fill="x", before=self.status_label, pady=(3, 2))
        self.progress.start(10)
        self.status.set("Screening video…")
        self.show_setup = False
        self.layout_screening()
        show_empty(self.review.body, busy=True)
        args = (video, model, AUDIENCES[self.audience.get()], MODALITIES[self.mode.get()])
        threading.Thread(target=self.analyse, args=args, daemon=True).start()
        self.root.after(100, self.receive_result)

    def analyse(self, video, model, audience, modalities):
        try:
            from screening_pipeline import screen

            result = screen(video, model, audience=audience, modalities=modalities)
            self.events.put((result, None))
        except Exception as exc:
            self.events.put((None, str(exc) or type(exc).__name__))

    def receive_result(self):
        try:
            result, error = self.events.get_nowait()
        except queue.Empty:
            self.root.after(120, self.receive_result)
            return
        self.busy = False
        self.progress.stop()
        self.progress.pack_forget()
        for control in self.controls:
            control.configure(state="readonly" if isinstance(control, ttk.Combobox) else "normal")
        self.run_button.configure(state="normal")
        self.error = error
        if error:
            self.status.set("Screening failed. See the result for details.")
            show_empty(self.review.body, error=error)
        else:
            self.result = result
            self.status.set("Report ready.")
            show_results(
                self.review.body,
                result,
                self.export,
                video_path=Path(self.video.get()),
                retry=self.start,
            )
        self.review.canvas.yview_moveto(0)

    def export(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save screening report",
            initialfile="screening-report.json",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            parent=self.root,
        )
        if path:
            try:
                save_report(path, self.result)
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("Could not save report", str(exc), parent=self.root)
            else:
                self.status.set("Report saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="trained visual screening model"
    )
    parser.add_argument("--video", type=Path, help="preselect a local video")
    args = parser.parse_args()
    root = tk.Tk()
    ScreeningWindow(root, args.model, args.video)
    root.mainloop()


if __name__ == "__main__":
    main()
