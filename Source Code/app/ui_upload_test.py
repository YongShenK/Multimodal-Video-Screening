"""Run a private, labelled-video evaluation in a cancellable local process."""

import csv
import json
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ui_widgets import BG, MUTED, WHITE, frame, label, paragraph

AUDIENCES = {"general": "General audience", "under16": "Under 16"}
MODES = {
    "all": "Picture, speech and text",
    "speech": "Picture and speech",
    "frames": "Picture only",
}
CATEGORIES = ("safe", "adult", "harmful", "suicide")


def summary(report):
    n, total = report["scored"], report["submitted"]
    lines = [f"{n} of {total} submitted clips scored · {total-n} excluded or unavailable"]
    if n:
        low, high = report["accuracy_wilson_95"]
        lines.append(
            f"Category accuracy   {report['accuracy']:.1%}   (95% interval {low:.1%}–{high:.1%})"
        )
        decision = report["content_review_by_source_safe_unsafe"]
        lines.append(f"Missed unsafe clips   {decision['fn']} of {decision['fn']+decision['tp']}")
        lines.append(
            f"Safe clips sent for review   {decision['fp']} of {decision['fp']+decision['tn']}"
        )
        lines += ["", "Correct category predictions by reference label"]
        for category in report["predicted_columns"]:
            info = report["per_class"].get(category)
            if info:
                hits = report["confusion_actual_by_predicted"][category][category]
                lines.append(
                    f"  {category.capitalize()}   {hits}/{info['scored']} ({info['recall']:.1%})"
                )
            else:
                lines.append(f"  {category.capitalize()}   No scored examples")
    else:
        lines.append("Accuracy needs at least one scored clip.")
    names = {
        "exact_tikharm_overlap": "Exact copy of a TikHarm clip",
        "likely_tikharm_copy": "Likely copy of a TikHarm clip",
        "external_duplicate": "Repeated clip in this CSV",
        "conflicting_external_duplicates": "Repeated clips with conflicting labels",
        "linked_to_excluded_clip": "Copy of an excluded clip",
        "external_fingerprint_unavailable": "Could not fingerprint the video",
        "missing_or_unreadable_file": "File missing or unreadable",
    }
    if report["exclusion_counts"]:
        lines += ["", "Reasons for exclusion"]
        for key, count in report["exclusion_counts"].items():
            lines.append(f"  {names.get(key,key.replace('_',' '))}   {count}")
    return "\n".join(lines)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        # The Windows venv executable can launch a child interpreter.
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def dispose(process, scratch):
    try:
        stop_process(process)
    finally:
        if scratch:
            scratch.cleanup()


class UploadTest:
    def __init__(self, parent, model, audience, modalities):
        self.model = Path(model).resolve()
        self.audience, self.modalities = audience, modalities
        self.window = tk.Toplevel(parent)
        w = self.window
        w.title("Test labelled videos")
        w.configure(bg=BG, padx=18, pady=14)
        w.transient(parent.winfo_toplevel())
        w.geometry(f"{min(660,w.winfo_screenwidth()-50)}x{min(685,w.winfo_screenheight()-90)}")
        self.path, self.process, self.scratch, self.result = None, None, None, None
        self.cancelled = False
        self.poll_id = None
        label(w, "Test your own labelled videos", 22, True).pack(anchor="w")
        paragraph(w, f"{AUDIENCES[audience]} · {MODES[modalities]} · {self.model.stem}")
        self.inputs = ttk.Notebook(w)
        self.inputs.pack(fill="x", pady=8)
        self.manual = frame(self.inputs, WHITE, padx=8, pady=5)
        self.sheet = frame(self.inputs, WHITE, padx=8, pady=5)
        self.inputs.add(self.manual, text="Choose videos")
        self.inputs.add(self.sheet, text="Use a CSV")
        paragraph(
            self.manual,
            "Choose the category you independently assigned, then add all videos with that label. Add a video again to change its label.",
            top=0,
        )
        group = frame(self.manual)
        group.pack(fill="x", pady=3)
        label(group, "Reference category", 13).pack(side="left", padx=(0, 7))
        self.category = tk.StringVar()
        self.categories = ttk.Combobox(
            group, values=CATEGORIES, textvariable=self.category, state="readonly", width=9
        )
        self.categories.pack(side="left")
        self.add = ttk.Button(
            group, text="Add videos…", command=self.choose_videos, state="disabled"
        )
        self.add.pack(side="left", padx=7)
        self.categories.bind("<<ComboboxSelected>>", lambda _: self.controls())
        self.files = {}
        self.file_list = tk.Listbox(
            self.manual, height=3, selectmode="extended", exportselection=False
        )
        self.file_list.pack(fill="x")
        self.file_list.bind("<<ListboxSelect>>", lambda _: self.controls())
        list_actions = frame(self.manual)
        list_actions.pack(fill="x", pady=2)
        self.remove = ttk.Button(
            list_actions, text="Remove selected", command=self.remove_selected, state="disabled"
        )
        self.remove.pack(side="left")
        self.clear = ttk.Button(
            list_actions, text="Clear list", command=self.clear_files, state="disabled"
        )
        self.clear.pack(side="left", padx=5)
        self.counts = tk.StringVar(value="No videos added")
        label(self.manual, textvariable=self.counts, size=12, color=MUTED).pack(anchor="w")
        paragraph(
            self.sheet,
            "Choose a CSV with columns path,label. Use safe, adult, harmful or suicide. Relative paths start in the CSV’s folder.",
            top=0,
        )
        example = frame(self.sheet, WHITE, padx=8, pady=5)
        example.pack(fill="x", pady=(5, 4))
        label(example, "path,label\nclips/example.mp4,safe", 13).pack(anchor="w")
        toolbar = frame(self.sheet)
        toolbar.pack(fill="x", pady=(5, 3))
        self.pick = ttk.Button(toolbar, text="Choose CSV…", command=self.choose)
        self.pick.pack(side="left")
        self.filename = tk.StringVar(value="No CSV selected")
        label(toolbar, textvariable=self.filename, color=MUTED).pack(
            side="left", padx=9, fill="x", expand=True
        )
        actions = frame(w)
        actions.pack(fill="x", pady=4)
        self.go = ttk.Button(
            actions, text="Run test", style="Run.TButton", command=self.start, state="disabled"
        )
        self.go.pack(side="left")
        self.stop = ttk.Button(actions, text="Cancel", command=self.cancel, state="disabled")
        self.stop.pack(side="left", padx=7)
        self.save = ttk.Button(actions, text="Save summary…", command=self.export, state="disabled")
        self.save.pack(side="right")
        self.status = tk.StringVar(value="Clips are processed on this device.")
        self.status_label = label(w, textvariable=self.status, size=13, color=MUTED)
        self.status_label.pack(fill="x", pady=(3, 5))
        self.status_label.bind(
            "<Configure>", lambda e: self.status_label.configure(wraplength=max(100, e.width - 3))
        )
        box = frame(w, WHITE)
        box.pack(fill="both", expand=True)
        self.detail = tk.Text(
            box,
            wrap="word",
            font=("Segoe UI", 10),
            background=WHITE,
            relief="flat",
            padx=9,
            pady=7,
            height=8,
            state="disabled",
        )
        bar = ttk.Scrollbar(box, command=self.detail.yview)
        self.detail.configure(yscrollcommand=bar.set)
        self.detail.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        w.bind("<Destroy>", self.destroyed, add="+")
        self.inputs.bind("<<NotebookTabChanged>>", lambda _: self.changed())
        w.grab_set()

    def display(self, text):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def choose(self):
        if self.process is not None:
            return
        selected = filedialog.askopenfilename(
            parent=self.window,
            title="Choose labelled clips CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if selected:
            self.set_path(selected)

    def set_path(self, path):
        if self.process is not None:
            return
        self.path = Path(path).resolve()
        self.filename.set(self.path.name)
        self.inputs.select(self.sheet)
        self.changed()

    def changed(self):
        if self.process is not None:
            return
        self.result = None
        self.save.configure(state="disabled")
        self.display("")
        self.status.set("Clips are processed on this device.")
        self.controls()

    def controls(self):
        busy = self.process is not None
        manual = self.inputs.select() == str(self.manual)
        self.go.configure(
            state="normal" if not busy and (self.files if manual else self.path) else "disabled"
        )
        self.categories.configure(state="disabled" if busy else "readonly")
        self.pick.configure(state="disabled" if busy else "normal")
        self.add.configure(
            state="normal" if not busy and self.category.get() in CATEGORIES else "disabled"
        )
        self.remove.configure(
            state="normal" if not busy and self.file_list.curselection() else "disabled"
        )
        self.clear.configure(state="normal" if not busy and self.files else "disabled")

    def choose_videos(self):
        if self.process is not None or self.category.get() not in CATEGORIES:
            return
        paths = filedialog.askopenfilenames(
            parent=self.window,
            title=f"Add {self.category.get()} videos",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.mpeg *.wmv"),
                ("All files", "*.*"),
            ],
        )
        if paths:
            for path in paths:
                self.files[Path(path).resolve()] = self.category.get()
            self.refresh_files()

    def refresh_files(self):
        self.file_list.delete(0, "end")
        for path, cat in self.files.items():
            self.file_list.insert("end", f"{cat}    {path.parent.name}/{path.name}")
        counts = Counter(self.files.values())
        self.counts.set(
            "  ·  ".join(f"{k.capitalize()} {counts[k]}" for k in CATEGORIES)
            if counts
            else "No videos added"
        )
        self.changed()

    def remove_selected(self):
        selected = self.file_list.curselection()
        if self.process is None and selected:
            paths = list(self.files)
            for i in selected:
                del self.files[paths[i]]
            self.refresh_files()

    def clear_files(self):
        if self.process is None:
            self.files.clear()
            self.refresh_files()

    def start(self):
        manual = self.inputs.select() == str(self.manual)
        if self.process is not None or not (self.files if manual else self.path):
            return
        self.scratch = tempfile.TemporaryDirectory(prefix="screening-upload-test-")
        folder = Path(self.scratch.name)
        self.output = folder / "summary.json"
        self.log = folder / "progress.log"
        manifest = self.path
        if manual:
            manifest = folder / "reference-labels.csv"
            with manifest.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(("path", "label"))
                writer.writerows(self.files.items())
        script = Path(__file__).with_name("evaluate_uploads.py")
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe" and python.with_name("python.exe").is_file():
            python = python.with_name("python.exe")
        cmd = [
            str(python),
            "-u",
            str(script),
            str(manifest),
            "--model",
            str(self.model),
            "--mode",
            self.modalities,
            "--audience",
            self.audience,
            "--output",
            str(self.output),
            "--progress",
        ]
        # The editable source bundle reuses the reference index from the installed app.
        data = os.environ.get("SCREENING_REFERENCE_DATA")
        if data:
            cmd.extend(["--tikharm", str(Path(data) / "manifest.csv"),
                        "--cache", str(Path(data) / "external-rlvs")])
        self.result = None
        self.cancelled = False
        self.save.configure(state="disabled")
        self.display("")
        try:
            with self.log.open("wb") as log:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
        except OSError as exc:
            self.scratch.cleanup()
            self.scratch = None
            self.status.set(f"Could not start the evaluator. {exc}")
            return
        self.inputs.tab(self.sheet if manual else self.manual, state="disabled")
        self.controls()
        self.stop.configure(state="normal")
        self.status.set("Starting local evaluator…")
        self.poll_id = self.window.after(200, self.poll)

    def poll(self):
        self.poll_id = None
        code = self.process.poll()
        with self.log.open("rb") as stream:
            stream.seek(max(0, self.log.stat().st_size - 5000))
            lines = stream.read().decode("utf-8", "replace").splitlines()
        if code is None:
            progress = next(
                (
                    s
                    for s in reversed(lines)
                    if s.startswith(("Checking dataset", "Screening clip", "Fingerprinting "))
                ),
                None,
            )
            if progress and not self.cancelled:
                self.status.set(progress)
            self.poll_id = self.window.after(250, self.poll)
            return
        try:
            if self.cancelled:
                self.status.set("Test cancelled.")
            elif code:
                last = next((s for s in reversed(lines) if s.strip()), "The evaluator stopped.")
                self.status.set(last.removeprefix("Evaluation failed: ")[:550])
            else:
                self.result = json.loads(self.output.read_text(encoding="utf-8"))
                self.display(summary(self.result))
                self.status.set("Test complete.")
                self.save.configure(state="normal")
        except (OSError, ValueError, KeyError) as exc:
            self.result = None
            self.status.set(f"Could not read the evaluation result. {exc}")
        finally:
            self.process = None
            self.scratch.cleanup()
            self.scratch = None
            for tab in (self.manual, self.sheet):
                self.inputs.tab(tab, state="normal")
            self.controls()
            self.stop.configure(state="disabled")

    def cancel(self):
        if self.process is not None:
            self.cancelled = True
            self.stop.configure(state="disabled")
            self.status.set("Cancelling local evaluator…")
            threading.Thread(target=stop_process, args=(self.process,)).start()

    def export(self):
        if not self.result:
            return
        path = filedialog.asksaveasfilename(
            parent=self.window,
            title="Save evaluation summary",
            initialfile="labelled-video-results.json",
            defaultextension=".json",
            filetypes=[("JSON summary", "*.json")],
        )
        if path:
            tmp = None
            try:
                target = Path(path)
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False, mode="w", encoding="utf-8"
                ) as f:
                    tmp = Path(f.name)
                    json.dump(self.result, f, indent=2, ensure_ascii=False, allow_nan=False)
                os.replace(tmp, target)
            except OSError as exc:
                messagebox.showerror("Could not save summary", str(exc), parent=self.window)
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)

    def destroyed(self, event):
        if event.widget is not self.window:
            return
        if self.poll_id:
            self.window.after_cancel(self.poll_id)
        if self.process or self.scratch:
            threading.Thread(target=dispose, args=(self.process, self.scratch)).start()
            self.process = self.scratch = None


def open_upload_test(parent, model_path, audience, modalities):
    root = parent.winfo_toplevel()
    dialog = getattr(root, "_upload_test", None)
    if dialog is not None and dialog.window.winfo_exists():
        if dialog.process is not None or (dialog.model, dialog.audience, dialog.modalities) == (
            Path(model_path).resolve(),
            audience,
            modalities,
        ):
            dialog.window.deiconify()
            dialog.window.lift()
            return dialog
        dialog.window.destroy()
    root._upload_test = UploadTest(root, model_path, audience, modalities)
    return root._upload_test
