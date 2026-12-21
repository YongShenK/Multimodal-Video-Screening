"""Local, on-demand playback and frame scrubbing for one review moment."""

import queue
import threading
from time import monotonic
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from ui_results import fmt_time
from video_orientation import display_pixels
from ui_widgets import BG, DARK, INK, MUTED, TEAL, WHITE, frame, label


def play_range(path, start, end, stop, send, *, muted=False):
    """Decode the selected range in a worker. The player and its audio device live here."""
    import av
    from ffpyplayer.player import MediaPlayer

    # Screening times start at the first video sample. The player seeks from the
    # container start (which may include earlier audio) and reports absolute PTS.
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as media:
        if not media.streams.video:
            raise ValueError("This file contains no readable video track.")
        stream = media.streams.video[0]
        video_origin = float((stream.start_time or 0) * stream.time_base)
        container_origin = float(media.start_time or 0) / av.time_base
    # Keep the player open at EOF so get_frame() reports completion. Its initial
    # seek may land on an earlier keyframe; enable audio at the requested time.
    player = MediaPlayer(
        str(path),
        ff_opts={
            "ss": max(0.0, start + video_origin - container_origin),
            "t": end - start,
            "autoexit": False,
            "out_fmt": "rgb24",
            "an": muted,
            "volume": 0,
        },
        lib_opts={"protocol_whitelist": "file,pipe"},
    )
    try:
        last_progress = monotonic()
        audio_started = False
        while not stop.is_set():
            item, delay = player.get_frame()
            if delay == "eof":
                break
            if item is None:
                if monotonic() - last_progress > 12:
                    raise RuntimeError(
                        "Playback stalled. You can still drag the slider to inspect frames."
                    )
                stop.wait(0.012)
                continue
            pixels, stamp = item
            stamp -= video_origin
            if stamp >= end:
                break
            last_progress = monotonic()
            if stamp >= start - 1e-6:
                if not muted and not audio_started:
                    player.set_volume(1)
                    audio_started = True
                image = Image.frombytes("RGB", pixels.get_size(), bytes(pixels.to_bytearray()[0]))
                image.thumbnail((760, 430), Image.Resampling.BILINEAR)
                send(image, max(start, stamp))
            stop.wait(max(0.0, min(float(delay), 0.12)))
    finally:
        player.close_player()


def read_frame(path, seconds, maximum=(640, 360)):
    import av

    if not Path(path).is_file():
        raise ValueError("The source video is no longer available.")
    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as media:
        if not media.streams.video:
            raise ValueError("This file contains no readable video track.")
        stream = media.streams.video[0]
        stream.codec_context.thread_count = 2
        origin = int(stream.start_time or 0)
        time_base = float(stream.time_base)
        target_pts = origin + round(seconds / time_base)
        try:
            media.seek(target_pts, stream=stream, backward=True, any_frame=False)
        except av.FFmpegError:
            # Non-indexed containers can still decode linearly from their first frame.
            media.seek(0, backward=True)
        selected = None
        timestamp = seconds
        for item in media.decode(stream):
            if item.pts is None:
                continue
            t = (item.pts - origin) * time_base
            if t > seconds and selected is not None:
                break
            selected, timestamp = item, t
            if t >= seconds:
                break
        if selected is None:
            raise ValueError("No frame was found at this timestamp.")
        # Resize the decoded frame before converting colour, keeping temporary memory small.
        ratio = min(1.0, maximum[0] / selected.width, maximum[1] / selected.height)
        resized = selected.reformat(
            width=max(1, round(selected.width * ratio)),
            height=max(1, round(selected.height * ratio)),
            format="rgb24",
        )
        image = display_pixels(selected, resized.to_image())
        image.thumbnail(maximum, Image.Resampling.BILINEAR)
        scale = min(maximum[0] / image.width, maximum[1] / image.height, 4.0)
        if scale > 1:
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR
            )
        return image, max(0.0, timestamp)


def decode_requested_frames(path, requests, results, stopped):
    """The decoding worker owns no Tk objects, including while its window is closing."""
    while not stopped.is_set():
        job = requests.get()
        if job is None:
            return
        while not requests.empty():
            job = requests.get_nowait()
            if job is None:
                return
        serial, target, size = job
        try:
            img, at = read_frame(path, target, size)
            outcome = (serial, img, at, None)
        except Exception as exc:
            outcome = (serial, None, None, str(exc) or "This frame could not be decoded.")
        if not stopped.is_set():
            results.put(outcome)


def stream_updates(path, target, end, cancel, updates, device_lock, muted):
    def enqueue(kind, value):
        while not cancel.is_set():
            try:
                updates.put_nowait((cancel, kind, value))
                return
            except queue.Full:
                try:
                    updates.get_nowait()
                except queue.Empty:
                    continue

    # A mute/seek restart may arrive before the previous decoder has released its device.
    with device_lock:
        if cancel.is_set():
            return
        try:
            play_range(
                path, target, end, cancel, lambda img, at: enqueue("frame", (img, at)), muted=muted
            )
            enqueue("end", None)
        except Exception as exc:
            enqueue("error", str(exc) or "Playback unavailable. Drag the slider to inspect frames.")


class FramePreview:
    def __init__(self, parent, path, segment):
        self.path = Path(path)
        self.start = float(segment["start_seconds"])
        self.end = float(segment["end_seconds"])
        self.focus = max(self.start, min(self.end, float(segment.get("focus_seconds", self.start))))
        self.play_stop = None
        self.device_lock = threading.Lock()
        self.play_updates = queue.Queue(maxsize=2)
        self.requests = queue.Queue()
        self.results = queue.Queue()
        self.stop = threading.Event()
        self.serial = 0
        self.photo = None
        self.poll_id = None
        self.debounce_id = None
        self.window = tk.Toplevel(parent)
        self.window.title("Review video")
        self.window.transient(parent)
        self.window.configure(bg=BG)
        self.window.geometry("620x490")
        self.window.minsize(385, 350)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Destroy>", self.destroyed, add="+")
        panel = frame(self.window, BG, padx=14, pady=12)
        panel.pack(fill="both", expand=True)
        label(panel, "Review video", 20, True).pack(anchor="w")
        label(
            panel, f"Playback range  {fmt_time(self.start)} – {fmt_time(self.end)}", 13, color=MUTED
        ).pack(anchor="w", pady=(2, 9))
        self.image = tk.Label(panel, bg=DARK, fg=WHITE, text="Loading frame…", bd=0)
        self.image.pack(fill="both", expand=True)
        self.position = tk.DoubleVar(value=self.focus)
        self.slider = ttk.Scale(
            panel,
            from_=self.start,
            to=self.end,
            variable=self.position,
            command=self.changed,
            takefocus=1,
        )
        self.slider.pack(fill="x", pady=(8, 4))
        self.slider.bind("<Left>", lambda e: self.step(-0.1))
        self.slider.bind("<Right>", lambda e: self.step(0.1))
        self.status = tk.StringVar()
        footer = frame(panel)
        footer.pack(fill="x")
        self.play = ttk.Button(footer, text="Play", command=self.toggle_play)
        self.play.pack(side="left")
        self.muted = tk.BooleanVar(value=False)
        self.mute = ttk.Checkbutton(
            footer, text="Mute", variable=self.muted, command=self.change_audio
        )
        self.mute.pack(side="left", padx=8)
        label(panel, textvariable=self.status, size=13, color=INK).pack(anchor="w", pady=(4, 0))
        ttk.Button(footer, text="Close", command=self.close).pack(side="right")
        self.slider.focus_set()
        threading.Thread(
            target=decode_requested_frames,
            args=(self.path, self.requests, self.results, self.stop),
            daemon=True,
        ).start()
        self.changed(self.focus)
        self.poll_id = self.window.after(60, self.poll)

    def step(self, delta):
        value = max(self.start, min(self.end, self.position.get() + delta))
        self.slider.set(value)
        return "break"

    def changed(self, value):
        self.stop_play()
        self.serial += 1
        target = float(value)
        self.status.set(f"Selected  {fmt_time(target)}")
        if self.debounce_id is not None:
            self.window.after_cancel(self.debounce_id)
        self.debounce_id = self.window.after(50, lambda: self.submit(target))

    def stop_play(self):
        if self.play_stop is not None:
            self.play_stop.set()
            self.play_stop = None
            self.play.configure(text="Play")

    def change_audio(self):
        if self.play_stop is not None:
            self.stop_play()
            self.toggle_play()

    def toggle_play(self):
        if self.play_stop is not None:
            self.stop_play()
            self.status.set(f"Paused at {fmt_time(self.position.get())}")
            return
        target = float(self.position.get())
        if target >= self.end - 0.07:
            target = self.start
        self.serial += 1
        if self.debounce_id is not None:
            self.window.after_cancel(self.debounce_id)
            self.debounce_id = None
        cancel = threading.Event()
        self.play_stop = cancel
        self.play.configure(text="Pause")
        self.status.set("Opening video…")
        threading.Thread(
            target=stream_updates,
            args=(
                self.path,
                target,
                self.end,
                cancel,
                self.play_updates,
                self.device_lock,
                self.muted.get(),
            ),
            daemon=True,
        ).start()

    def submit(self, target):
        self.debounce_id = None
        size = (max(60, self.image.winfo_width() - 4), max(45, self.image.winfo_height() - 4))
        # At the exact end of a clip, seek just before EOF.
        self.requests.put((self.serial, min(target, max(self.start, self.end - 0.001)), size))

    def poll(self):
        self.poll_id = None
        while not self.results.empty():
            serial, img, at, error = self.results.get_nowait()
            if serial != self.serial:
                continue
            if error:
                self.photo = None
                self.image.configure(image="", text="Frame unavailable")
                self.status.set(error)
            else:
                self.photo = ImageTk.PhotoImage(img, master=self.window)
                self.image.configure(image=self.photo, text="")
                self.status.set(f"Frame  {fmt_time(at)}   ·   Drag to seek")
        while True:
            try:
                handle, kind, value = self.play_updates.get_nowait()
            except queue.Empty:
                break
            if handle is not self.play_stop:
                continue
            if kind == "frame":
                img, at = value
                self.photo = ImageTk.PhotoImage(img, master=self.window)
                self.image.configure(image=self.photo, text="")
                self.position.set(at)
                self.status.set(f"Playing  {fmt_time(at)}")
            else:
                self.stop_play()
                if kind == "end":
                    self.position.set(self.end)
                    self.status.set("End of playback range")
                else:
                    self.status.set(value)
        self.poll_id = self.window.after(25, self.poll)

    def destroyed(self, event):
        if event.widget is self.window:
            if self.play_stop is not None:
                self.play_stop.set()
            self.stop.set()
            self.requests.put(None)
            self.photo = None

    def close(self):
        self.stop_play()
        self.stop.set()
        self.requests.put(None)
        for job in (self.poll_id, self.debounce_id):
            if job is not None:
                self.window.after_cancel(job)
        self.window.destroy()
