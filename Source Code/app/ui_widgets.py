"""Common typography, controls and scrolling for the local screening window."""

import tkinter as tk
from tkinter import ttk


BG = "#F4F6F5"
WHITE = "#FFFFFF"
INK = "#152E31"
MUTED = "#4E6568"
LINE = "#C8D5D2"
TEAL = "#006D60"
DARK = "#103D3E"
PALE = "#E3F2EC"
AMBER = "#85541B"
FONT = "Segoe UI"


def font(size, bold=False):
    return (FONT, -size, "bold" if bold else "normal")


def label(parent, text="", size=14, bold=False, color=INK, *, textvariable=None):
    return tk.Label(
        parent,
        text=text,
        textvariable=textvariable,
        anchor="w",
        justify="left",
        bg=parent.cget("bg"),
        fg=color,
        font=font(size, bold),
        bd=0,
    )


def paragraph(parent, text, color=MUTED, top=3):
    field = label(parent, text, color=color)
    field.configure(wraplength=340)
    field.pack(fill="x", pady=(top, 0))
    field.bind("<Configure>", lambda event: field.configure(wraplength=max(80, event.width - 3)))
    return field


def frame(parent, bg=None, **kwargs):
    return tk.Frame(parent, bg=bg or parent.cget("bg"), **kwargs)


def line(parent, pady=12):
    tk.Frame(parent, bg=LINE, height=1).pack(fill="x", pady=pady)


def metrics_row(parent, values):
    """One aligned band with a value and descriptive label per column."""
    band = frame(parent, WHITE, highlightthickness=1, highlightbackground=LINE)
    band.pack(fill="x", pady=(9, 9))
    for index, (name, value) in enumerate(values):
        band.columnconfigure(index, weight=1, uniform="stat")
        cell = frame(band, padx=10, pady=9)
        cell.grid(row=0, column=index, sticky="nsew")
        label(cell, value, 22, True).pack(anchor="w")
        caption = label(cell, name, 12, color=MUTED)
        caption.configure(wraplength=125)
        caption.pack(fill="x")
        caption.bind(
            "<Configure>", lambda event, field=caption: field.configure(wraplength=max(35, event.width))
        )


class ScrollPage(tk.Frame):
    """Native scrollbar and mouse wheel for a wide content column."""

    def __init__(self, parent, bg=BG, padding=(18, 14)):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.bar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=self.bar.set, yscrollincrement=20)
        self.body = frame(self.canvas, bg, padx=padding[0], pady=padding[1])
        window = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind(
            "<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))

    def scroll_widget(self, widget, units):
        if self.winfo_ismapped() and (widget is self or str(widget).startswith(str(self) + ".")):
            if isinstance(widget, (ttk.Treeview, ttk.Combobox)):
                return False
            self.canvas.yview_scroll(units, "units")
            return True
        return False


def configure_style(root):
    root.option_add("*Font", font(14))
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=font(14), foreground=INK)
    style.configure(
        "TButton",
        background=WHITE,
        foreground=INK,
        bordercolor=LINE,
        lightcolor=WHITE,
        darkcolor=WHITE,
        padding=(10, 6),
        focuscolor=TEAL,
    )
    style.map(
        "TButton",
        background=[("pressed", PALE), ("active", "#E8F0ED")],
        foreground=[("disabled", "#657677")],
    )
    style.configure(
        "Run.TButton",
        background=TEAL,
        foreground=WHITE,
        bordercolor=TEAL,
        lightcolor=TEAL,
        darkcolor=TEAL,
        font=font(15, True),
        padding=(12, 9),
        focuscolor=WHITE,
    )
    style.map(
        "Run.TButton",
        background=[("disabled", "#DCE4E2"), ("active", "#00584E")],
        foreground=[("disabled", MUTED), ("active", WHITE)],
    )
    style.configure(
        "TCombobox",
        fieldbackground=WHITE,
        background=WHITE,
        bordercolor=LINE,
        darkcolor=WHITE,
        lightcolor=WHITE,
        arrowsize=14,
        padding=5,
    )
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)], foreground=[("readonly", INK)])
    style.configure(
        "Treeview", rowheight=27, fieldbackground=WHITE, background=WHITE, borderwidth=0, font=font(13)
    )
    style.configure(
        "Treeview.Heading",
        font=font(12, True),
        background="#E6EDEA",
        foreground=INK,
        padding=(5, 6),
        relief="flat",
    )
    style.map("Treeview", background=[("selected", "#D0ECE3")], foreground=[("selected", INK)])
    style.configure("TProgressbar", troughcolor="#DAE4E0", background=TEAL, bordercolor=LINE)
