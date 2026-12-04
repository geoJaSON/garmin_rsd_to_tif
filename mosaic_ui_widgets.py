"""Shared styling and hover tips for the desktop interface."""

import tkinter as tk
from tkinter import font, ttk


PAPER = "#ffffff"
CANVAS = "#f6f8f7"
INK = "#1a302c"
MUTED = "#546964"
ACCENT = "#176958"
LINE = "#d7e0dc"


def style_window(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    families = set(font.families(root))
    family = next((f for f in ("Inter", "Segoe UI", "Source Sans 3", "Helvetica") if f in families),
                  font.nametofont("TkDefaultFont").actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        font.nametofont(name).configure(family=family, size=10)
    style.configure(".", font="TkDefaultFont", background=PAPER, foreground=INK,
                    bordercolor=LINE, focuscolor=ACCENT, darkcolor=LINE, lightcolor=LINE)
    style.configure("TFrame", background=PAPER)
    style.configure("TLabel", background=PAPER)
    style.configure("Title.TLabel", font=(family, 19, "bold"))
    style.configure("Heading.TLabel", font=(family, 13, "bold"))
    style.configure("Field.TLabel", font=(family, 10, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Empty.TLabel", foreground=MUTED, background=PAPER)
    style.configure("Error.TLabel", foreground="#9c352e")
    style.configure("TButton", padding=(10, 5), relief="raised", background=PAPER, width=0,
                    borderwidth=1, focusthickness=1, darkcolor=PAPER, lightcolor=PAPER, anchor="center")
    style.map("TButton", background=[("disabled", CANVAS), ("active", "#edf4f0")],
              foreground=[("disabled", "#788883")])
    style.configure("Primary.TButton", padding=(18, 8), background=ACCENT, foreground="white",
                    bordercolor=ACCENT, darkcolor=ACCENT, lightcolor=ACCENT,
                    focuscolor="white", font=(family, 10, "bold"))
    style.map("Primary.TButton", background=[("disabled", "#e2e9e5"), ("active", "#105344")],
              foreground=[("disabled", "#64746e")],
              bordercolor=[("disabled", "#e2e9e5")])
    style.configure("TCheckbutton", padding=(0, 4), background=PAPER, indicatorsize=15,
                    indicatormargin=(0, 0, 7, 0), indicatorbackground=PAPER)
    style.map("TCheckbutton", background=[("active", PAPER)],
              indicatorbackground=[("disabled", "#dce3df"), ("selected", ACCENT)],
              indicatorforeground=[("disabled", MUTED), ("selected", "white")])
    for name in ("TEntry", "TCombobox"):
        style.configure(name, padding=(6, 5), fieldbackground=PAPER, foreground=INK)
    style.map("TCombobox", fieldbackground=[("readonly", PAPER)])
    style.configure("Path.TEntry", foreground=MUTED, borderwidth=0, padding=(0, 2),
                    fieldbackground=PAPER)
    style.map("Path.TEntry", fieldbackground=[("readonly", PAPER)])
    style.configure("TSeparator", background=LINE)
    style.configure("Treeview", background=PAPER, fieldbackground=PAPER, borderwidth=0,
                    rowheight=31, font=(family, 10))
    style.map("Treeview", background=[("selected", "#dcefe7")], foreground=[("selected", INK)])
    style.configure("Treeview.Heading", background=CANVAS, foreground=MUTED, borderwidth=0,
                    relief="flat", padding=(4, 6), font=(family, 9))
    style.map("Treeview.Heading", background=[("active", CANVAS)])
    style.configure("Vertical.TScrollbar", arrowsize=12, width=12, background="#d7e0dc",
                    troughcolor=CANVAS, borderwidth=0)


def tooltip(widget, text):
    """Display a string or a callable's current value while the pointer rests."""
    timer = None
    bubble = None

    def hide(_event=None):
        nonlocal timer, bubble
        if timer is not None:
            widget.after_cancel(timer)
            timer = None
        if bubble is not None:
            bubble.destroy()
            bubble = None

    def show():
        nonlocal timer, bubble
        timer = None
        message = text() if callable(text) else text
        if not message:
            return
        bubble = tk.Toplevel(widget)
        bubble.withdraw()
        bubble.overrideredirect(True)
        tk.Label(bubble, text=message, background=INK, foreground=PAPER, padx=9, pady=5,
                 wraplength=430, justify="left", font="TkDefaultFont").pack()
        bubble.update_idletasks()
        x = min(widget.winfo_pointerx() + 10, widget.winfo_screenwidth() - bubble.winfo_reqwidth())
        y = min(widget.winfo_pointery() + 19, widget.winfo_screenheight() - bubble.winfo_reqheight())
        bubble.geometry(f"+{max(0, x)}+{max(0, y)}")
        bubble.deiconify()

    def schedule(_event):
        nonlocal timer
        hide()
        timer = widget.after(550, show)

    widget.bind("<Enter>", schedule, add="+")
    widget.bind("<Motion>", schedule, add="+")
    for event in ("<Leave>", "<ButtonPress>", "<Destroy>"):
        widget.bind(event, hide, add="+")
