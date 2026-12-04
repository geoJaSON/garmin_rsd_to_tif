"""Advanced processing settings and saved transducer offsets for the desktop UI."""

from contextlib import closing
from dataclasses import replace
import math
import os
from pathlib import Path
import sqlite3
import sys
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from mosaic_job import MosaicSettings
from mosaic_ui_widgets import tooltip


def _profile_path():
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "Garmin Mosaic" / "boats.sqlite3"


def _read_profiles():
    path = _profile_path()
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT name, forward_m, starboard_m FROM boats ORDER BY name COLLATE NOCASE")
        return {name: (forward, starboard) for name, forward, starboard in rows}


def _store_profile(name, offsets, overwrite=False):
    path = _profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS boats "
                   "(name TEXT PRIMARY KEY COLLATE NOCASE, forward_m REAL, starboard_m REAL)")
        query = "INSERT INTO boats (name, forward_m, starboard_m) VALUES (?, ?, ?)"
        if overwrite:
            query += (" ON CONFLICT(name) DO UPDATE SET forward_m = excluded.forward_m, "
                      "starboard_m = excluded.starboard_m")
        db.execute(query, (name, *offsets))


def _display(value, fallback="Auto"):
    return fallback if value is None else str(value)


def _number(raw, label, *, fallback=None, cast=float):
    raw = raw.strip()
    if fallback is not None and raw.casefold() in ("", fallback.casefold()):
        return None
    try:
        value = cast(raw)
    except ValueError:
        kind = "whole number" if cast is int else "number"
        raise ValueError(f"Enter a {kind} for {label.lower()}.") from None
    if cast is float and not math.isfinite(value):
        raise ValueError(f"Enter a finite number for {label.lower()}.")
    return value


class _AdvancedDialog(tk.Toplevel):
    def __init__(self, parent, current):
        super().__init__(parent)
        self.withdraw()
        self.title("Advanced settings")
        self.transient(parent.winfo_toplevel())
        self.resizable(False, False)
        self.current = current
        self.result = None

        content = ttk.Frame(self, padding=(20, 18))
        content.grid(sticky="nsew")
        survey = ttk.Frame(content)
        survey.grid(row=0, column=0, padx=(0, 24), sticky="n")
        boat = ttk.Frame(content)
        boat.grid(row=0, column=1, sticky="new")
        self.altitude = tk.StringVar(self, current.altitude_source.title())
        self.swath = tk.StringVar(self, _display(current.swath_limit_m, "Full"))
        self.salinity = tk.StringVar(self, str(current.salinity_ppt))
        self.port = tk.StringVar(self, _display(current.port_channel_id))
        self.starboard = tk.StringVar(self, _display(current.starboard_channel_id))
        self.forward = tk.StringVar(self, _display(current.offset_forward_m))
        self.lateral = tk.StringVar(self, _display(current.offset_starboard_m))
        self.profile = tk.StringVar(self)

        ttk.Label(survey, text="Survey", style="Heading.TLabel").grid(row=0, sticky="w")
        self.field(survey, 1, "Altitude source", self.altitude,
                   "Auto checks recorded depths against sidescan returns and looks for a bottom echo on pings with unusable depth.",
                   choices=("Auto", "Recorded", "Sidescan"), readonly=True)
        self.field(survey, 3, "Swath limit (m)", self.swath,
                   "Maximum ground range to keep on each side. Full keeps the entire swath.",
                   choices=("Full",))
        self.field(survey, 5, "Salinity (ppt)", self.salinity,
                   "Water salinity used to calculate sonar absorption. Fresh water is 0 ppt.")
        self.field(survey, 7, "Port channel ID", self.port,
                   "Choose Auto to identify the port channel from the recording.", choices=("Auto",))
        self.field(survey, 9, "Starboard channel ID", self.starboard,
                   "Choose Auto to identify the starboard channel from the recording.", choices=("Auto",))

        ttk.Label(boat, text="Transducer", style="Heading.TLabel").grid(row=0, sticky="w")
        try:
            self.profiles = _read_profiles()
        except (sqlite3.Error, OSError) as exc:
            self.profiles = {}
            self.after_idle(lambda error=str(exc): messagebox.showerror(
                "Couldn’t read boat profiles", error, parent=self))
        self.selector = self.field(boat, 1, "Boat profile", self.profile,
                                   "Load saved transducer offsets for a boat.",
                                   choices=tuple(self.profiles), readonly=True)
        self.selector.bind("<<ComboboxSelected>>", self.load_profile)
        self.field(boat, 3, "Forward offset (m)", self.forward,
                   "Positive is ahead of the GPS antenna. Auto estimates a survey alignment from reciprocal passes.",
                   choices=("Auto",))
        self.field(boat, 5, "Starboard offset (m)", self.lateral,
                   "Positive is to starboard of the GPS antenna. Enter 0 for a known zero offset.",
                   choices=("Auto",))
        save = ttk.Button(boat, text="Save profile…", command=self.save_profile)
        save.grid(row=7, column=0, sticky="w", pady=(10, 0))
        tooltip(save, "Save these two offsets under a boat name for future recordings.")
        self.forward.trace_add("write", self.match_profile)
        self.lateral.trace_add("write", self.match_profile)
        self.match_profile()

        options = ttk.Frame(content)
        options.grid(row=1, columnspan=2, sticky="ew", pady=(16, 0))
        self.flags = {}
        for index, (key, label, hint) in enumerate((
            ("apply_destripe", "Destripe", "Correct short ping-to-ping changes in signal level."),
            ("apply_speckle_filter", "Speckle filter",
             "Average neighboring echoes along and across track. Nadir smoothing and signal repair have separate settings."),
            ("build_overviews", "Build overviews", "Build internal GeoTIFF pyramids for faster map display."),
        )):
            var = tk.BooleanVar(self, getattr(current, key))
            self.flags[key] = var
            check = ttk.Checkbutton(options, text=label, variable=var)
            check.grid(row=0, column=index, padx=(0, 8), sticky="w")
            tooltip(check, hint)
        actions = ttk.Frame(content)
        actions.grid(row=2, columnspan=2, sticky="e", pady=(20, 0))
        ttk.Button(actions, text="Cancel", command=self.destroy).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(actions, text="Apply", command=self.apply, style="Primary.TButton").grid(row=0, column=1)
        self.bind("<Escape>", lambda event: self.destroy())
        self.update_idletasks()
        host = parent.winfo_toplevel()
        x = host.winfo_rootx() + (host.winfo_width() - self.winfo_reqwidth()) // 2
        y = host.winfo_rooty() + (host.winfo_height() - self.winfo_reqheight()) // 2
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.deiconify()
        self.wait_visibility()
        self.grab_set()
        self.focus_set()

    @staticmethod
    def field(parent, row, label, variable, hint, choices=None, readonly=False):
        ttk.Label(parent, text=label).grid(row=row, sticky="w", pady=(8, 2))
        if choices is None:
            widget = ttk.Entry(parent, textvariable=variable, width=21)
        else:
            widget = ttk.Combobox(parent, textvariable=variable, width=19, values=choices,
                                  state="readonly" if readonly else "normal")
        widget.grid(row=row + 1, sticky="ew")
        tooltip(widget, hint)
        return widget

    def offsets(self):
        return (_number(self.forward.get(), "Forward offset", fallback="Auto"),
                _number(self.lateral.get(), "Starboard offset", fallback="Auto"))

    def match_profile(self, *_):
        try:
            offsets = self.offsets()
        except ValueError:
            offsets = None
        if self.profile.get() in self.profiles and self.profiles[self.profile.get()] == offsets:
            return
        self.profile.set(next((name for name, values in self.profiles.items() if values == offsets), ""))

    def load_profile(self, _event=None):
        name = self.profile.get()
        forward, starboard = self.profiles[name]
        self.forward.set(_display(forward))
        self.lateral.set(_display(starboard))
        self.profile.set(name)

    def save_profile(self):
        try:
            offsets = self.offsets()
        except ValueError as exc:
            messagebox.showerror("Invalid offsets", str(exc), parent=self)
            return
        name = simpledialog.askstring("Save boat profile", "Boat name", parent=self,
                                      initialvalue=self.profile.get())
        if not name or not name.strip():
            return
        name = name.strip()
        try:
            try:
                _store_profile(name, offsets)
            except sqlite3.IntegrityError:
                if not messagebox.askyesno("Update boat profile", f"Replace the saved offsets for {name}?",
                                           parent=self):
                    return
                _store_profile(name, offsets, overwrite=True)
            self.profiles = _read_profiles()
        except (sqlite3.Error, OSError) as exc:
            messagebox.showerror("Couldn’t save boat profile", str(exc), parent=self)
            return
        self.selector.configure(values=tuple(self.profiles))
        self.profile.set(name)
        self.match_profile()

    def apply(self):
        try:
            forward, starboard = self.offsets()
            self.result = replace(
                self.current, altitude_source=self.altitude.get().lower(),
                swath_limit_m=_number(self.swath.get(), "Swath limit", fallback="Full"),
                salinity_ppt=_number(self.salinity.get(), "Salinity"),
                port_channel_id=_number(self.port.get(), "Port channel ID", fallback="Auto", cast=int),
                starboard_channel_id=_number(self.starboard.get(), "Starboard channel ID", fallback="Auto", cast=int),
                offset_forward_m=forward, offset_starboard_m=starboard,
                **{key: var.get() for key, var in self.flags.items()},
            )
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self)
            return
        self.destroy()


def edit_advanced(parent, current: MosaicSettings):
    dialog = _AdvancedDialog(parent, current)
    parent.wait_window(dialog)
    return dialog.result
