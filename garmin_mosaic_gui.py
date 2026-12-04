"""Desktop interface for Garmin RSD mosaics. Run with python garmin_mosaic_gui.py."""

import os
import subprocess
import sys
import tkinter as tk
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from mosaic_job import MosaicSettings, OutputPlan, expand_inputs, plan_outputs
from mosaic_settings_ui import edit_advanced
from mosaic_ui_widgets import ACCENT, MUTED, PAPER, style_window, tooltip
from mosaic_worker import load_thumbnail, start_job


PRODUCT_OPTIONS = (
    ("write_side_rasters", "Individual side rasters", "Write one intensity raster for each usable side."),
    ("write_texture", "Texture raster", "Write a raster of local backscatter variation."),
    ("write_dem", "Bathymetric DEM", "Grid instrument-reported depths at 5 m spacing. Depths are in metres "
     "and increase downward. Areas without nearby soundings stay blank."),
    ("write_metadata_csv", "Metadata CSVs", "Write per-ping, channel, and recording metadata."),
)


@dataclass
class Recording:
    path: Path
    status: str = "Queued"
    error: str = ""
    plan: Optional[OutputPlan] = None
    settings: Optional[MosaicSettings] = None
    report: Optional[dict] = None


def product_warnings(report):
    return "\n".join(f"{label}: {report[key]}" for key, label in
                     (("metadata_warning", "Metadata CSVs"), ("dem_warning", "Bathymetric DEM"))
                     if report.get(key))


def file_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


class MosaicApp:
    def __init__(self, root, settings=None):
        self.root = root
        self.settings = settings if settings is not None else MosaicSettings()
        self.output_root = None
        self.records = {}
        self.pending = deque()
        self.worker = None
        self.running = None
        self.closing = False
        self.confirming_close = False
        self.photo = None
        self.preview_pool = ThreadPoolExecutor(max_workers=1)
        self.preview_task = None
        self.preview_timer = None
        self.show_mosaic = False
        self.map_window = None

        root.title("Garmin Mosaic")
        root.geometry("1040x740")
        root.minsize(820, 580)
        root.configure(background=PAPER)
        style_window(root)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        self.pixel_size = tk.StringVar(value=f"{self.settings.resolution_m * 100:g}")
        self.products = {name: tk.BooleanVar(value=getattr(self.settings, name))
                         for name, _, _ in PRODUCT_OPTIONS}
        self.destination = tk.StringVar(value="Beside each recording")
        self.base_path = tk.StringVar()
        self.settings_widgets = []
        self._header()
        ttk.Separator(root).grid(row=1, sticky="ew")
        work = ttk.Frame(root)
        work.grid(row=2, sticky="nsew")
        work.columnconfigure(0, weight=1)
        work.rowconfigure(0, weight=1)
        self.left = ttk.Frame(work, padding=(24, 20, 24, 18))
        self.left.grid(row=0, column=0, sticky="nsew")
        self.left.columnconfigure(0, weight=1)
        self.left.rowconfigure(1, weight=1)
        self._queue()
        self._output()
        ttk.Separator(work, orient="vertical").grid(row=0, column=1, sticky="ns")
        self._settings(work)
        for var in self.products.values():
            var.trace_add("write", lambda *_: self.refresh_preview())
        self._update_actions()
        self._selection_changed()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-o>", lambda _: self.pick_files())
        if sys.platform == "darwin":
            root.bind("<Command-o>", lambda _: self.pick_files())

    def _header(self):
        bar = ttk.Frame(self.root, padding=(24, 15))
        bar.grid(row=0, sticky="ew")
        bar.columnconfigure(2, weight=1)
        mark = tk.Canvas(bar, width=36, height=36, background=PAPER, highlightthickness=0)
        mark.grid(row=0, column=0, padx=(0, 11))
        mark.create_oval(1, 1, 35, 35, fill=ACCENT, outline="")
        for y in (9, 15, 21):
            mark.create_line(8, y, 18, y + 6, 28, y, width=1.7, fill=PAPER)
        ttk.Label(bar, text="Garmin Mosaic", style="Title.TLabel").grid(row=0, column=1)
        map_button = ttk.Button(bar, text="Open map", command=self.open_map)
        map_button.grid(row=0, column=3, padx=(0, 8))
        tooltip(map_button, "View the selected output on a map, or open a saved GeoTIFF.")
        self.run_button = ttk.Button(bar, text="Run batch", style="Primary.TButton", command=self.run)
        self.run_button.grid(row=0, column=4)
        tooltip(self.run_button, lambda: "Finish the current recording and leave the rest queued."
                if self.worker else "Process queued recordings in order.")

    def _queue(self):
        bar = ttk.Frame(self.left)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="Recordings", style="Heading.TLabel").grid(row=0, column=0)
        self.requeue_button = ttk.Button(bar, text="Requeue", command=self.requeue)
        self.requeue_button.grid(row=0, column=2, padx=(0, 5))
        self.remove_button = ttk.Button(bar, text="Remove", command=self.remove)
        self.remove_button.grid(row=0, column=3, padx=(0, 8))
        self.files_button = ttk.Button(bar, text="Add files", command=self.pick_files)
        self.files_button.grid(row=0, column=4, padx=(0, 5))
        self.folder_button = ttk.Button(bar, text="Add folder", command=self.pick_folder)
        self.folder_button.grid(row=0, column=5)
        tooltip(self.folder_button, "Add the RSD files directly inside a folder.")
        tooltip(self.remove_button, "Remove this recording from the queue.")
        tooltip(self.requeue_button, "Queue this recording again using the current settings.")
        box = ttk.Frame(self.left)
        box.grid(row=1, column=0, sticky="nsew")
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        self.queue = ttk.Treeview(box, columns=("file", "size", "status"), show="headings",
                                  height=5, selectmode="browse")
        for col, title, width, minimum, stretch in (("file", "Recording", 210, 80, True),
                                                    ("size", "Size", 76, 55, False),
                                                    ("status", "Status", 140, 110, False)):
            self.queue.heading(col, text=title, anchor="w")
            self.queue.column(col, width=width, minwidth=minimum, stretch=stretch, anchor="w")
        self.queue.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(box, command=self.queue.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.queue.configure(yscrollcommand=scroll.set)
        self.queue.tag_configure("failed", foreground="#9c352e")
        self.queue.tag_configure("finished", foreground=ACCENT)
        self.queue.bind("<<TreeviewSelect>>", self._selection_changed)
        self.queue.bind("<Delete>", lambda _: self.remove())
        tooltip(self.queue, self._queue_tip)
        self.empty = ttk.Label(box, text="No recordings", style="Empty.TLabel")
        self.empty.place(relx=.5, rely=.5, anchor="center")

    def _output(self):
        self.output = ttk.Frame(self.left)
        self.output.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        self.output.columnconfigure(0, weight=1)
        self.output.rowconfigure(4, weight=1)
        ttk.Separator(self.output).grid(row=0, column=0, sticky="ew", pady=(0, 14))
        bar = ttk.Frame(self.output)
        bar.grid(row=1, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)
        ttk.Label(bar, text="Output", style="Heading.TLabel").grid(row=0, column=0)
        self.view_button = ttk.Button(bar, command=self.switch_view)
        self.view_button.grid(row=0, column=2, padx=(0, 5))
        self.open_button = ttk.Button(bar, text="Open folder", command=self.open_folder)
        self.open_button.grid(row=0, column=3)
        self.path_entry = ttk.Entry(self.output, textvariable=self.base_path, state="readonly",
                                    style="Path.TEntry", takefocus=True)
        self.path_entry.grid(row=2, column=0, sticky="ew", pady=(5, 8))
        tooltip(self.path_entry, self.base_path.get)
        self.notice = ttk.Label(self.output, style="Error.TLabel", wraplength=510)
        self.notice.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        self.file_box = ttk.Frame(self.output)
        self.file_box.grid(row=4, column=0, sticky="nsew")
        self.file_box.columnconfigure(0, weight=1)
        self.file_box.rowconfigure(0, weight=1)
        self.files = ttk.Treeview(self.file_box, columns=("state",), show="tree", height=6,
                                  selectmode="browse")
        self.files.column("#0", width=180, minwidth=100)
        self.files.column("state", width=105, minwidth=85, stretch=False)
        self.files.tag_configure("existing", foreground="#875021")
        self.files.tag_configure("conditional", foreground=MUTED)
        self.files.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self.file_box, command=self.files.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.files.configure(yscrollcommand=scroll.set)
        self.picture_box = ttk.Frame(self.output)
        self.picture_box.grid(row=4, column=0, sticky="nsew")
        self.picture_box.columnconfigure(0, weight=1)
        self.picture_box.rowconfigure(0, weight=1)
        viewport = ttk.Frame(self.picture_box, height=160)
        viewport.grid(row=0, column=0, sticky="nsew")
        self.picture = ttk.Label(viewport, anchor="center")
        self.picture.place(relwidth=1, relheight=1)
        self.picture.bind("<Configure>", self._schedule_thumbnail)
        self.caption = ttk.Label(self.picture_box, style="Muted.TLabel")
        self.caption.grid(row=1, column=0, pady=(6, 0))
        self.picture_box.grid_remove()

    def _settings(self, work):
        pane = ttk.Frame(work, padding=(20, 20, 22, 16))
        pane.grid(row=0, column=2, sticky="nsew")
        pane.columnconfigure(0, weight=1)
        ttk.Label(pane, text="Settings", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(pane, text="Pixel size", style="Field.TLabel").grid(row=1, sticky="w", pady=(22, 6))
        units = ttk.Frame(pane)
        units.grid(row=2, sticky="w")
        pixel = ttk.Entry(units, textvariable=self.pixel_size, width=8)
        pixel.pack(side="left")
        ttk.Label(units, text="cm/pixel", style="Muted.TLabel").pack(side="left", padx=8)
        tooltip(pixel, "Ground distance represented by one sonar mosaic pixel. Smaller pixels produce larger mosaics.")
        self.settings_widgets.append(pixel)

        ttk.Label(pane, text="Products", style="Field.TLabel").grid(row=3, sticky="w", pady=(20, 5))
        for row, (key, title, tip) in enumerate(PRODUCT_OPTIONS, 4):
            control = ttk.Checkbutton(pane, text=title, variable=self.products[key])
            control.grid(row=row, sticky="w")
            self.settings_widgets.append(control)
            tooltip(control, tip)
        dest_row = 4 + len(PRODUCT_OPTIONS)
        ttk.Label(pane, text="Destination", style="Field.TLabel").grid(row=dest_row, sticky="w", pady=(20, 6))
        self.dest_label = ttk.Entry(pane, textvariable=self.destination, state="readonly", width=25)
        self.dest_label.grid(row=dest_row + 1, column=0, sticky="ew")
        tooltip(self.dest_label, self.destination.get)
        actions = ttk.Frame(pane)
        actions.grid(row=dest_row + 2, sticky="w", pady=(6, 0))
        browse = ttk.Button(actions, text="Browse…", command=self.pick_destination)
        browse.pack(side="left")
        self.reset_dest = ttk.Button(actions, text="Reset", command=lambda: self.set_destination(None))
        self.settings_widgets.extend((browse, self.reset_dest))
        tooltip(self.reset_dest, "Write beside each input recording.")
        ttk.Separator(pane).grid(row=dest_row + 3, sticky="ew", pady=(22, 14))
        advanced = ttk.Button(pane, text="Advanced settings…", command=self.advanced)
        advanced.grid(row=dest_row + 4, sticky="w")
        self.settings_widgets.append(advanced)

    def _selected(self):
        selection = self.queue.selection()
        return self.records.get(selection[0]) if selection else None

    def _queue_tip(self):
        y = self.queue.winfo_pointery() - self.queue.winfo_rooty()
        item = self.records.get(self.queue.identify_row(y))
        return (f"{item.path}\n{item.error or item.status}") if item else ""

    def pick_files(self):
        if not self.worker:
            paths = filedialog.askopenfilenames(parent=self.root, title="Add recordings",
                                                filetypes=[("Garmin RSD", "*.rsd *.RSD"), ("All files", "*")])
            self.add_inputs(paths)

    def pick_folder(self):
        if not self.worker:
            path = filedialog.askdirectory(parent=self.root, title="Add recording folder")
            if path:
                self.add_inputs([path])

    def add_inputs(self, paths):
        if not paths or self.worker:
            return
        selected = None
        found = False
        try:
            for path in expand_inputs(paths):
                path = Path(path).resolve()
                if path.suffix.lower() != ".rsd" or not path.is_file():
                    continue
                found = True
                key = os.path.normcase(str(path))
                if key not in self.records:
                    size = file_size(path.stat().st_size)
                    self.records[key] = Recording(path)
                    self.queue.insert("", "end", iid=key, values=(path.name, size, "Queued"))
                if selected is None:
                    selected = key
        except OSError as exc:
            messagebox.showerror("Add recordings", str(exc), parent=self.root)
        else:
            if not found:
                messagebox.showinfo("Add recordings", "No RSD files found.", parent=self.root)
        if selected:
            self.queue.selection_set(selected)
            self.queue.see(selected)
        self._update_actions()
        self._selection_changed()

    def remove(self):
        item = self._selected()
        if self.worker or not item:
            return
        key = self.queue.selection()[0]
        neighbor = self.queue.next(key) or self.queue.prev(key)
        self.queue.delete(key)
        del self.records[key]
        if neighbor:
            self.queue.selection_set(neighbor)
        self._update_actions()
        self._selection_changed()

    def requeue(self):
        item = self._selected()
        if self.worker or not item or item.status not in ("Failed", "Finished", "Finished with warnings"):
            return
        item.status, item.error, item.plan, item.settings, item.report = "Queued", "", None, None, None
        key = self.queue.selection()[0]
        self._status(key, "Queued")
        self._update_actions()
        self._selection_changed()

    def pick_destination(self):
        path = filedialog.askdirectory(parent=self.root, title="Choose output destination",
                                       initialdir=str(self.output_root or Path.home()))
        if path:
            self.set_destination(Path(path))

    def set_destination(self, path):
        self.output_root = path
        self.destination.set(str(path) if path else "Beside each recording")
        self.dest_label.xview_moveto(1 if path else 0)
        if path:
            self.reset_dest.pack(side="left", padx=(5, 0))
        else:
            self.reset_dest.pack_forget()
        self.refresh_preview()

    def advanced(self):
        updated = edit_advanced(self.root, self.settings)
        if updated is not None:
            self.settings = updated
            self.refresh_preview()

    def _options(self):
        try:
            size = float(self.pixel_size.get())
        except ValueError:
            raise ValueError("Enter a positive pixel size in cm/pixel.") from None
        return replace(self.settings, resolution_m=size / 100,
                       **{name: var.get() for name, var in self.products.items()})

    def _status(self, key, value, tag=None):
        self.records[key].status = value
        self.queue.set(key, "status", value)
        self.queue.item(key, tags=(tag,) if tag else ())

    def _update_actions(self):
        busy = self.worker is not None
        queued = any(item.status == "Queued" for item in self.records.values())
        caption = "Run batch"
        if busy:
            caption = "Stop after file" if self.pending else "Processing…"
        self.run_button.configure(text=caption)
        enabled = bool(self.pending) if busy else queued
        self.run_button.state(["!disabled"] if enabled else ["disabled"])
        for widget in (*self.settings_widgets, self.files_button, self.folder_button):
            widget.state(["disabled"] if busy else ["!disabled"])
        selected = self._selected()
        self.remove_button.grid_remove()
        self.requeue_button.grid_remove()
        if selected and not busy:
            self.remove_button.grid()
            if selected.plan:
                self.requeue_button.grid()
        if self.records:
            self.empty.place_forget()
        else:
            self.empty.place(relx=.5, rely=.5, anchor="center")

    def _selection_changed(self, _event=None):
        item = self._selected()
        self.show_mosaic = bool(item and item.report)
        self._update_actions()
        self.refresh_preview()

    def switch_view(self):
        self.show_mosaic = not self.show_mosaic
        self.refresh_preview()

    def _clear_picture(self):
        if self.preview_timer:
            self.root.after_cancel(self.preview_timer)
            self.preview_timer = None
        if self.preview_task:
            self.preview_task.cancel()
            self.preview_task = None
        self.picture.configure(image="", text="")
        self.photo = None

    def refresh_preview(self):
        self._clear_picture()
        item = self._selected()
        if not item:
            self.output.grid_remove()
            self.left.rowconfigure(2, weight=0)
            return
        self.output.grid()
        self.left.rowconfigure(2, weight=2)
        plan = item.plan or plan_outputs(item.path, self.output_root)
        self.base_path.set(str(plan.base_dir))
        self.path_entry.xview_moveto(1)
        self.open_button.state(["!disabled"] if plan.base_dir.is_dir() else ["disabled"])
        notice = item.error or product_warnings(item.report or {})
        if notice:
            self.notice.configure(text=notice)
            self.notice.grid()
        else:
            self.notice.grid_remove()
        if item.report:
            self.view_button.configure(text="View files" if self.show_mosaic else "View mosaic")
            self.view_button.grid()
        else:
            self.view_button.grid_remove()
        if item.report and self.show_mosaic:
            self.file_box.grid_remove()
            self.picture_box.grid()
            self._display_thumbnail(item)
            return
        self.picture_box.grid_remove()
        self.file_box.grid()
        self.files.delete(*self.files.get_children())
        actual = item.report is not None
        if actual:
            paths = [Path(path) for path in item.report["outputs"].values()]
            paths.extend(Path(path) for path in item.report.get("metadata_files", []))
            paths.append(plan.report_path)
        else:
            # A pixel-size edit does not change the names of the planned files.
            settings = item.settings or replace(self.settings,
                **{name: var.get() for name, var in self.products.items()})
            paths = plan.expected_files(settings)
        for path in paths:
            directory = path.parent.name
            if not self.files.exists(directory):
                self.files.insert("", "end", iid=directory, text=directory + "/", open=directory == "processed")
            label, tag = "", ""
            if not actual:
                if path.exists() or path.is_symlink():
                    label, tag = "Exists", "existing"
                elif path == plan.dem_path or path.name.startswith(("port_", "star_", "B002_", "B003_")):
                    label, tag = "If available", "conditional"
            self.files.insert(directory, "end", text=path.name, values=(label,), tags=(tag,) if tag else ())

    def _display_thumbnail(self, item):
        report = item.report
        self.picture.configure(text="Loading preview…")
        summary = [f"{report['resolution_m'] * 100:g} cm/pixel",
                   f"{report['grid_width']:,} × {report['grid_height']:,} px"]
        offset = report.get("transducer_offset", {})
        if offset.get("forward_source") == offset.get("starboard_source") == "zero fallback":
            summary.append("Auto alignment unavailable")
        elif "forward_m" in offset and "starboard_m" in offset:
            summary.append(f"Applied {offset['forward_m']:+g} m forward / {offset['starboard_m']:+g} m starboard")
        self.caption.configure(text="   ·   ".join(summary))
        self._schedule_thumbnail()

    def _schedule_thumbnail(self, _event=None):
        item = self._selected()
        if not self.show_mosaic or not item or not item.report:
            return
        if self.preview_timer:
            self.root.after_cancel(self.preview_timer)
        if self.preview_task:
            self.preview_task.cancel()
        self.preview_timer = self.root.after(100, self._read_thumbnail)

    def _read_thumbnail(self):
        self.preview_timer = None
        raster = self._selected().report["outputs"]["intensity"]
        size = (max(1, self.picture.winfo_width()), max(1, self.picture.winfo_height()))
        self.preview_task = self.preview_pool.submit(load_thumbnail, raster, size)
        self._check_picture()

    def _check_picture(self):
        self.preview_timer = None
        if not self.preview_task.done():
            self.preview_timer = self.root.after(80, self._check_picture)
            return
        try:
            self.photo = tk.PhotoImage(data=self.preview_task.result(), format="PPM")
            self.picture.configure(image=self.photo, text="")
        except Exception as exc:
            self.picture.configure(text=f"Preview unavailable: {exc}", wraplength=400)
        self.preview_task = None

    def open_folder(self):
        item = self._selected()
        if not item:
            return
        path = (item.plan or plan_outputs(item.path, self.output_root)).base_dir
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("Open folder", str(exc), parent=self.root)

    def open_map(self, path=None):
        from mosaic_map import MosaicMap, choose_geotiff

        item = self._selected()
        if path is None:
            directory = None
            if item:
                plan = item.plan or plan_outputs(item.path, self.output_root)
                directory = plan.processed_dir if plan.processed_dir.is_dir() else item.path.parent
                candidate = plan.intensity_path
                selection = self.files.selection()
                if not self.show_mosaic and selection:
                    filename = self.files.item(selection[0], "text")
                    if Path(filename).suffix.lower() in (".tif", ".tiff"):
                        candidate = plan.processed_dir / filename
                if candidate.is_file():
                    path = candidate
            if path is None:
                path = choose_geotiff(self.root, directory)
        if not path:
            return
        try:
            if self.map_window is None or not self.map_window.winfo_exists():
                self.map_window = MosaicMap(self.root, path)
            else:
                self.map_window.open_raster(path)
                self.map_window.deiconify()
                self.map_window.lift()
        except Exception as exc:
            messagebox.showerror("Open map", str(exc), parent=self.root)

    def run(self):
        if self.worker:
            self.pending.clear()
            self._update_actions()
            return
        keys = [key for key, item in self.records.items() if item.status == "Queued"]
        if not keys:
            return
        try:
            settings = self._options()
        except ValueError as exc:
            messagebox.showerror("Settings", str(exc), parent=self.root)
            return
        destinations = {}
        existing = []
        for key, item in self.records.items():
            plan = item.plan or plan_outputs(item.path, self.output_root)
            dest = plan.base_dir.resolve()
            if dest in destinations and (item.status == "Queued" or destinations[dest].status == "Queued"):
                other = destinations[dest]
                messagebox.showerror("Output conflict", f"{other.path}\n{item.path}\n\n"
                                     f"Both recordings write to {dest}. Choose separate destinations "
                                     "or remove one recording.", parent=self.root)
                return
            destinations[dest] = item
            if item.status == "Queued":
                existing.extend(path for path in plan.expected_files(settings)
                                if path.exists() or path.is_symlink())
        if existing:
            count = len(existing)
            prompt = f"Replace up to {count} existing output file{'s' if count != 1 else ''}?"
            if not messagebox.askyesno("Existing outputs", prompt, detail=str(existing[0]),
                                       default="no", parent=self.root):
                return
        self.settings = settings
        self.pending = deque(keys)
        self._next_job()

    def _next_job(self):
        if not self.pending:
            self.worker = self.running = None
            self._update_actions()
            if self.closing:
                self.close()
            return
        key = self.pending.popleft()
        self.running = key
        item = self.records[key]
        item.settings = self.settings
        item.plan = plan_outputs(item.path, self.output_root)
        try:
            self.worker = start_job(item.path, item.settings, self.output_root)
        except Exception as exc:
            self._finish({"type": "error", "message": str(exc)})
            return
        self._status(key, "Starting")
        self._update_actions()
        self.root.after(100, self._poll)

    def _poll(self):
        for event in self.worker.poll_events():
            if event["type"] == "stage":
                self._status(self.running, event["stage"])
            elif event["type"] in ("done", "error"):
                self._finish(event)
                return
        self.root.after(120, self._poll)

    def _finish(self, event):
        item = self.records[self.running]
        if event["type"] == "done":
            item.report = event["report"]
            status = "Finished with warnings" if product_warnings(item.report) else "Finished"
            self._status(self.running, status, "finished")
        else:
            item.error = event["message"]
            self._status(self.running, "Failed", "failed")
        if self._selected() is item:
            self.show_mosaic = item.report is not None
            self.refresh_preview()
        self.worker = self.running = None
        if not self.confirming_close:
            self._next_job()

    def close(self):
        if self.confirming_close:
            return
        if self.worker:
            if self.closing:
                return
            self.confirming_close = True
            try:
                self.closing = messagebox.askyesno("Processing recording",
                    "Close after the current recording finishes?", parent=self.root)
            finally:
                self.confirming_close = False
            if self.closing:
                self.pending.clear()
            if self.worker:
                self._update_actions()
            else:
                self._next_job()
            return
        self.show_mosaic = False
        self._clear_picture()
        self.preview_pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    root.withdraw()
    paths = sys.argv[1:]
    if len(paths) == 1 and Path(paths[0]).suffix.lower() in (".tif", ".tiff"):
        try:
            from mosaic_map import MosaicMap
            style_window(root)
            root.wait_window(MosaicMap(root, paths[0]))
        except Exception as exc:
            messagebox.showerror("Open map", str(exc), parent=root)
        finally:
            root.destroy()
        return
    try:
        from garmin_mosaic import configured_settings
        settings = configured_settings()
    except (ImportError, ValueError) as exc:
        messagebox.showerror("Garmin Mosaic", str(exc), parent=root)
        root.destroy()
        return
    app = MosaicApp(root, settings)
    root.deiconify()
    if paths:
        root.after_idle(lambda: app.add_inputs(paths))
    root.mainloop()


if __name__ == "__main__":
    main()
