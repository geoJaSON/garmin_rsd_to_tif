"""Pan and zoom a georeferenced mosaic in a desktop map window."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from pyproj import Geod, Transformer

from mosaic_map_raster import DEPTH_COLORS, read_raster_info, read_viewport
from mosaic_map_tiles import read_basemap
from mosaic_ui_widgets import ACCENT, CANVAS, INK, PAPER, tooltip


WORLD_EDGE = math.pi * 6378137
GEOD = Geod(ellps="WGS84")


def choose_geotiff(parent, directory=None):
    return filedialog.askopenfilename(
        parent=parent, title="Open GeoTIFF", initialdir=directory,
        filetypes=[("GeoTIFF", "*.tif *.tiff *.TIF *.TIFF"), ("All files", "*")],
    )


class MosaicMap(tk.Toplevel):
    def __init__(self, parent, path):
        info = read_raster_info(path)
        super().__init__(parent)
        self.geometry("980x680")
        self.minsize(480, 320)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.street = tk.BooleanVar(self, False)
        self.center = (0.0, 0.0)
        self.resolution = 1.0
        self.drag = None
        self.fitted = True
        self._timer = None
        self._cancel = Event()
        # A slow tile server should never delay drawing the local GeoTIFF.
        self._raster_pool = ThreadPoolExecutor(max_workers=1)
        self._tile_pool = ThreadPoolExecutor(max_workers=1)
        self._tasks = {}
        self._photos = {}
        self._messages = {}

        bar = ttk.Frame(self, padding=(12, 8))
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)
        ttk.Button(bar, text="Open GeoTIFF…", command=self.pick_file).grid(row=0, column=0)
        self.street_button = ttk.Checkbutton(bar, text="Street map", variable=self.street,
                                            command=self.schedule_render)
        self.street_button.grid(row=0, column=2, padx=(0, 12))
        tooltip(self.street_button, lambda: "Load OpenStreetMap tiles for the visible area over the internet."
                if self.info.street_compatible else "This survey is outside the street map’s coverage.")
        for column, (text, action, hint) in enumerate((
            ("−", lambda: self.zoom(0.5), "Zoom out (−)"),
            ("+", lambda: self.zoom(2), "Zoom in (+)"),
            ("Fit", self.fit, "Fit the whole mosaic (Home)"),
        ), 3):
            button = ttk.Button(bar, text=text, command=action)
            button.grid(row=0, column=column, padx=(4, 0))
            tooltip(button, hint)

        self.canvas = tk.Canvas(self, bg=CANVAS, highlightthickness=0, takefocus=True,
                                cursor="hand2")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.notice = ttk.Label(self.canvas, padding=(8, 4), wraplength=370)
        self.legend = ttk.Frame(self.canvas, padding=(5, 2))
        self.canvas.bind("<Configure>", self._resize)
        self.canvas.bind("<Motion>", lambda e: self._coordinates(e.x, e.y))
        self.canvas.bind("<Leave>", lambda _: self._coordinates())
        self.canvas.bind("<ButtonPress-1>", self._start_pan)
        self.canvas.bind("<B1-Motion>", self._pan)
        self.canvas.bind("<ButtonRelease-1>", self._end_pan)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", self._wheel)
        self.canvas.bind("<Button-5>", self._wheel)
        self.bind("<Key-plus>", lambda _: self.zoom(2))
        self.bind("<Key-equal>", lambda _: self.zoom(2))
        self.bind("<Key-minus>", lambda _: self.zoom(0.5))
        self.bind("<Home>", lambda _: self.fit())

        footer = ttk.Frame(self, padding=(12, 3))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)
        self.scale = tk.Canvas(footer, width=105, height=32, bg=PAPER, highlightthickness=0)
        self.scale.grid(row=0, column=0)
        self.coords = ttk.Label(footer, style="Muted.TLabel")
        self.coords.grid(row=0, column=1, sticky="w", padx=(8, 0))
        tooltip(self.coords, "Latitude and longitude at the pointer, or at the center of the map.")
        self.credit = ttk.Label(self.canvas, text="© OpenStreetMap contributors", cursor="hand2",
                                padding=(4, 1), foreground=ACCENT, takefocus=True)
        self.credit.bind("<Button-1>", self._attribution)
        self.credit.bind("<Return>", self._attribution)
        self._set_raster(path, info)
        self.canvas.focus_set()

    @staticmethod
    def _attribution(_event):
        webbrowser.open("https://www.openstreetmap.org/copyright")

    def pick_file(self):
        path = choose_geotiff(self, self.path.parent)
        if path:
            try:
                self.open_raster(path)
            except Exception as exc:
                messagebox.showerror("Open map", str(exc), parent=self)

    def open_raster(self, path):
        self._set_raster(path, read_raster_info(path))

    def _set_raster(self, path, info):
        self.path, self.info = Path(path), info
        for widget in self.legend.winfo_children():
            widget.destroy()
        if info.depth_range is not None:
            low, high = info.depth_range
            ttk.Label(self.legend, text="Depth (m)").pack(side="left", padx=(2, 6))
            low_text, high_text = f"{low:.2f}", f"{high:.2f}"
            if low != high and low_text == high_text:
                low_text, high_text = f"{low:.9g}", f"{high:.9g}"
            ttk.Label(self.legend, text=low_text).pack(side="left")
            width = 72 if high > low else 12
            ramp = tk.Canvas(self.legend, width=width, height=9, highlightthickness=0)
            ramp.pack(side="left", padx=4)
            for x in range(width):
                index = round(255 * x / (width - 1)) if high > low else 128
                color = "#%02x%02x%02x" % tuple(DEPTH_COLORS[index])
                ramp.create_line(x, 0, x, 9, fill=color)
            if high > low:
                ttk.Label(self.legend, text=high_text).pack(side="left", padx=(0, 2))
        elif info.legend:
            for label, color in info.legend:
                tk.Frame(self.legend, background=color, width=11, height=11).pack(side="left", padx=(4, 3))
                ttk.Label(self.legend, text=label).pack(side="left", padx=(0, 4))
        if info.legend or info.depth_range is not None:
            self.legend.place(x=6, rely=1, y=-6, anchor="sw")
        else:
            self.legend.place_forget()
        self.to_wgs84 = Transformer.from_crs(info.display_crs, "EPSG:4326", always_xy=True)
        self.street_button.state(["!disabled"] if info.street_compatible else ["disabled"])
        if not info.street_compatible:
            self.street.set(False)
        title = self.path.name
        if self.path.parent.name == "processed":
            title += " — " + self.path.parent.parent.name.removeprefix("garmin_output_")
        self.title(f"{title} — Garmin Mosaic Map")
        self.drag = None
        self.fit()

    def fit(self):
        self.fitted = True
        west, south, east, north = self.info.bounds
        self.center = ((west + east) / 2, (south + north) / 2)
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(w, h) <= 1:
            return  # the first Configure event supplies the actual viewport
        self.resolution = max((east - west) / w, (north - south) / h) * 1.08
        self.schedule_render()

    def _resize(self, _event):
        if self.fitted:
            self.fit()
        else:
            self.schedule_render()

    def bounds(self):
        half_w = self.canvas.winfo_width() * self.resolution / 2
        half_h = self.canvas.winfo_height() * self.resolution / 2
        x, y = self.center
        return x - half_w, y - half_h, x + half_w, y + half_h

    def _point(self, x, y):
        west, _, _, north = self.bounds()
        return west + x * self.resolution, north - y * self.resolution

    def zoom(self, factor, x=None, y=None):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if x is None or y is None:
            x, y = w / 2, h / 2
        anchor_x, anchor_y = self._point(x, y)
        minimum = min(self.info.pixel_size) / 4
        self.resolution = max(minimum, min(2 * WORLD_EDGE / max(w, h), self.resolution / factor))
        self.center = (anchor_x - (x - w / 2) * self.resolution,
                       anchor_y + (y - h / 2) * self.resolution)
        self.fitted = False
        self.schedule_render()
        self._coordinates(x, y)

    def _wheel(self, event):
        if event.num == 4 or event.delta > 0:
            self.zoom(1.5, event.x, event.y)
        elif event.num == 5 or event.delta < 0:
            self.zoom(1 / 1.5, event.x, event.y)
        return "break"

    def _start_pan(self, event):
        self.canvas.focus_set()
        self.drag = (event.x, event.y)
        self._pan_moved = False
        self.canvas.configure(cursor="fleur")

    def _pan(self, event):
        if not self.drag:
            return
        dx, dy = event.x - self.drag[0], event.y - self.drag[1]
        if dx or dy:
            if not self._pan_moved:
                self._cancel_render()
                self._pan_moved = True
            self.fitted = False
            x, y = self.center
            self.center = x - dx * self.resolution, y + dy * self.resolution
            self.canvas.move("geography", dx, dy)
            self.drag = (event.x, event.y)
            self._coordinates(event.x, event.y)

    def _end_pan(self, event):
        if not self.drag:
            return
        self._pan(event)
        self.drag = None
        self.canvas.configure(cursor="hand2")
        if self._pan_moved:
            self.schedule_render(clear=False)
            self._coordinates(event.x, event.y)

    def _coordinates(self, x=None, y=None):
        east, north = self.center if x is None else self._point(x, y)
        lon, lat = self.to_wgs84.transform(east, north)
        if not math.isfinite(lon + lat) or (self.info.street_compatible and abs(north) > WORLD_EDGE):
            self.coords.configure(text="")
            return
        self.coords.configure(text=f"{abs(lat):.5f}° {'N' if lat >= 0 else 'S'}    "
                                   f"{abs(lon):.5f}° {'E' if lon >= 0 else 'W'}")

    def _draw_scale(self):
        self.scale.delete("all")
        x, y = self.center
        if self.info.street_compatible and abs(y) > WORLD_EDGE:
            return
        lon, lat = self.to_wgs84.transform(x, y)
        lon2, lat2 = self.to_wgs84.transform(x + self.resolution, y)
        metres = GEOD.inv(lon, lat, lon2, lat2)[2]
        if not math.isfinite(metres) or metres <= 0:
            return
        maximum = metres * 96
        unit = 10 ** math.floor(math.log10(maximum))
        distance = max(step * unit for step in (1, 2, 5) if step * unit <= maximum)
        length = distance / metres
        label = f"{distance / 1000:g} km" if distance >= 1000 else f"{distance:g} m"
        self.scale.create_text(3, 0, text=label, anchor="nw", fill=INK, font="TkDefaultFont")
        self.scale.create_line(3, 21, 3, 26, 3 + length, 26, 3 + length, 21, fill=INK, width=2)

    def _cancel_render(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        self._cancel.set()
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()

    def schedule_render(self, clear=True):
        self._cancel_render()
        if clear:
            self.canvas.delete("geography")
            self._photos.clear()
        self._messages = {}
        self.notice.place_forget()
        if self.street.get():
            self.credit.place(relx=1, rely=1, x=-4, y=-4, anchor="se")
        else:
            self.credit.place_forget()
        self._coordinates()
        self._draw_scale()
        self._timer = self.after(70, self._render)

    def _render(self):
        self._timer = None
        bounds = self.bounds()
        size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        self._cancel = Event()
        self._render_started = monotonic()
        self._tasks["raster"] = self._raster_pool.submit(read_viewport, self.path, bounds, size, self.info)
        if self.street.get():
            self._tasks["streets"] = self._tile_pool.submit(read_basemap, bounds, size, self._cancel.is_set)
        self._poll()

    def _poll(self):
        self._timer = None
        for layer, task in list(self._tasks.items()):
            if not task.done():
                continue
            del self._tasks[layer]
            try:
                result = task.result()
                if layer == "streets":
                    data, self._messages[layer] = result
                    fmt = "PPM"
                else:
                    data, fmt = result, "png"
                photo = tk.PhotoImage(master=self, data=data, format=fmt)
                self.canvas.delete(layer)
                self._photos[layer] = photo
                self.canvas.create_image(0, 0, anchor="nw", image=photo, tags=("geography", layer))
                self.canvas.tag_lower("streets")
            except Exception as exc:
                name = "Street map" if layer == "streets" else "GeoTIFF"
                self._messages[layer] = f"{name} unavailable. {exc}"
        message = "\n".join(text for text in self._messages.values() if text)
        if not message and self._tasks and monotonic() - self._render_started > 0.35:
            message = "Loading mosaic…" if "raster" in self._tasks else "Loading street map…"
        if message:
            self.notice.configure(text=message)
            self.notice.place(x=8, y=8)
        else:
            self.notice.place_forget()
        if self._tasks:
            self._timer = self.after(50, self._poll)

    def destroy(self):
        self._cancel_render()
        self._raster_pool.shutdown(wait=False, cancel_futures=True)
        self._tile_pool.shutdown(wait=False, cancel_futures=True)
        super().destroy()
