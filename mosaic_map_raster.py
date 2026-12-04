"""Georeferenced mosaic layers in Web Mercator or the recording's native UTM zone."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from operator import index

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds


DISPLAY_CRS = "EPSG:3857"
_MERCATOR_LIMIT = math.pi * 6378137.0
_MERCATOR_LATITUDE = math.degrees(math.atan(math.sinh(math.pi)))
_DEPTH_STOPS = np.array([(208, 241, 211), (105, 195, 183), (42, 132, 161), (29, 78, 118), (20, 42, 74)])
DEPTH_COLORS = np.column_stack([
    np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_DEPTH_STOPS)), channel)
    for channel in _DEPTH_STOPS.T
]).round().astype(np.uint8)


@dataclass(frozen=True)
class RasterInfo:
    bounds: tuple[float, float, float, float]  # west, south, east, north
    pixel_size: tuple[float, float]            # display CRS units
    crs: str                                   # source CRS
    width: int                                 # source dimensions
    height: int
    street_compatible: bool = True
    legend: tuple[tuple[str, str], ...] = ()   # (class label, RGB hex) entries
    depth_range: tuple[float, float] | None = None   # full-layer range in metres, positive down

    @property
    def display_crs(self):
        return DISPLAY_CRS if self.street_compatible else self.crs


def _valid_bounds(bounds):
    west, south, east, north = bounds
    return all(math.isfinite(v) for v in bounds) and east > west and north > south


def _depth_range(src):
    tags = src.tags(1)
    try:
        low, high = float(tags["STATISTICS_MINIMUM"]), float(tags["STATISTICS_MAXIMUM"])
        if math.isfinite(low) and math.isfinite(high) and low <= high:
            return low, high
    except (KeyError, TypeError, ValueError):
        pass
    # Older depth exports carry no statistics. Read the native blocks once
    # so sparse coverage and overview averaging cannot change the scale.
    low, high = math.inf, -math.inf
    for _, window in src.block_windows(1):
        values = src.read(1, window=window, masked=True).compressed()
        values = values[np.isfinite(values)]
        if values.size:
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
    if low > high:
        raise ValueError("The depth GeoTIFF contains no valid soundings.")
    return low, high


def _raster_info(src):
    depth = (src.count == 1 and src.dtypes[0] == "float32" and src.units[0] == "m"
             and src.tags().get("POSITIVE", "").strip().lower() == "down")
    if src.count != 1 or (src.dtypes[0] != "uint8" and not depth):
        raise ValueError("Choose an 8-bit mosaic or a single-band instrument-depth GeoTIFF in metres.")
    if src.crs is None:
        raise ValueError("The raster has no coordinate reference system.")
    if not _valid_bounds(src.bounds):
        raise ValueError("The raster has invalid map bounds.")

    geographic = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    west, south, east, north = geographic
    if not all(math.isfinite(v) for v in geographic) or not -90 <= south < north <= 90:
        raise ValueError("The raster has invalid geographic bounds.")
    crosses_dateline = west > east or west < -180.0000001 or east > 180.0000001
    polar = max(abs(south), abs(north)) > _MERCATOR_LATITUDE + 1e-9
    street_compatible = not (crosses_dateline or polar)
    if street_compatible:
        bounds = transform_bounds(src.crs, DISPLAY_CRS, *src.bounds)
        if not _valid_bounds(bounds):
            raise ValueError("The raster has no usable Web Mercator extent.")
        if min(bounds) < -_MERCATOR_LIMIT - 0.01 or max(bounds) > _MERCATOR_LIMIT + 0.01:
            raise ValueError("The raster extends beyond the Web Mercator map.")
        transform, _, _ = calculate_default_transform(
            src.crs, DISPLAY_CRS, src.width, src.height, *src.bounds)
        pixel_size = (transform.a, -transform.e)
    else:
        # Garmin mosaics use WGS 84 / UTM (zones 1–60 in either hemisphere).
        epsg = src.crs.to_epsg()
        if epsg is None or not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
            raise ValueError("The raster extends beyond the street map and has no native UTM zone.")
        bounds = src.bounds
        pixel_size = src.res
    if not all(math.isfinite(value) and value > 0 for value in pixel_size):
        raise ValueError("The raster has an invalid pixel size.")
    legend = ()
    labels = src.tags().get("CLASS_LABELS")
    if labels and src.colorinterp[0] == ColorInterp.palette:
        palette = src.colormap(1)
        try:
            entries = json.loads(labels)
        except ValueError:
            entries = {}
        if isinstance(entries, dict):
            legend = tuple((entries[str(i)], "#%02x%02x%02x" % color[:3])
                           for i, color in sorted(palette.items())
                           if i != src.nodata and isinstance(entries.get(str(i)), str))
    return RasterInfo(tuple(bounds), pixel_size, src.crs.to_string(), src.width, src.height,
                      street_compatible, legend, _depth_range(src) if depth else None)


def read_raster_info(path):
    """Read map geometry and layer-wide display information."""
    with rasterio.open(path) as src:
        return _raster_info(src)


def read_viewport(path, bounds, size, info=None):
    """Render a georeferenced intensity, category or depth layer to a transparent PNG."""
    width, height = (index(value) for value in size)
    if width <= 0 or height <= 0 or not _valid_bounds(bounds):
        raise ValueError("The map viewport must have positive dimensions and finite bounds.")
    west, south, east, north = bounds
    transform = from_bounds(west, south, east, north, width, height)

    with ExitStack() as files:
        src = files.enter_context(rasterio.open(path))
        if info is None:
            info = _raster_info(src)
        palette = src.colormap(1) if src.colorinterp[0] == ColorInterp.palette else None
        left, bottom, right, top = info.bounds
        if west >= right or east <= left or south >= top or north <= bottom:
            bands = np.zeros((2, height, width), dtype="uint8")
        else:
            # Use the best native overview that still supplies a sample per
            # screen pixel. GDAL warps just this view in bounded chunks.
            ratio = min(transform.a / info.pixel_size[0], -transform.e / info.pixel_size[1])
            levels = src.overviews(1)
            level = next((i for i in reversed(range(len(levels))) if levels[i] <= ratio), None)
            if level is not None:
                src = files.enter_context(rasterio.open(path, overview_level=level))
            with WarpedVRT(src, crs=info.display_crs, transform=transform,
                           width=width, height=height, add_alpha=True,
                           resampling=Resampling.nearest, warp_mem_limit=32) as view:
                bands = view.read((1, 2))
        if info.depth_range is not None:
            values, alpha = bands
            valid = (alpha > 0) & np.isfinite(values)
            low, high = info.depth_range
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
            if high == low:
                pixels[valid, :3] = DEPTH_COLORS[128]
            else:
                scaled = (values[valid].astype(np.float64) - low) / (high - low)
                indices = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
                pixels[valid, :3] = DEPTH_COLORS[indices]
            pixels[valid, 3] = 255
            bands = np.moveaxis(pixels, -1, 0)
        elif palette:
            colors = np.zeros((256, 4), dtype="uint8")
            for index_value, rgba in palette.items():
                colors[index_value] = rgba
            pixels = colors[bands[0]]
            pixels[:, :, 3] = np.minimum(pixels[:, :, 3], bands[1])
            bands = np.moveaxis(pixels, -1, 0)

    with MemoryFile(ext=".png") as image:
        with image.open(driver="PNG", width=width, height=height, count=bands.shape[0], dtype="uint8",
                        transform=transform, zlevel=1) as png:
            png.write(bands)
        return image.read()
