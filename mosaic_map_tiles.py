"""Render the visible OpenStreetMap tiles for a Web Mercator viewport."""

from concurrent.futures import CancelledError
from contextlib import closing
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import warnings


WORLD = 2 * math.pi * 6378137
TILE_SIZE = 256
MAX_ZOOM = 19
WEEK = 7 * 24 * 3600
TILE_URL = "https://tile.openstreetmap.org/{key}.png"
AGENT = "GarminRSDMosaic/1.0 (+https://github.com/geoJaSON/garmin_rsd_to_tif)"
BACKGROUND = (233, 236, 234)


def _cache_path():
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "Garmin Mosaic" / "openstreetmap.sqlite3"


def _expiry(headers, now):
    control = headers.get("Cache-Control", "").lower()
    if "no-cache" in control:
        return now
    max_age = re.search(r"(?:^|,)\s*max-age\s*=\s*\"?(\d+)", control)
    if max_age:
        age = headers.get("Age", "0")
        return now + max(0, int(max_age[1]) - (int(age) if age.isdigit() else 0))
    if headers.get("Expires"):
        try:
            return parsedate_to_datetime(headers["Expires"]).timestamp()
        except (ValueError, TypeError, OverflowError):
            pass
    return now + WEEK


def _tile(db, key, online):
    """Return PNG data and an optional network error. Stale tiles survive outages."""
    now = time.time()
    cached = db.execute("SELECT png, expires, etag, modified FROM tiles WHERE key = ?", (key,)).fetchone()
    if not online or (cached and cached[1] > now):
        return (cached[0] if cached else None), ""
    headers = {"User-Agent": AGENT}
    if cached and cached[2]:
        headers["If-None-Match"] = cached[2]
    if cached and cached[3]:
        headers["If-Modified-Since"] = cached[3]
    request = Request(TILE_URL.format(key=key), headers=headers)
    try:
        with urlopen(request, timeout=4) as response:
            metadata = response.headers
            png = response.read(1024 * 1024 + 1)
        etag, modified = metadata.get("ETag"), metadata.get("Last-Modified")
        if (len(png) > 1024 * 1024 or png[:8] != b"\x89PNG\r\n\x1a\n" or
                png[12:24] != b"IHDR\x00\x00\x01\x00\x00\x00\x01\x00"):
            raise ValueError("Unexpected map tile format")
    except HTTPError as exc:
        with exc:
            if exc.code != 304 or not cached:
                return (cached[0] if cached else None), f"HTTP {exc.code}"
            metadata, png = exc.headers, cached[0]
            etag = metadata.get("ETag", cached[2])
            modified = metadata.get("Last-Modified", cached[3])
    except (HTTPException, OSError, ValueError) as exc:
        return (cached[0] if cached else None), str(exc)
    with db:
        if "no-store" in metadata.get("Cache-Control", "").lower():
            db.execute("DELETE FROM tiles WHERE key = ?", (key,))
        else:
            db.execute("INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?, ?)",
                       (key, png, _expiry(metadata, now), etag, modified))
    return png, ""


def _decode(png):
    import numpy as np
    from rasterio.enums import ColorInterp
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile(png) as memory, memory.open() as tile:
            if tile.colorinterp[0] == ColorInterp.palette:
                palette = np.zeros((256, 3), dtype="uint8")
                for index, rgba in tile.colormap(1).items():
                    if index < 256:
                        palette[index] = rgba[:3]
                return palette[tile.read(1)]
            if tile.count >= 3:
                return tile.read((1, 2, 3)).transpose(1, 2, 0)
            return np.repeat(tile.read(1)[:, :, None], 3, axis=2)


def _axis_tiles(start, span, length, tile_count, wrap):
    """Map each screen pixel centre to its source tile and pixel within that tile."""
    import numpy as np

    world_pixels = (start + (np.arange(length) + 0.5) * (span / length)) * (TILE_SIZE * tile_count / WORLD)
    # Avoid choosing the preceding tile when a projected point lies on a pixel edge.
    tolerance = 4 * np.finfo(float).eps * (TILE_SIZE * tile_count)
    ids, offsets = np.divmod(np.floor(world_pixels + tolerance).astype("int64"), TILE_SIZE)
    boundaries = [0, *np.flatnonzero(np.diff(ids)) + 1, length]
    groups = []
    for left, right in zip(boundaries, boundaries[1:]):
        index = int(ids[left])
        if wrap or 0 <= index < tile_count:
            groups.append((index % tile_count, slice(left, right), offsets[left:right]))
    return groups


def read_basemap(bounds, size, cancelled=lambda: False):
    """Return (binary PPM, status) for west/south/east/north bounds in EPSG:3857."""
    import numpy as np
    from rasterio.errors import RasterioIOError

    if cancelled():
        raise CancelledError()
    west, south, east, north = bounds
    width, height = size
    if (width < 1 or height < 1 or not all(math.isfinite(v) for v in bounds)
            or east <= west or north <= south):
        raise ValueError("Invalid map viewport")
    resolution = max((east - west) / width, (north - south) / height)
    zoom = max(0, min(MAX_ZOOM, round(math.log2(WORLD / (TILE_SIZE * resolution)))))
    while True:
        count = 1 << zoom
        columns = _axis_tiles(west + WORLD / 2, east - west, width, count, wrap=True)
        rows = _axis_tiles(WORLD / 2 - north, north - south, height, count, wrap=False)
        if len(columns) * len(rows) <= 64 or zoom == 0:
            break
        zoom -= 1
    canvas = np.full((height, width, 3), BACKGROUND, dtype="uint8")
    status = ""
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=2)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS tiles (key TEXT PRIMARY KEY, png BLOB, "
                       "expires REAL, etag TEXT, modified TEXT)")
            for y, yslice, tile_y in rows:
                for x, xslice, tile_x in columns:
                    if cancelled():
                        raise CancelledError()
                    key = f"{zoom}/{x}/{y}"
                    png, error = _tile(db, key, online=not status)
                    if error:
                        status = f"OpenStreetMap unavailable ({error})."
                    if png is None:
                        continue
                    try:
                        tile = _decode(png)
                    except RasterioIOError:
                        with db:
                            db.execute("DELETE FROM tiles WHERE key = ?", (key,))
                        status = "An OpenStreetMap tile could not be read."
                        continue
                    canvas[yslice, xslice] = tile[tile_y[:, None], tile_x[None, :]]
    except (OSError, sqlite3.Error) as exc:
        status = f"Map cache unavailable ({exc})."
    if cancelled():
        raise CancelledError()
    return f"P6\n{width} {height}\n255\n".encode("ascii") + canvas.tobytes(), status
