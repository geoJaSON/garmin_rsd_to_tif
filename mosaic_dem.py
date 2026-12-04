"""Make a 5 m positive-down depth surface from projected instrument soundings."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.spatial import cKDTree, Delaunay, QhullError


CELL_M = 5.0
MAX_EDGE_M = 40.0
MAX_NEAREST_M = 20.0
TILE = 256
NODATA = -9999.0


def _sounding_cells(eastings, northings, depths_m):
    e, n, z = (np.asarray(v, dtype=np.float64) for v in (eastings, northings, depths_m))
    if e.ndim != 1 or e.shape != n.shape or e.shape != z.shape:
        raise ValueError("Sounding coordinates and depths must be matching one-dimensional arrays")
    keep = np.isfinite(e) & np.isfinite(n) & np.isfinite(z) & (z > 0) & (z <= np.finfo(np.float32).max)
    if not keep.any():
        raise ValueError("No finite positions with positive instrument depths")
    e, n, z = e[keep], n[keep], z[keep]
    west = CELL_M * np.floor(e.min() / CELL_M)
    north = CELL_M * np.ceil(n.max() / CELL_M)
    x, y = e - west, n - north
    soundings = pd.DataFrame({
        "row": np.floor(-y / CELL_M).astype(np.int64),
        "col": np.floor(x / CELL_M).astype(np.int64),
        "x": x, "y": y, "depth": z,
    })
    cells = soundings.groupby(["row", "col"], as_index=False).median()
    return cells, len(soundings), from_origin(west, north, CELL_M, CELL_M)


def _supported_triangles(xy):
    if len(xy) < 3:
        return None
    try:
        triangulation = Delaunay(xy)
    except QhullError:
        # A single straight line can still contribute all of its measured cells.
        return None
    vertices = xy[triangulation.simplices]
    lengths = np.linalg.norm(vertices - np.roll(vertices, 1, axis=1), axis=2)
    supported = (lengths.max(axis=1) <= MAX_EDGE_M) & np.isfinite(triangulation.transform).all(axis=(1, 2))
    if not supported.any():
        return None
    return triangulation, supported, cKDTree(xy)


def _interpolate_tile(surface, row, col, triangles, depths):
    tri, supported, tree = triangles
    rr, cc = np.indices(surface.shape)
    xy = np.column_stack(((cc.ravel() + col + .5) * CELL_M, -(rr.ravel() + row + .5) * CELL_M))
    near = np.flatnonzero(tree.query(xy)[0] <= MAX_NEAREST_M)
    simplex = tri.find_simplex(xy[near])
    keep = (simplex >= 0) & supported[simplex]
    dest, simplex = near[keep], simplex[keep]
    transforms = tri.transform[simplex]
    first_two = np.einsum("nij,nj->ni", transforms[:, :2], xy[dest] - transforms[:, 2])
    weights = np.column_stack((first_two, 1.0 - first_two.sum(axis=1)))
    surface.flat[dest] = np.einsum("ij,ij->i", weights, depths[tri.simplices[simplex]])


def _write_tiles(dst, cells):
    rows, cols = cells.row.to_numpy(), cells.col.to_numpy()
    depths = cells.depth.to_numpy()
    triangles = _supported_triangles(cells[["x", "y"]].to_numpy())
    n_tile_cols = (dst.width + TILE - 1) // TILE
    measured = cells.groupby((rows // TILE) * n_tile_cols + cols // TILE).indices
    tiles = set(measured)
    if triangles is not None:
        # Every eligible cell is within four rows and columns of a sounding cell.
        # Visit only touched tiles, even when the recording spans separated surveys.
        reach = int(np.ceil(MAX_NEAREST_M / CELL_M))
        for dr in (-reach, reach):
            for dc in (-reach, reach):
                tr = np.clip(rows + dr, 0, dst.height - 1) // TILE
                tc = np.clip(cols + dc, 0, dst.width - 1) // TILE
                tiles.update(np.unique(tr * n_tile_cols + tc))

    interpolated = 0
    for tile in sorted(tiles):
        tile_row, tile_col = divmod(int(tile), n_tile_cols)
        row, col = tile_row * TILE, tile_col * TILE
        h, w = min(TILE, dst.height - row), min(TILE, dst.width - col)
        surface = np.full((h, w), NODATA, dtype=np.float32)
        if triangles is not None:
            _interpolate_tile(surface, row, col, triangles, depths)
        idx = measured.get(tile, [])
        surface[rows[idx] - row, cols[idx] - col] = depths[idx]
        count = np.count_nonzero(surface != NODATA)
        if count:
            dst.write(surface, 1, window=Window(col, row, w, h))
            interpolated += count - len(idx)
    return int(interpolated)


def write_depth_dem(path, eastings, northings, depths_m, crs, *, source_channel, source_beam,
                    survey, build_overviews=True, offset_forward_m=0.0, offset_starboard_m=0.0):
    """Write positive-down instrument depths and return counts and extrema for the report.

    Pass projected coordinates in metres with any configured offset already applied.
    The offset arguments record that provenance. A failed write preserves an existing DEM.
    """
    crs = CRS.from_user_input(crs)
    if not crs.is_projected or not np.isclose(crs.linear_units_factor[1], 1.0):
        raise ValueError("The depth grid requires a projected CRS in metres")
    source_channel, source_beam = int(source_channel), str(source_beam)
    offset_forward_m, offset_starboard_m = float(offset_forward_m), float(offset_starboard_m)
    cells, soundings, transform = _sounding_cells(eastings, northings, depths_m)
    width, height = int(cells.col.max()) + 1, int(cells.row.max()) + 1
    lo, hi = (float(np.float32(v)) for v in (cells.depth.min(), cells.depth.max()))
    path = Path(path)
    # Same-filesystem replace also protects direct CLI runs. Keep GDAL sidecars,
    # if any, confined to the temporary directory during error handling.
    with TemporaryDirectory(dir=path.parent, prefix=".depth-") as tmp:
        staged = Path(tmp) / path.name
        with rasterio.Env(GDAL_PAM_ENABLED="NO", COMPRESS_OVERVIEW="LZW", PREDICTOR_OVERVIEW="3"):
            with rasterio.open(
                staged, "w", driver="GTiff", count=1, dtype="float32", nodata=NODATA,
                width=width, height=height, transform=transform, crs=crs,
                tiled=True, blockxsize=TILE, blockysize=TILE, compress="lzw",
                predictor=3, BIGTIFF="IF_SAFER", SPARSE_OK="YES",
            ) as dst:
                interpolated = _write_tiles(dst, cells)
                dst.set_band_description(1, "Instrument depth, positive down")
                dst.set_band_unit(1, "m")
                dst.update_tags(1, STATISTICS_MINIMUM=str(lo), STATISTICS_MAXIMUM=str(hi))
                dst.update_tags(
                    SURVEY=str(survey), SOURCE_CHANNEL=str(source_channel), SOURCE_BEAM=str(source_beam),
                    POSITIVE="down", GRID_SPACING_M=str(CELL_M), SOUNDINGS=str(soundings),
                    SOUNDING_CELLS=str(len(cells)), INTERPOLATED_CELLS=str(interpolated),
                    OFFSET_FORWARD_M=str(offset_forward_m), OFFSET_STARBOARD_M=str(offset_starboard_m),
                    HORIZONTAL_REFERENCE="Smoothed vessel navigation with the stated forward and starboard offsets.",
                    VERTICAL_REFERENCE="Instrument-reported depth. Absolute transducer reference unverified. "
                                       "No water-level, draft or motion correction applied.",
                    INTERPOLATION="Median depth and position per 5 m sounding cell. Linear interpolation at "
                                  "empty cell centers inside Delaunay triangles with longest edge <=40 m "
                                  "and nearest sounding-cell representative <=20 m.",
                )
                if build_overviews and max(width, height) > TILE:
                    levels = []
                    factor = 2
                    while (factor // 2) * TILE < max(width, height):
                        levels.append(factor)
                        factor *= 2
                    dst.build_overviews(levels, Resampling.average)
                    dst.update_tags(ns="rio_overview", resampling="average")
        os.replace(staged, path)
    return {"soundings": soundings, "observed_cells": len(cells), "interpolated_cells": interpolated,
            "grid_width": width, "grid_height": height, "resolution_m": CELL_M,
            "depth_min_m": lo, "depth_max_m": hi,
            "source_channel": source_channel, "source_beam": source_beam,
            "offset_forward_m": offset_forward_m, "offset_starboard_m": offset_starboard_m,
            "max_interpolation_edge_m": MAX_EDGE_M, "max_sounding_distance_m": MAX_NEAREST_M}
