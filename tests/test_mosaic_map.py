"""Check that projected mosaic pixels and XYZ street tiles share a viewport."""

from io import BytesIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from mosaic_map_raster import read_raster_info, read_viewport
from mosaic_map_tiles import read_basemap


def coordinate_tile(request, timeout):
    zoom, tile_x, tile_y = map(int, request.full_url.removesuffix(".png").split("/")[-3:])
    rows, cols = np.indices((256, 256), dtype="uint8")
    # Red and green locate a pixel inside its tile. Blue identifies the tile.
    tile = np.stack((cols, rows, np.full_like(rows, (tile_x + 7 * tile_y + zoom) % 256)))
    with MemoryFile() as image:
        with image.open(driver="PNG", width=256, height=256, count=3, dtype="uint8") as png:
            png.write(tile)
        response = BytesIO(image.read())
    response.headers = {}
    return response


class ViewportAlignmentTest(unittest.TestCase):
    def test_categorical_colors_legend_and_nodata(self):
        source = np.array([[0, 1], [2, 3]], dtype="uint8")
        colors = {0: (0, 0, 0, 0), 1: (28, 128, 116, 255),
                  2: (218, 152, 50, 255), 3: (134, 96, 164, 255)}
        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            path = Path(directory) / "support.tif"
            with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1, dtype="uint8",
                               crs="EPSG:3857", transform=from_origin(100, 100, 1, 1), nodata=0) as tif:
                tif.write(source, 1)
                tif.write_colormap(1, colors)
                tif.update_tags(CLASS_LABELS='{"1":"Observed","2":"Reconstructed","3":"Mixed"}')
            self.assertEqual(read_raster_info(path).legend,
                             (("Observed", "#1c8074"), ("Reconstructed", "#da9832"), ("Mixed", "#8660a4")))
            with MemoryFile(read_viewport(path, (100, 98, 102, 100), (2, 2))) as image, image.open() as png:
                np.testing.assert_array_equal(png.read().transpose(1, 2, 0),
                                              [[colors[0], colors[1]], [colors[2], colors[3]]])

    def test_projected_mosaic_and_tiles_at_two_zoom_levels(self):
        radius = 6378137
        # The recording straddles an XYZ tile corner away from the equator.
        lon = 90
        lat = math.degrees(math.atan(math.sinh(math.pi / 4)))
        west, north = lon - 0.0042, lat + 0.00195
        transform = from_origin(west, north, 0.0014, 0.00065)
        source = np.arange(1, 37, dtype="uint8").reshape(6, 6)
        source[2:4, 2:4] = 0
        width, height = 31, 23
        row, col = np.indices((height, width))

        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)  # PNGs are screen images.
            path = Path(directory) / "survey.tif"
            with rasterio.open(path, "w", driver="GTiff", width=6, height=6, count=1, dtype="uint8",
                               crs="EPSG:4326", transform=transform, nodata=0) as tif:
                tif.write(source, 1)
            for zoom, x_offset, y_offset in ((12, -18, -9), (13, 4, -7)):
                with self.subTest(zoom=zoom):
                    count = 2 ** zoom
                    pixel = 2 * math.pi * radius / (count * 256)
                    left = radius * math.pi / 2 + x_offset * pixel
                    top = radius * math.pi / 4 - y_offset * pixel
                    bounds = (left, top - height * pixel, left + width * pixel, top)
                    with patch("mosaic_map_tiles.urlopen", side_effect=coordinate_tile), \
                         patch("mosaic_map_tiles._cache_path", return_value=Path(directory) / "tiles.db"):
                        basemap, status = read_basemap(bounds, (width, height))
                    self.assertEqual(status, "")
                    with MemoryFile(basemap) as memory, memory.open() as ppm:
                        tile = ppm.read()
                    x, y = x_offset + col, y_offset + row
                    tile_x = count * 3 // 4 + x // 256
                    tile_y = count * 3 // 8 + y // 256
                    np.testing.assert_array_equal(tile, (x % 256, y % 256, (tile_x + 7 * tile_y + zoom) % 256))

                    # Independently invert Web Mercator at each screen pixel's centre.
                    longitude = np.degrees((left + (col + 0.5) * pixel) / radius)
                    latitude = np.degrees(np.arctan(np.sinh((top - (row + 0.5) * pixel) / radius)))
                    src_col = np.floor((longitude - west) / transform.a).astype(int)
                    src_row = np.floor((latitude - north) / transform.e).astype(int)
                    inside = (src_col >= 0) & (src_col < 6) & (src_row >= 0) & (src_row < 6)
                    expected = np.zeros((height, width), dtype="uint8")
                    expected[inside] = source[src_row[inside], src_col[inside]]
                    with MemoryFile(read_viewport(path, bounds, (width, height))) as memory, memory.open() as png:
                        intensity, alpha = png.read()
                    np.testing.assert_array_equal(alpha, np.where(expected == 0, 0, 255))
                    np.testing.assert_array_equal(intensity[alpha > 0], expected[alpha > 0])


if __name__ == "__main__":
    unittest.main()
