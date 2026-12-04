import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from mosaic_map_raster import DEPTH_COLORS, read_raster_info, read_viewport


class DepthMapTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "layer.tif"

    def write_depth(self, values, *, nodata=-9999.0, direction="down", overviews=False, limits=None):
        rows, cols = values.shape
        with rasterio.open(self.path, "w", driver="GTiff", width=cols, height=rows, count=1,
                           dtype="float32", nodata=nodata, crs="EPSG:3857",
                           transform=from_origin(1000, 2000, 1, 1)) as dst:
            dst.write(values.astype("float32"), 1)
            dst.set_band_unit(1, "m")
            dst.update_tags(POSITIVE=direction)
            if limits:
                dst.update_tags(1, STATISTICS_MINIMUM=limits[0], STATISTICS_MAXIMUM=limits[1])
            if overviews:
                dst.build_overviews([2], Resampling.average)

    def render(self, bounds, size, info):
        data = read_viewport(self.path, bounds, size, info)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with MemoryFile(data) as image, image.open() as src:
                return np.moveaxis(src.read(), 0, -1)

    def test_pan_and_zoom_preserve_full_layer_colours_and_transparency(self):
        self.write_depth(np.tile([-9999, 1, 2, 3], (4, 1)), limits=("1", "3"))
        info = read_raster_info(self.path)
        self.assertEqual(info.depth_range, (1, 3))
        whole = self.render(info.bounds, (4, 4), info)
        self.assertTrue((whole[:, 0, 3] == 0).all())
        self.assertTrue((whole[:, 1:, 3] == 255).all())
        np.testing.assert_array_equal(whole[0, 1:, :3], DEPTH_COLORS[[0, 128, 255]])
        east = self.render((1002, 1998, 1004, 2000), (4, 4), info)
        np.testing.assert_array_equal(east[0, :, :], whole[0, [2, 2, 3, 3], :])
        exterior = self.render((1005, 1998, 1007, 2000), (4, 4), info)
        self.assertTrue((exterior[:, :, 3] == 0).all())

    def test_overview_values_preserve_native_scale_and_nodata(self):
        values = np.ones((64, 64))
        values[::2, ::2] = 3
        values[:, :16] = np.nan
        self.write_depth(values, nodata=np.nan, overviews=True)
        info = read_raster_info(self.path)
        self.assertEqual(info.depth_range, (1, 3))
        small = self.render(info.bounds, (16, 16), info)
        self.assertTrue((small[:, :4, 3] == 0).all())
        self.assertTrue((small[:, 4:, 3] == 255).all())
        # One three-metre cell and three one-metre cells average to 1.5 m.
        self.assertTrue((small[:, 4:, :3] == DEPTH_COLORS[64]).all())

    def test_constant_empty_and_positive_up_layers(self):
        self.write_depth(np.ones((3, 3)), limits=("nan", "2"))
        info = read_raster_info(self.path)
        self.assertEqual(info.depth_range, (1, 1))
        pixels = self.render(info.bounds, (3, 3), info)
        self.assertTrue((pixels[:, :, :3] == DEPTH_COLORS[128]).all())
        self.write_depth(np.full((3, 3), -9999))
        with self.assertRaisesRegex(ValueError, "no valid soundings"):
            read_raster_info(self.path)
        self.write_depth(np.ones((3, 3)), direction="up")
        with self.assertRaisesRegex(ValueError, "instrument-depth"):
            read_raster_info(self.path)

    def test_byte_layers_keep_their_grayscale_and_category_values(self):
        values = np.array([[0, 1, 2], [0, 2, 1]], dtype="uint8")
        with rasterio.open(self.path, "w", driver="GTiff", width=3, height=2, count=1,
                           dtype="uint8", nodata=0, crs="EPSG:3857",
                           transform=from_origin(1000, 2000, 1, 1)) as dst:
            dst.write(values, 1)
        info = read_raster_info(self.path)
        gray = self.render(info.bounds, (3, 2), info)
        np.testing.assert_array_equal(gray[:, :, 0], values)
        np.testing.assert_array_equal(gray[:, :, 1], 255 * (values > 0))
        with rasterio.open(self.path, "r+") as dst:
            dst.write_colormap(1, {1: (30, 70, 90), 2: (80, 50, 60)})
            dst.update_tags(CLASS_LABELS='{"1":"Sounding","2":"Interpolated"}')
        info = read_raster_info(self.path)
        self.assertIsNone(info.depth_range)
        self.assertEqual(info.legend, (("Sounding", "#1e465a"), ("Interpolated", "#50323c")))
        colors = self.render(info.bounds, (3, 2), info)
        self.assertTrue((colors[values == 1] == [30, 70, 90, 255]).all())
        self.assertTrue((colors[values == 2] == [80, 50, 60, 255]).all())
        self.assertTrue((colors[values == 0, 3] == 0).all())
