import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio

from mosaic_dem import write_depth_dem


class InstrumentDepthTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "depth.tif"

    def write(self, e, n, z, **options):
        return write_depth_dem(self.path, e, n, z, 32615, survey="example",
                               source_channel=np.int32(17), source_beam="traditional", **options)

    def test_observed_medians_and_plane_at_empty_centers(self):
        # The first three soundings share a cell. Their coordinate medians are
        # (2, 18.5) and their depth median is 40. All cell representatives lie
        # on depth = x + 2y + 1, whereas the occupied cell center is off the plane
        # at the observed median depth.
        info = self.write([1, 2, 3, 19, 1, 1000, np.nan, 4, 5, 6],
                          [19, 18.5, 18, 19, 1, 2000, 5, np.inf, 5, 6],
                          [1, 40, 1000, 58, 4, np.nan, 999, 999, 0, -2],
                          offset_forward_m=-1.5, offset_starboard_m=.25)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["soundings"], 5)
        self.assertEqual(info["observed_cells"], 3)
        self.assertEqual((info["depth_min_m"], info["depth_max_m"]), (4, 58))
        with rasterio.open(self.path) as src:
            z = src.read(1, masked=True)
            self.assertEqual(src.shape, (4, 4))
            self.assertEqual(src.dtypes, ("float32",))
            self.assertEqual(src.crs.to_epsg(), 32615)
            self.assertEqual(src.res, (5, 5))
            self.assertEqual(src.units, ("m",))
            self.assertEqual(src.tags()["POSITIVE"], "down")
            self.assertEqual(float(src.tags()["OFFSET_FORWARD_M"]), -1.5)
            self.assertEqual(float(src.tags()["OFFSET_STARBOARD_M"]), .25)
            self.assertEqual(float(src.tags(1)["STATISTICS_MINIMUM"]), z.min())
            self.assertEqual(float(src.tags(1)["STATISTICS_MAXIMUM"]), z.max())
            self.assertEqual(z.count(), info["observed_cells"] + info["interpolated_cells"])
            self.assertEqual(z[src.index(2.5, 17.5)], 40.0)
            self.assertAlmostEqual(z[src.index(7.5, 12.5)], 33.5)
            self.assertTrue(z.mask[src.index(17.5, 2.5)])

    def test_triangle_edge_and_nearest_distance_limits(self):
        # Longest edge exactly 40 m. A point on the base is just 20 m from both
        # endpoints. The cell two rows above is inside, farther than 20 m from all.
        self.write([2.5, 42.5, 22.5], [2.5, 2.5, 36.5], [10, 10, 10])
        with rasterio.open(self.path) as src:
            z = src.read(1, masked=True)
            self.assertEqual(z[src.index(22.5, 2.5)], 10)
            self.assertTrue(z.mask[src.index(22.5, 12.5)])
            self.assertEqual(z[src.index(22.5, 17.5)], 10)
        # Nearest distance alone would bridge this 45 m gap.
        info = self.write([2.5, 47.5, 2.5], [2.5, 2.5, 7.5], [3, 4, 5])
        self.assertEqual(info["interpolated_cells"], 0)
        with rasterio.open(self.path) as src:
            self.assertTrue(src.read(1, masked=True).mask[src.index(7.5, 2.5)])

    def test_collinear_and_single_cell_tracks(self):
        info = self.write([1, 11, 21], [1, 11, 21], [1.5, 4.5, 2])
        self.assertEqual((info["observed_cells"], info["interpolated_cells"]), (3, 0))
        info = self.write([-5, -5], [-10, -10], [5, 1.5])
        self.assertEqual((info["observed_cells"], info["interpolated_cells"]), (1, 0))
        with rasterio.open(self.path) as src:
            self.assertEqual(src.shape, (1, 1))
            self.assertEqual(src.read(1)[0, 0], 3.25)
            self.assertEqual(src.index(-5, -10), (0, 0))

    def test_invalid_input_and_write_failure_preserve_previous_file(self):
        self.write([0], [0], [1])
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "positive"):
            self.write([np.nan, 1], [2, np.inf], [3, 4])
        with self.assertRaises(ValueError):
            self.write([1, 2], [1], [1, 2])
        with patch("mosaic_dem._write_tiles", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                self.write([3], [7], [9])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_sparse_tiles_and_internal_overviews_ignore_nodata(self):
        # A 600 x 1 grid with the middle tile entirely empty.
        args = ([2.5, 7.5, 17.5, 2997.5], [2.5] * 4, [2., 6., 9., 20.])
        self.write(*args, build_overviews=False)
        with rasterio.open(self.path) as src:
            self.assertEqual(src.overviews(1), [])
        self.write(*args, build_overviews=True)
        with rasterio.open(self.path) as src:
            self.assertEqual(src.overviews(1), [2, 4])
            z = src.read(1, out_shape=(1, 300), masked=True)
            self.assertEqual(z[0, 0], 4.)
            self.assertEqual(z[0, 1], 9.)
            self.assertTrue(z.mask[0, 150])
            self.assertEqual(z[0, -1], 20.)
            self.assertEqual(src.files, [str(self.path)])

    def test_interpolation_reaches_neighbor_tile_without_observations(self):
        # The three local vertices surround the corner between four TIFF tiles.
        # The southeast tile contains a supported center and no sounding of its own.
        self.write([2.5, 1267.5, 1292.5, 1267.5],
                   [2557.5, 1267.5, 1282.5, 1292.5], [99, 3, 3, 3])
        with rasterio.open(self.path) as src:
            z = src.read(1, masked=True)
            self.assertEqual(z[src.index(1282.5, 1277.5)], 3.)
            self.assertTrue(z.mask[src.index(512.5, 1902.5)])


if __name__ == "__main__":
    unittest.main()
