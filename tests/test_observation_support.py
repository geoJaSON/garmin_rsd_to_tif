"""Verify spatial support and coverage through repair, gridding and GeoTIFF output."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio

import garmin_mosaic as mosaic
from mosaic_job import MosaicSettings, plan_outputs


class ObservationSupportTests(unittest.TestCase):
    def test_only_attenuation_triggers_dropout_repair_and_available_donors_are_used(self):
        np.testing.assert_allclose(mosaic.dropout_trust(np.array([-5., 0., 5.]), 5.), [.5, 1., 1.])
        g = np.array([2., 2., 2., 2.])
        requested = np.array([1., 1., .5, 1.])
        near_w = np.array([.7, 0., .8, 0.])
        wide_w = np.array([0., .4, .4, 0.])
        repaired, blend = mosaic.apply_repair(g, requested, np.ones(4, bool),
                                              10 * near_w, near_w, 20 * wide_w, wide_w)
        np.testing.assert_allclose(repaired, [10., 20., 6., 2.])
        np.testing.assert_allclose(blend, [1., 1., .5, 0.])

    def test_nadir_shadow_and_unrecoverable_echo_in_a_side(self):
        n, ns, last = 32, 256, 12.0
        zeros, ones = np.zeros(n), np.ones(n)
        nav = {"valid": ones.astype(bool), "speed": ones, "e": zeros, "n": np.arange(n) * .1,
               "heading": zeros, "curvature": zeros}
        side = {"n_total": n, "idx": np.arange(n), "ns": np.full(n, ns),
                "depth": np.full(n, 2.), "range_ok": ones.astype(bool), "r0": zeros,
                "dr": np.full(n, last / ns), "max_range": np.full(n, last),
                "t": np.arange(n) * .1, "group_key": np.zeros((n, 3)), "nav": nav}
        waveform = np.full((n, ns), 24000, dtype=np.uint16)
        settings = replace(MosaicSettings(), apply_destripe=False, apply_speckle_filter=False,
                           altitude_source="recorded")

        def shadows(g, has, *args):
            mask = np.zeros_like(has)
            mask[n // 2, 55] = True
            mask[:, 50] = True
            return mask

        with patch.object(mosaic, "tqdm", None), patch.object(mosaic, "NADIR_SMOOTH_M", 0), \
                patch.object(mosaic, "load_samples", return_value=(waveform, ones.astype(bool))), \
                patch.object(mosaic, "transient_shadow_mask", side_effect=shadows), redirect_stdout(StringIO()):
            side_data = mosaic.compute_side(None, None, side, "Port", -1, 0, {"channel_id": 2},
                                            .1, .05, {}, settings)
        share, weight = side_data["repair_share"], side_data["wm"]
        self.assertTrue(np.all((weight[:, 0] > 0) & (share[:, 0] == 1)))
        self.assertEqual(share[n // 2, 55], 1)
        self.assertGreater(weight[n // 2, 55], 0)
        self.assertTrue(np.all(weight[:, 50] == 0))
        self.assertTrue(np.all((weight[:, 65] > 0) & (share[:, 65] == 0)))

    def test_pair_interpolation_and_overlapping_lines_use_mosaic_weights(self):
        grid = mosaic.Grid(0, 6, 0, 6, 1., "EPSG:32615")
        acc = mosaic.TileAccumulator(grid.height, grid.width)
        zeros, pos = np.zeros(2), np.array([.5, 4.5])
        # Four quad samples fall halfway between adjacent pixel centres. A full
        # repair at the second endpoint carries three times the first ping's weight.
        weight = np.array([[1.], [3.]])
        repaired_weight = np.array([[0.], [3.]])
        mosaic.splat_pairs(acc, grid, pos, np.full(2, 5.5), zeros, zeros,
                           weight, weight, repaired_weight, np.array([0]), 4, np.array([0.]), np.ones((1, 1)))
        _, total, repaired, _ = acc.read(0, 0, 1, 5, True)
        np.testing.assert_allclose(repaired / total, [[.3, .5, .75, .9, .95454545]])
        measured = mosaic.TileAccumulator(grid.height, grid.width)
        measured.add_window(0, 0, np.array([[100.]]), np.array([[100.]]))
        _, support = mosaic.mosaic_block_db([acc, measured], 0, 0, 1, 5, with_support=True)
        np.testing.assert_array_equal(support[0], [1, 3, 3, 3, 3])
        # A quad extended from just one valid endpoint has actual and inferred support.
        acc = mosaic.TileAccumulator(grid.height, grid.width)
        weight = np.array([[1.], [0.]])
        mosaic.splat_pairs(acc, grid, pos, np.full(2, 5.5), zeros, zeros, weight, weight,
                           np.zeros_like(weight), np.array([0]), 1, np.array([0.]), np.ones((1, 1)))
        _, total, repaired, _ = acc.read(0, 2, 1, 1, True)
        self.assertAlmostEqual(float((repaired / total).item()), .5)

    def test_written_support_matches_intensity_grid_coverage_and_legend(self):
        grid = mosaic.Grid(0, 511, 0, 3, 1., "EPSG:32615")
        acc = mosaic.TileAccumulator(grid.height, grid.width)
        weights = np.ones((1, 5))
        acc.add_window(0, 0, weights, weights, np.array([[0., .005, .50, .995, 1.]]))
        with TemporaryDirectory() as temp, patch.object(mosaic, "tqdm", None), redirect_stdout(StringIO()):
            plan = plan_outputs(Path(temp) / "lake.RSD")
            self.assertIn(plan.observation_support_path, plan.expected_files(MosaicSettings()))
            plan.processed_dir.mkdir(parents=True)
            coverage = mosaic.write_intensity(plan.intensity_path, grid, [acc], -10., 10., "test",
                                              build_overviews=True, support_path=plan.observation_support_path)
            with rasterio.open(plan.intensity_path) as intensity, rasterio.open(plan.observation_support_path) as support:
                classes = support.read(1)
                np.testing.assert_array_equal(classes > 0, intensity.read(1) > 0)
                np.testing.assert_array_equal(classes[0, :6], [1, 1, 3, 2, 2, 0])
                self.assertEqual((support.shape, support.transform, support.crs),
                                 (intensity.shape, intensity.transform, intensity.crs))
                self.assertEqual(support.nodata, 0)
                self.assertEqual(support.colormap(1)[3], mosaic.SUPPORT_COLORS[3])
                self.assertEqual(json.loads(support.tags()["CLASS_LABELS"])["3"], "Mixed")
                self.assertTrue(support.overviews(1))
                self.assertEqual(support.tags(ns="rio_overview")["resampling"], "nearest")
        for name, n in (("rendered", 5), ("observed", 2), ("reconstructed", 2), ("mixed", 1)):
            self.assertEqual(coverage[name + "_pixels"], n)
            self.assertAlmostEqual(coverage[name + "_ha"], n / 10000.)

    def test_empty_or_below_threshold_weights_fail_before_writing(self):
        grid = mosaic.Grid(0, 10, 0, 10, 1., "EPSG:32615")
        acc = mosaic.TileAccumulator(grid.height, grid.width)
        tiny = np.array([[1e-22]])
        acc.add_window(0, 0, tiny, tiny, tiny)
        for data in ([], [acc]):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "no sidescan pixels"):
                mosaic.mosaic_percentiles(grid, data, [50.])
        with TemporaryDirectory() as temp, patch.object(mosaic, "tqdm", None), redirect_stdout(StringIO()):
            prior = Path(temp) / "port_intensity.tif"
            prior.write_bytes(b"prior result")
            self.assertFalse(mosaic.write_intensity(prior, grid, [acc], -10, 10, "Port"))
            self.assertEqual(prior.read_bytes(), b"prior result")

    def test_final_smoothing_preserves_filled_cells_and_carries_support_to_neighbors(self):
        grid = mosaic.Grid(0, 8, 0, 8, 1., "EPSG:32615")
        acc = mosaic.TileAccumulator(grid.height, grid.width)
        w = np.ones((5, 5))
        repaired = np.zeros_like(w)
        repaired[2, 2] = 1
        acc.add_window(2, 2, w, w, repaired)
        with patch.object(mosaic, "MOSAIC_SMOOTH_SIGMA_PX", .7):
            db, support = mosaic.mosaic_block_db([acc], 0, 0, 9, 9, with_support=True)
        self.assertEqual(support[4, 4], 2)
        self.assertEqual(support[4, 5], 3)
        self.assertEqual(support[2, 2], 1)
        np.testing.assert_array_equal(np.isfinite(db), support > 0)


if __name__ == "__main__":
    unittest.main()
