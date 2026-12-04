"""Reciprocal-line registration on surveys with known geometry and seabed features."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from garmin_mosaic import _registration_peak, estimate_transducer_offset


def reciprocal_lines(forward=0.0, starboard=0.0, periodic_below=None, decorrelated_half=False):
    # The transducer runs twice along the same north/south track. Its GPS
    # records positions displaced by the lever arm in each travel direction.
    first_line = 20 + np.arange(1600) * 0.125
    north = np.concatenate([first_line, first_line[::-1] + 8.0])
    direction = np.repeat([1.0, -1.0], first_line.size)
    ground_range = np.arange(0.125, 30.0, 0.25)
    bottom = gaussian_filter(np.random.default_rng(75).normal(size=(1000, 300)), (2, 2))
    bottom /= bottom.std()
    rows = np.floor(north * 4).astype(int)
    if periodic_below is not None:
        rows[north < periodic_below] %= 16  # identical reflectors every four metres along track

    products = {}
    for name, sign in (("Port", -1), ("Starboard", 1)):
        east = sign * direction[:, None] * ground_range
        columns = np.floor((east + 40) * 4).astype(int)
        intensity = 10 ** (0.3 * bottom[rows[:, None], columns])
        if decorrelated_half:
            # One pass images unrelated features in the first half of the overlap.
            unmatched = (north < 124) & (direction < 0)
            other_rows = (rows[unmatched] + 400) % bottom.shape[0]
            intensity[unmatched] = 10 ** (0.3 * bottom[other_rows[:, None], columns[unmatched]])
        products[name] = {
            "heading": np.where(direction > 0, 0, np.pi),
            "y_c": ground_range, "dy": 0.25, "med_step": 0.125, "alt_median": 1.0,
            "pe": -starboard * direction, "pn": north - forward * direction,
            "ux": sign * direction, "uy": np.zeros_like(north),
            "wm": np.ones_like(intensity), "wg": intensity,
            "repair_share": np.zeros_like(intensity, dtype=np.float16),
        }
    return products


class RegistrationTests(unittest.TestCase):
    def test_distinct_features_recover_both_offsets(self):
        forward, starboard, info = estimate_transducer_offset(reciprocal_lines(2.0, -0.75))
        self.assertEqual(info["status"], "ok")
        self.assertAlmostEqual(forward, 2.0, delta=0.05)
        self.assertAlmostEqual(starboard, -0.75, delta=0.05)
        self.assertEqual(len(info["half_correlations"]), 2)

    def test_periodic_bottom_rejects_wrong_shift(self):
        forward, starboard, info = estimate_transducer_offset(reciprocal_lines(periodic_below=np.inf))
        self.assertIsNone(forward)
        self.assertIsNone(starboard)
        self.assertGreater(info["correlation"], 0.99)
        self.assertGreater(info["competing_correlation"], 0.99)
        self.assertIn("ambiguous", info["status"])

    def test_competitor_in_other_column_counts(self):
        scores = np.zeros((19, 19))
        scores[8, 5] = 0.9
        scores[8, 12] = 0.88
        ones = np.ones_like(scores)
        peak = _registration_peak([(scores, ones, ones, 100 * ones)], 50, pixel_m=0.5)
        self.assertEqual(peak["competing_correlation"], 0.88)
        self.assertIn("ambiguous", peak["rejection"])

    def test_broad_lateral_ridge_has_no_distinct_second_maximum(self):
        rows, cols = np.ogrid[-9:10, -9:10]
        scores = np.exp(-0.3 * rows ** 2 - 0.0001 * cols ** 2)
        ones = np.ones_like(scores)
        peak = _registration_peak([(scores, ones, ones, 100 * ones)], 50, pixel_m=0.5)
        self.assertIsNone(peak["competing_correlation"])
        self.assertGreater(peak["distant_correlation"], 0.99)
        self.assertIn("broad", peak["rejection"])

    def test_reconstructed_returns_do_not_provide_reciprocal_overlap(self):
        products = reciprocal_lines()
        for product in products.values():
            product["repair_share"][product["heading"] > 0] = 0.25
        forward, starboard, info = estimate_transducer_offset(products)
        self.assertIsNone(forward)
        self.assertIsNone(starboard)
        self.assertEqual(info["overlap_m2"], 0.0)

    def test_observed_returns_keep_their_geometry_weights(self):
        products = reciprocal_lines(forward=1.0)
        for side, weaker_view in reciprocal_lines(forward=-4.0).items():
            weaker_view["wm"] *= 0.005
            weaker_view["wg"] *= 0.005
            products[f"weaker {side}"] = weaker_view
        forward, _, info = estimate_transducer_offset(products)
        self.assertEqual(info["status"], "ok")
        self.assertAlmostEqual(forward, 1.0, delta=0.05)

    def test_unrelated_features_in_one_half_cannot_confirm_alignment(self):
        forward, starboard, info = estimate_transducer_offset(reciprocal_lines(decorrelated_half=True))
        self.assertIsNone(forward)
        self.assertIsNone(starboard)
        self.assertGreater(info["correlation"], 0.4)
        self.assertEqual(info["status"], "weak correlation in survey half 1")

    def test_agreeing_halves_still_need_independent_distinct_peaks(self):
        forward, starboard, info = estimate_transducer_offset(reciprocal_lines(periodic_below=124))
        self.assertIsNone(forward)
        self.assertIsNone(starboard)
        np.testing.assert_allclose(info["half_forward_m"], [0, 0], atol=0.05)
        self.assertGreater(min(info["half_correlations"]), 0.99)
        self.assertEqual(info["status"], "ambiguous correlation peaks in survey half 1")


if __name__ == "__main__":
    unittest.main()
