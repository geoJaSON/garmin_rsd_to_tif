import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

from garmin_mosaic import estimate_stripes, joined_ping_pairs, processing_chunks, smooth_along


class MosaicFilterTest(unittest.TestCase):
    def test_sub_ping_kernels_and_disabled_bins(self):
        widths = np.array([0.0, 0.29, 0.3, 0.5, 0.8, 0.0, 0.8, 1.0, 2.0])
        impulse = np.zeros((17, widths.size))
        impulse[8, :] = 1
        result = smooth_along(impulse, widths)
        for column, sigma in enumerate(widths):
            with self.subTest(sigma=sigma):
                expected = impulse[:, column]
                if sigma >= 0.3:
                    expected = gaussian_filter1d(expected, sigma, mode="nearest", truncate=3.0)
                np.testing.assert_allclose(result[:, column], expected)

    def test_chunk_halos_stop_at_recording_gaps(self):
        chunks = list(processing_chunks([(0, 6), (6, 9)], 4, 2))
        self.assertEqual(chunks, [(0, 4, 0, 6), (4, 6, 2, 6), (6, 9, 6, 9)])

    def test_repeated_timestamp_stays_in_section_and_actual_breaks_split_it(self):
        selected = np.array([0, 1, 2, 4, 5, 6, 7])
        times = np.array([0, 0.1, 0.1, 0.2, 0.15, 2.0, 2.1])
        step = np.array([0.2, 0.0, 0.2, 0.1, 1.0, 3.0])
        np.testing.assert_array_equal(joined_ping_pairs(selected, times, step, 0.1),
                                      [True, True, False, False, False, False])

    def test_constant_background_has_finite_zero_stripe_correction(self):
        levels = np.full((19, 12), -2.0, dtype=np.float32)
        levels[:, :3] = np.nan
        with np.errstate(invalid="raise"):
            correction = estimate_stripes(levels, 1.0, 7, 3.0)
        np.testing.assert_array_equal(correction, np.zeros_like(levels))
