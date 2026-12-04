"""Per-ping altitude selection and first-return evidence."""

import unittest

import numpy as np

from garmin_mosaic import resolve_altitudes


def survey(recorded, echo_depth, ranges=None):
    recorded = np.asarray(recorded, dtype=float)
    n = len(recorded)
    ranges = np.full(n, 4.8) if ranges is None else np.asarray(ranges, dtype=float)
    ns = np.full(n, 96)
    dr = ranges / ns
    raw = np.full((n, 96), 100, dtype=np.uint16)
    for row, depth in enumerate(echo_depth):
        if np.isfinite(depth):
            raw[row, int(round(depth / dr[row])):] = 10000
    side = {"depth": recorded, "max_range": ranges, "dr": dr, "r0": np.zeros(n),
            "ns": ns, "t": np.arange(n) * 0.1, "group_key": ranges[:, None]}
    return raw, side, np.arange(n)


class MosaicAltitudeTest(unittest.TestCase):
    def test_recorded_mode_uses_exact_depth_of_each_ping(self):
        ranges = [10.0] * 10 + [2.0, 8.0]
        depths = [2.0] * 5 + [3.0] + [2.0] * 4 + [2.1, 6.0]
        args = survey(depths, np.full(len(depths), np.nan), ranges)
        alt, info = resolve_altitudes(*args, "recorded", None)
        expected = np.array(depths)
        expected[10] = np.nan
        np.testing.assert_allclose(alt, expected)
        self.assertEqual(info["unresolved_pings"], 1)
        self.assertEqual(info["recorded_spikes_rejected"], 0)
        shifted, _ = resolve_altitudes(*args, "recorded", -0.25)
        np.testing.assert_allclose(shifted, expected - 0.25)

    def test_auto_preserves_sparse_recordings_and_uses_own_return_or_skips(self):
        depths = np.full(90, np.nan)
        depths[:12] = 1.5
        depths[5] = 3.0
        depths[45] = 300.0  # outside this ping's range
        depths[-1] = 2.6
        echoes = np.full(90, np.nan)
        echoes[5] = 1.4
        echoes[44:47] = 2.25
        args = survey(depths, echoes)
        alt, info = resolve_altitudes(*args, "auto", None)
        expected = np.full(90, np.nan)
        expected[:12] = depths[:12]
        expected[[5, 44, 45, 46, 89]] = [1.4, 2.25, 2.25, 2.25, 2.6]
        np.testing.assert_allclose(alt, expected)
        self.assertEqual(info["recorded_spikes_rejected"], 1)
        self.assertEqual(info["recorded_pings"], 12)
        self.assertEqual(info["sidescan_pings"], 4)
        self.assertEqual(info["unresolved_pings"], 74)
        qa = info["first_return_check"]
        self.assertEqual((qa["sampled_pings"], qa["matched_pings"]), (12, 0))
        self.assertEqual(qa["status"], "insufficient matches")
        self.assertIsNone(qa["signed_median_m"])
        self.assertIsNone(qa["absolute_p95_m"])

    def test_flat_or_padding_cannot_supply_first_return(self):
        args = survey([1.5] * 8, [np.nan] * 8)
        raw, side, _ = args
        raw[:, 60:] = 60000  # nonzero beyond the recorded sample count
        side["ns"][:] = 58
        alt, info = resolve_altitudes(*args, "sidescan", None)
        self.assertTrue(np.isnan(alt).all())
        self.assertEqual(info["unresolved_pings"], 8)

    def test_noise_only_pings_are_unresolved(self):
        raw, side, selected = survey([np.nan] * 128, [np.nan] * 128)
        noise = np.random.default_rng(24945).normal(2500, 300, size=raw.shape)
        raw[:] = np.clip(noise, 0, 65535).astype(np.uint16)
        alt, info = resolve_altitudes(raw, side, selected, "auto", None)
        self.assertTrue(np.isnan(alt).all())
        self.assertEqual(info["unresolved_pings"], len(raw))

    def test_range_changes_and_time_gaps_restart_sidescan_tracking(self):
        ranges = np.repeat([4.8, 9.6, 4.8, 4.8], [20, 2, 2, 20])
        echoes = np.repeat([1.5, 4.0, 3.0, 1.0], [20, 2, 2, 20])
        raw, side, sel = survey(np.full(len(ranges), np.nan), echoes, ranges)
        side["t"][24:] += 15
        alt, _ = resolve_altitudes(raw, side, sel, "sidescan", None)
        np.testing.assert_allclose(alt, echoes)

    def test_depth_check_separates_median_offset_and_absolute_p95(self):
        depths = np.full(100, 1.5)
        echoes = np.full(100, 1.7)
        echoes[:10] = 1.0
        args = survey(depths, echoes)
        alt, info = resolve_altitudes(*args, "auto", None)
        qa = info["first_return_check"]
        self.assertEqual((qa["sampled_pings"], qa["matched_pings"]), (100, 100))
        self.assertAlmostEqual(qa["signed_median_m"], 0.2)
        self.assertAlmostEqual(qa["absolute_p95_m"], 0.5)
        self.assertAlmostEqual(info["recorded_offset_m"], 0.2)
        np.testing.assert_allclose(alt, 1.7)
        few = survey(depths[:12], echoes[:12])
        alt, info = resolve_altitudes(*few, "auto", None)
        self.assertEqual(info["first_return_check"]["matched_pings"], 12)
        self.assertEqual(info["first_return_check"]["status"], "insufficient matches")
        np.testing.assert_array_equal(alt, 1.5)

    def test_sparse_matches_do_not_calibrate_the_rest_of_a_run(self):
        echoes = np.full(200, np.nan)
        echoes[:50] = 1.7
        args = survey(np.full(200, 1.5), echoes)
        alt, info = resolve_altitudes(*args, "auto", None)
        qa = info["first_return_check"]
        self.assertEqual((qa["matched_pings"], qa["sampled_pings"]), (50, 200))
        self.assertEqual(qa["status"], "insufficient matches")
        self.assertEqual(info["recorded_offset_m"], 0)
        np.testing.assert_array_equal(alt, 1.5)


if __name__ == "__main__":
    unittest.main()
