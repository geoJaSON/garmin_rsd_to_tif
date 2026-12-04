import unittest
import zlib

import numpy as np

from garmin_mosaic import Track, collect_dem_soundings
from mosaic_job import MosaicSettings


def recording(beams):
    """Decoded ping columns and a byte buffer with a distinct CRC-protected body per ping."""
    beams = np.array(beams)
    count = len(beams)
    channel_ids = {1: 40, 2: 13, 3: 14, 4: 9}
    names = {1: "traditional", 2: "sidescan port", 3: "sidescan starboard", 4: "down imaging"}
    channels = {
        channel_ids[beam]: {"channel_id": channel_ids[beam], "beam": beam,
                            "beam_name": names[beam], "pings": int(np.count_nonzero(beams == beam))}
        for beam in np.unique(beams)
    }
    bodies = [bytes([i + 1]) * 8 for i in range(count)]
    buffer = b"".join(b"head" + body + b"tail" for body in bodies)
    rec = {
        "state": np.full(count, 2), "n_samples": np.full(count, 4), "beam": beams,
        "chan": np.array([channel_ids[beam] for beam in beams]),
        "tms": (110 + np.arange(count)) * 1000,
        "off": np.arange(count) * 16, "body_off": np.full(count, 4), "dsize": np.full(count, 8),
        "data_crc": np.array([zlib.crc32(body, 0xffffffff) for body in bodies], dtype=np.int64),
    }
    depths = {"depth_m": 5.0 + np.arange(count), "first_m": np.zeros(count), "last_m": np.full(count, 50.)}
    return buffer, rec, depths, channels


class CollectDemSoundingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Move north at 1 m/s for 20 seconds, turn east for 20, then stop.
        seconds = np.arange(61.)
        east = 500000. + np.clip(seconds - 20, 0, 20)
        north = 3400000. + np.minimum(seconds, 20)
        cls.track = Track(100 + seconds, east, north, pos_sigma_s=.2, head_sigma_s=.2)

    def collect(self, data, **settings):
        return collect_dem_soundings(*data, self.track, MosaicSettings(**settings))

    def test_prefers_one_traditional_channel_over_more_numerous_down_imaging(self):
        soundings = self.collect(recording([4, 1, 4, 3, 1, 4]))
        self.assertEqual((soundings["source_channel"], soundings["source_beam"]), (40, "traditional"))
        np.testing.assert_array_equal(soundings["depths_m"], [6., 9.])
        np.testing.assert_allclose(soundings["northings"], [3400011., 3400014.], rtol=0, atol=1e-6)

    def test_falls_back_to_down_imaging_if_traditional_is_absent_or_corrupt(self):
        for beams in ([4, 2, 4], [4, 1, 4]):
            with self.subTest(beams=beams):
                data = recording(beams)
                data[1]["data_crc"][1] ^= 1
                soundings = self.collect(data)
                self.assertEqual((soundings["source_channel"], soundings["source_beam"]), (9, "down imaging"))
                np.testing.assert_array_equal(soundings["depths_m"], [5., 7.])

    def test_side_only_recording_has_no_dem_soundings(self):
        self.assertIsNone(self.collect(recording([2, 3, 2, 3])))

    def test_rejects_bad_ping_state_beam_depth_crc_and_navigation(self):
        data = recording([1] * 14)
        _, rec, depths, _ = data
        rec["state"][1] = 1
        rec["n_samples"][2] = 0
        rec["beam"][3] = 3  # A sidescan record on an otherwise traditional channel.
        depths["depth_m"][4:7] = [np.nan, 0., -1.]
        depths["first_m"][7] = depths["depth_m"][7]
        depths["last_m"][8] = depths["depth_m"][8]
        depths["last_m"][9] = np.nan
        rec["data_crc"][10] ^= 1
        rec["tms"][11] = 99000  # Before the first navigation fix.
        rec["tms"][12] = 150000  # Good fix, stationary vessel.
        soundings = self.collect(data)
        np.testing.assert_array_equal(soundings["depths_m"], [5., 18.])
        np.testing.assert_allclose(soundings["eastings"], [500000., 500003.], rtol=0, atol=1e-6)

    def test_explicit_forward_and_starboard_offsets_rotate_with_heading(self):
        data = recording([1, 1])
        data[1]["tms"][:] = [110000, 130000]
        position = self.collect(data)
        self.assertEqual((position["offset_forward_m"], position["offset_starboard_m"]), (0., 0.))
        np.testing.assert_allclose(position["eastings"], [500000., 500010.], rtol=0, atol=1e-6)
        np.testing.assert_allclose(position["northings"], [3400010., 3400020.], rtol=0, atol=1e-6)
        moved = self.collect(data, offset_forward_m=2., offset_starboard_m=3.)
        self.assertEqual((moved["offset_forward_m"], moved["offset_starboard_m"]), (2., 3.))
        np.testing.assert_allclose(moved["eastings"] - position["eastings"], [3., 2.], atol=1e-6)
        np.testing.assert_allclose(moved["northings"] - position["northings"], [2., -3.], atol=1e-6)
        np.testing.assert_array_equal(moved["depths_m"], position["depths_m"])


if __name__ == "__main__":
    unittest.main()
