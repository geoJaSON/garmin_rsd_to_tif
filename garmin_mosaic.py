"""
Garmin RSD Sidescan Mosaic Generator
-------------------------------------------------------------------
Reads a Garmin .RSD sonar recording directly (no external converter) and
builds georeferenced sidescan mosaics from the parameters stored in the file.

Pipeline
1. Native RSD reader: file header (unit, frequency) and every record's header
   and body (time, position, bottom depth, sample range, sample count, beam
   id / side, beamwidth, water temperature), CRC-checked. Sonar samples are
   read from the start of each record's sample block (16-bit little-endian).
2. Navigation: the positions of all channels are merged into one track,
   projected to UTM and smoothed; heading is the smoothed course.
3. Altitude: validate recorded depths against each ping's range. In auto mode,
   use a sidescan bottom pick on pings with missing or rejected depth.
4. Radiometry in dB: the samples are log-encoded and already carry the unit's
   time-varied gain, so only the residual range law (cylindrical spreading +
   absorption for the recorded frequency / temperature) is applied, followed
   by an empirical angular response + range residual per side, removal of
   ping-to-ping stripes, and repair of pings that lost signal.
5. Slant-to-ground range correction with the per-ping altitude. Optional speckle
   averaging follows the beam footprint along track and ping spacing across track.
6. Apply configured antenna-to-transducer offsets. For an unknown offset,
   register reciprocal lines to estimate an effective alignment for this survey.
7. Quality-weighted mosaicking: every sample is drawn with a weight that
   favours good geometry, so overlapping lines blend instead of the first
   line simply winning.

Outputs (in garmin_output_<name>/processed/)
1. intensity.tif                         merged port+starboard backscatter mosaic
2. port_intensity.tif / star_intensity.tif   individual sides
3. texture.tif                           local standard deviation of mosaic brightness (dB)
4. mosaic_report.json                    parameters decoded / measured / used
5. observation_support.tif               observed, reconstructed and mixed coverage
6. dem.tif                               optional instrument depth in metres on a 5 m grid
and garmin_output_<name>/meta/*.csv with the decoded per-ping metadata.
The intensity, texture and observation-support rasters are 8-bit (0 = no data).
The DEM stores positive-down depths as float32.
Intensity is linear in dB with the typical seabed at a mid grey; the dB range
mapped to 1..255 is recorded in the report and the GeoTIFF tags.

Usage
    python garmin_mosaic.py                  # uses RSD_FILE / GARMIN_RSD_FILE
    python garmin_mosaic.py a.RSD b.RSD dir  # files and/or folders of .RSD files
    python garmin_mosaic.py --dem a.RSD      # include a bathymetric DEM
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import datetime
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
import time
import traceback
import zlib

from mosaic_job import (
    ALL_METADATA, CHANNEL_METADATA, SIDE_METADATA, SIDE_RASTERS, UNIT_METADATA,
    MosaicSettings, expand_inputs, plan_outputs,
)

import numpy as np
import rasterio
import scipy.fft as sfft
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
    uniform_filter,
    uniform_filter1d,
)

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    tqdm = None


# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to your Garmin .RSD file (override with the GARMIN_RSD_FILE environment
# variable or by passing paths on the command line).
RSD_FILE = os.environ.get("GARMIN_RSD_FILE", r"C:\Users\jason\Downloads\11MAY26-1637-01.RSD")

# --- Output ------------------------------------------------------------------
OUTPUT_RESOLUTION = MosaicSettings.resolution_m  # metres per pixel
WRITE_SIDE_RASTERS = MosaicSettings.write_side_rasters  # also write port_intensity.tif / star_intensity.tif
WRITE_TEXTURE = MosaicSettings.write_texture  # write texture.tif
WRITE_DEM = MosaicSettings.write_dem  # write dem.tif from downward soundings
WRITE_METADATA_CSV = MosaicSettings.write_metadata_csv  # write meta/All-Garmin-Sonar-MetaData.csv etc.
BUILD_OVERVIEWS = MosaicSettings.build_overviews  # internal pyramids (fast display in QGIS/ArcGIS)

# --- Channel selection -------------------------------------------------------
# Sides are identified from the beam id / beam angle stored in each record.
# Set a channel id here only to force a specific channel.
PORT_CHANNEL_OVERRIDE_ID = MosaicSettings.port_channel_id
STAR_CHANNEL_OVERRIDE_ID = MosaicSettings.starboard_channel_id

# --- Range / geometry --------------------------------------------------------
# The slant range of every ping is read from the file (first/last sample depth).
MAX_RANGE_FALLBACK = None               # metres; only used if the file has no range
PORT_MAX_RANGE_OVERRIDE_M = None        # force a slant range (metres); None = from file
STARBOARD_MAX_RANGE_OVERRIDE_M = None
PORT_RANGE_SCALE = 1.0                  # multiply decoded ranges (sound-speed tweak)
STARBOARD_RANGE_SCALE = 1.0
SWATH_LIMIT_M = MosaicSettings.swath_limit_m  # keep only ground ranges below this; None = all

# Altitude of the transducer above the seabed, used for slant-range correction.
#   "auto"     : validate each depth and use a sidescan pick for unusable pings
#   "recorded" : valid recorded depths, with any explicitly configured offset
#   "sidescan" : track the first seabed return in the sidescan data itself
ALTITUDE_SOURCE = MosaicSettings.altitude_source
ALTITUDE_OFFSET_M = None          # added to recorded depth (m); auto may estimate a bias when unset
NADIR_MARGIN_M = 0.05             # slant-range guard after the first bottom return
NADIR_FILL = True                 # extend the first valid sample inward to the track line
BLANKING_M = 0.15                 # ignore samples closer than this (transmit pulse)

# --- Navigation --------------------------------------------------------------
# Along-track filters are sized in seconds or metres, never in pings, so that a unit
# pinging 25 times a second is treated the same as one pinging 12 times a second.
POSITION_SMOOTH_S = 3.3           # seconds; smoothing of the GPS track
HEADING_SMOOTH_S = 8.2            # seconds; smoothing of the course used as heading
MIN_SPEED_MS = 0.3                # pings recorded below this speed are skipped
MAX_FILL_DISTANCE = 2.0           # metres; larger gaps between pings are left empty
PORT_HEADING_OFFSET_DEG = 0.0     # rotate a side's look direction (transducer misalignment)
STARBOARD_HEADING_OFFSET_DEG = 0.0
# Where the transducer sits relative to the recorded GPS position, in metres
# (+forward / +starboard; a transom transducer is usually negative = behind the GPS).
# None = estimate an effective correction for this survey from reciprocal lines,
# using zero when the alignment is uncertain. Configure a measured installation
# offset to reuse it across surveys.
TRANSDUCER_OFFSET_FORWARD_M = MosaicSettings.offset_forward_m
TRANSDUCER_OFFSET_STARBOARD_M = MosaicSettings.offset_starboard_m

# --- Radiometry --------------------------------------------------------------
# Garmin stores log-encoded amplitudes. 4096*ln(10)/20 counts per dB reproduces
# the speckle statistics of the data; change only if you know better.
COUNTS_PER_DB = 4096.0 * math.log(10.0) / 20.0
# Range law left in the data after the unit's own TVG (dB = k*log10(R)).
RESIDUAL_SPREADING_DB = 10.0
# Absorption (dB/m, one way). None = Francois-Garrison from the recorded
# frequency and water temperature and SALINITY_PPT below.
ABSORPTION_COEFF = None
SALINITY_PPT = MosaicSettings.salinity_ppt  # 0 fresh, ~15 brackish/estuary, 35 open sea
APPLY_ANGULAR_NORMALIZATION = True   # empirical beam-pattern / angular response removal
FIT_RANGE_RESIDUAL = True            # also fit a smooth residual range curve
APPLY_DESTRIPE = MosaicSettings.apply_destripe  # remove ping-to-ping level stripes
DESTRIPE_WINDOW_S = 5.0              # seconds; anomalies shorter than half of this are stripes
DESTRIPE_MIN_EXTENT_M = 5.0          # only anomalies wider than this across track are stripes
FILL_DROPOUTS = True                 # rebuild pings/ranges that lost signal from their neighbours
DROPOUT_DB = 5.0                     # level loss (dB) at which a sample is half trusted
# Fish, bubbles or drifting weed passing close to the transducer shadow one or two pings
# over a stretch of range: thin dark ticks at right angles to the track. They are rebuilt
# from the neighbouring pings. Set False to keep every shadow (e.g. when looking for
# posts or pilings, whose shadows look the same).
FILL_TRANSIENT_SHADOWS = True
TRANSIENT_DB = 3.5                   # darker than the surrounding pings by at least this
TRANSIENT_MIN_LENGTH_M = 1.5         # ... over at least this much ground range
TRANSIENT_MAX_S = 0.2                # ... and gone again within about this long (seconds)
# Speckle is averaged only as far as the data's own resolution allows: along track within
# the beam footprint, across track up to the distance between pings. Anything wider trades
# real detail for smoothness (raise the two factors if you prefer a smoother picture).
APPLY_SPECKLE_FILTER = MosaicSettings.apply_speckle_filter  # Controls beam and across-track averaging
MULTILOOK_FACTOR = 0.5               # along-track averaging, as a fraction of the beam footprint
ACROSS_SMOOTH_FACTOR = 0.5           # across-track averaging, as a fraction of the ping spacing
ACROSS_SMOOTH_MAX_M = 0.25           # ... but never wider than this (metres)
ALONG_TRACK_BEAMWIDTH_DEG = None     # None = from file (fallback 1.5 deg)
NADIR_SMOOTH_M = 0.8                 # along-track smoothing of the strip under the boat (m)
CLIP_DB = (-25.0, 20.0)              # limits of normalised backscatter before averaging

# --- Mosaicking --------------------------------------------------------------
OVERLAP_SHARPNESS = 3.0           # 1 = plain quality-weighted mean, larger = best geometry wins
NADIR_WEIGHT_ANGLE_DEG = 35.0     # samples steeper than this are progressively down-weighted
MOSAIC_SMOOTH_SIGMA_PX = 0.0      # extra Gaussian on the final grid, in pixels (0 = off)

# --- Display stretch ---------------------------------------------------------
# The 8-bit rasters are linear in dB. The typical seabed (the median) is kept at a mid
# grey, and the range is the smallest one that still holds both percentiles below, so
# shadows keep their depth and highlights are not clipped to white.
STRETCH_LOW_PCT = 2.0             # darkest / brightest percentiles that must stay inside 1..255
STRETCH_HIGH_PCT = 99.5
STRETCH_MEDIAN_GREY = (0.42, 0.55)   # the median is kept inside this band (0 = black, 1 = white)
STRETCH_MIN_RANGE_DB = 18.0       # never stretch harder than this (speckle would dominate)
FIXED_STRETCH_LO = None           # set both (dB) to use the same stretch across surveys
FIXED_STRETCH_HI = None
TEXTURE_WINDOW_M = 0.75           # texture = std-dev of dB inside this window (metres)
TEXTURE_PRESMOOTH_PX = 1.5        # speckle suppression before the texture measure

# --- Integrity ---------------------------------------------------------------
VERIFY_CRC = True                 # skip sidescan records whose CRC does not match


# =============================================================================
# CONSTANTS
# =============================================================================

RSD_HEADER_MAGIC = 0xD9264B7C
RSD_RECORD_MAGIC = struct.pack("<I", 0xB7E9DA86)
RSD_TRAILER_MAGIC = struct.pack("<I", 0xF98EACBC)
RSD_FIRST_RECORD_OFFSET = 0x5000
MAP_UNIT_TO_DEG = 360.0 / 4294967296.0
GARMIN_EPOCH = datetime.datetime(1989, 12, 31, tzinfo=datetime.timezone.utc)

BEAM_NAMES = {1: "traditional", 2: "sidescan port", 3: "sidescan starboard", 4: "down imaging"}

ANGLE_BIN_DEG = 0.25                       # angular-response table resolution
N_ANGLE_BINS = int(round(90.0 / ANGLE_BIN_DEG))
RANGE_BIN_M = 0.25                         # range-residual table resolution
LEVEL_BIN_DB = 0.25                        # histogram resolution for medians
LEVEL_MIN_DB = -40.0
N_LEVEL_BINS = 880                         # covers -40 .. +180 dB
GROUND_BIN_FRACTION = 0.7                  # ground-range bin = this x output resolution
TILE = 256                                 # accumulator tile size (pixels)
BLOCK = 512                                # GeoTIFF block size (pixels)
PROCESS_CHUNK = 1024                       # pings per processing block
ALONG_REACH_M = 1.8                        # longest along-track smoothing / rebuilding distance

# effective survey offsets from reciprocal-line registration
OFFSET_MAX_M = 8.0                # largest along-track |offset| searched for
OFFSET_MAX_ACROSS_M = 2.0         # largest sideways |offset| searched for
OFFSET_PIXEL_M = 0.5              # working resolution of the registration
OFFSET_MAX_PIXELS = 8.0e6         # coarsen the working grid beyond this size
OFFSET_HEADING_TOL_DEG = 30.0     # lines within this of the survey axis take part
OFFSET_SMOOTH_M = 0.5             # band-pass of the images that are registered
OFFSET_HIGHPASS_M = 10.0
OFFSET_MIN_OVERLAP_M2 = 1500.0
OFFSET_MIN_CORRELATION = 0.08
OFFSET_MAX_COMPETING_RATIO = 0.90  # another distinct peak this strong makes the shift ambiguous
OFFSET_MAX_DISTANT_RATIO = 0.98    # nearly equal scores beyond the positional tolerances indicate a ridge
OFFSET_HALF_TOLERANCE_M = 1.0     # along-track agreement required between survey halves
OFFSET_HALF_TOLERANCE_ACROSS_M = 0.5

_U32 = struct.Struct("<I")
_I32 = struct.Struct("<i")
_F32 = struct.Struct("<f")


def _progress(iterable, desc, total=None):
    if tqdm is None:
        return iterable
    return tqdm(iterable, desc=desc, total=total, leave=False, mininterval=0.5)


# =============================================================================
# RSD READER
# =============================================================================
# Structure (see H. Oppmann, "Garmin Recorded Sonar Data (RSD) File Format"):
# every structure is "field count, then fields"; each field starts with a
# VarUInt key = (field_number << 3) | length, where length 7 means "explicit
# VarUInt length follows". Records are: header struct + CRC, body struct,
# sonar samples, 12-byte trailer.

def garmin_crc(data):
    """CRC-32 with an initial remainder of 0 (Garmin's variant)."""
    return zlib.crc32(data, 0xFFFFFFFF) & 0xFFFFFFFF


def _varuint(buf, pos):
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("runaway varint")


def _walk_struct(buf, pos, end):
    """Return ({field_number: (start, length)}, position after the structure)."""
    count, pos = _varuint(buf, pos)
    out = {}
    for _ in range(count):
        if pos >= end:
            raise IndexError("structure runs past buffer")
        key, pos = _varuint(buf, pos)
        length = key & 7
        if length == 7:
            length, pos = _varuint(buf, pos)
        out[key >> 3] = (pos, length)
        pos += length
    if pos > end:
        raise IndexError("structure runs past buffer")
    return out, pos


def _uint_le(buf, span):
    start, length = span
    return int.from_bytes(buf[start:start + length], "little")


def read_rsd_header(mm):
    """Decode the file header: unit information and per-channel frequency."""
    info = {"channels": {}, "header_crc_ok": None}
    head = mm[:min(len(mm), RSD_FIRST_RECORD_OFFSET)]
    fields, end = _walk_struct(head, 0, len(head))
    if 0 not in fields or _uint_le(head, fields[0]) != RSD_HEADER_MAGIC:
        raise ValueError("not a Garmin RSD file (header magic number missing)")
    if end + 4 <= len(head):
        info["header_crc_ok"] = garmin_crc(head[:end]) == _U32.unpack_from(head, end)[0]
    info["format_version"] = _uint_le(head, fields[1]) if 1 in fields else None
    info["channel_count"] = _uint_le(head, fields[2]) if 2 in fields else None
    if 5 in fields:
        s, ln = fields[5]
        fi, _ = _walk_struct(head, s, s + ln)
        info["unit_software_version"] = _uint_le(head, fi[0]) if 0 in fi else None
        info["unit_id"] = _uint_le(head, fi[1]) if 1 in fi else None
        info["unit_product_number"] = _uint_le(head, fi[2]) if 2 in fi else None
        if 3 in fi:
            secs = _uint_le(head, fi[3])
            info["recording_gdate"] = secs
            info["recorded_utc"] = GARMIN_EPOCH + datetime.timedelta(seconds=secs)
    if 6 in fields:
        try:
            s, ln = fields[6]
            count, p = _varuint(head, s)
            for _ in range(count):
                cf, p_next = _walk_struct(head, p, s + ln)
                chan = {}
                cid = None
                if 0 in cf:                       # data_info: varray of DataInfo
                    a, _l = cf[0]
                    n_el, q = _varuint(head, a)
                    if n_el:
                        _el_len, q = _varuint(head, q)
                        cid, _ = _varuint(head, q)
                if 1 in cf:
                    chan["first_chunk_offset"] = _uint_le(head, cf[1])
                if 2 in cf:                       # prop_chan_info: varray of DpsChannelInformation
                    a, _l = cf[2]
                    n_el, q = _varuint(head, a)
                    if n_el:
                        el_len, q = _varuint(head, q)
                        dps, _ = _walk_struct(head, q, q + el_len)
                        if 0 in dps:
                            chan["transducer_port"] = _varuint(head, dps[0][0])[0]
                        if 1 in dps:
                            fs, fl = dps[1]
                            tf, _ = _walk_struct(head, fs, fs + fl)
                            if 0 in tf:
                                chan["freq_mode"] = _varuint(head, tf[0][0])[0]
                            if 1 in tf:
                                chan["start_freq_hz"] = _varuint(head, tf[1][0])[0]
                            if 2 in tf:
                                chan["end_freq_hz"] = _varuint(head, tf[2][0])[0]
                        if 3 in dps:
                            gs, gl = dps[3]
                            n_gain, g0 = _varuint(head, gs)
                            if n_gain and (gs + gl - g0) >= 4 * n_gain:
                                chan["gain_table"] = np.frombuffer(
                                    head, dtype="<i4", count=n_gain, offset=g0).copy()
                if cid is not None:
                    info["channels"][cid] = chan
                p = p_next
        except (IndexError, ValueError, struct.error) as exc:
            print(f"  WARNING: could not fully decode channel information ({exc})")
    return info


def _parse_beam_info(raw):
    """BeamInfo -> (signed across-track pointing angle, across beamwidth, along beamwidth)."""
    side_angle = across = along = float("nan")
    try:
        bi, _ = _walk_struct(raw, 0, len(raw))
        if 5 in bi:
            s, ln = bi[5]
            sub, _ = _walk_struct(raw, s, s + ln)
            if 0 in sub and sub[0][1] == 4:
                side_angle = _F32.unpack_from(raw, sub[0][0])[0]
        if 6 in bi:
            s, ln = bi[6]
            sub, _ = _walk_struct(raw, s, s + ln)
            if 1 in sub and sub[1][1] == 4:
                across = _F32.unpack_from(raw, sub[1][0])[0]
            if 2 in sub and sub[2][1] == 4:
                along = _F32.unpack_from(raw, sub[2][0])[0]
    except (IndexError, ValueError, struct.error):
        pass
    return side_angle, across, along


def scan_rsd_records(mm):
    """Walk every record and return a dict of per-record numpy arrays."""
    size = len(mm)
    names = ("off", "state", "chan", "seq", "tms", "dsize", "body_off", "son_off", "son_len",
             "depth_u", "drawn_u", "first_u", "last_u", "gain", "status", "n_samples", "shade",
             "lat_i", "lon_i", "has_pos", "temp", "beam", "iid", "side_angle", "bw_across",
             "bw_along", "data_crc")
    cols = {k: [] for k in names}
    beam_cache = {}
    n_resync = 0
    pos = RSD_FIRST_RECORD_OFFSET
    if mm[pos + 2:pos + 6] != RSD_RECORD_MAGIC:
        first = mm.find(RSD_RECORD_MAGIC)
        if first < 2:
            raise ValueError("no sonar records found in file")
        pos = first - 2
    nan = float("nan")
    pbar = tqdm(total=size, desc="  Scanning records", unit="B", unit_scale=True,
                leave=False, mininterval=0.5) if tqdm is not None else None
    last_report = pos
    while pos + 20 <= size:
        head = mm[pos:pos + 512]
        ok = head[2:6] == RSD_RECORD_MAGIC
        if ok:
            try:
                hdr, p = _walk_struct(head, 0, len(head))
                hlen = p + 4
                st, _ = _walk_struct(head, hdr[1][0], hdr[1][0] + hdr[1][1])
                state = _varuint(head, st[0][0])[0]
                hchan = -1
                if 1 in st:
                    n_el, q = _varuint(head, st[1][0])
                    if n_el:
                        _el_len, q = _varuint(head, q)
                        hchan = _varuint(head, q)[0]
                seq = _uint_le(head, hdr[2])
                data_crc = _uint_le(head, hdr[3])
                dsize = _uint_le(head, hdr[4])
                tms = _uint_le(head, hdr[5])
                bend = pos + hlen + dsize
                if bend + 12 > size or mm[bend:bend + 4] != RSD_TRAILER_MAGIC:
                    ok = False
            except (IndexError, KeyError, ValueError, struct.error):
                ok = False
        if not ok:
            nxt = mm.find(RSD_RECORD_MAGIC, pos + 3)
            if nxt < 0:
                break
            pos = nxt - 2
            n_resync += 1
            continue

        chan = hchan
        depth_u = drawn_u = first_u = last_u = -1
        gain = status = n_samples = shade = beam = -1
        lat_i = lon_i = 0
        has_pos = False
        temp = side_angle = bw_across = bw_along = nan
        iid = -1
        son_off = son_len = 0
        if state == 2 and dsize > 0:
            if hlen + dsize > len(head) and len(head) < hlen + min(dsize, 4096):
                head = mm[pos:pos + hlen + min(dsize, 4096)]
            try:
                body, bp = _walk_struct(head, hlen, min(len(head), hlen + dsize))
            except (IndexError, ValueError):
                head = mm[pos:pos + hlen + dsize]
                try:
                    body, bp = _walk_struct(head, hlen, len(head))
                except (IndexError, ValueError):
                    body, bp = {}, hlen
            son_off = bp
            son_len = hlen + dsize - bp
            for fn, (s, ln) in body.items():
                if fn == 0:
                    chan = _varuint(head, s)[0]
                elif fn == 1:
                    depth_u = _varuint(head, s)[0]
                elif fn == 2:
                    drawn_u = _varuint(head, s)[0]
                elif fn == 3:
                    first_u = _varuint(head, s)[0]
                elif fn == 4:
                    last_u = _varuint(head, s)[0]
                elif fn == 5:
                    gain = head[s]
                elif fn == 6:
                    status = _varuint(head, s)[0]
                elif fn == 7:
                    n_samples = int.from_bytes(head[s:s + ln], "little")
                elif fn == 8:
                    shade = head[s]
                elif fn == 9 and ln == 4:
                    lat_i = _I32.unpack_from(head, s)[0]
                    has_pos = True
                elif fn == 10 and ln == 4:
                    lon_i = _I32.unpack_from(head, s)[0]
                elif fn == 11 and ln == 4:
                    temp = _F32.unpack_from(head, s)[0]
                elif fn == 12:
                    beam = _varuint(head, s)[0]
                elif fn == 13:
                    raw = head[s:s + ln]
                    parsed = beam_cache.get(raw)
                    if parsed is None:
                        parsed = _parse_beam_info(raw)
                        beam_cache[raw] = parsed
                    side_angle, bw_across, bw_along = parsed
                elif fn == 14:
                    iid = _varuint(head, s)[0]

        cols["off"].append(pos)
        cols["state"].append(state)
        cols["chan"].append(chan)
        cols["seq"].append(seq)
        cols["tms"].append(tms)
        cols["dsize"].append(dsize)
        cols["body_off"].append(hlen)
        cols["son_off"].append(son_off)
        cols["son_len"].append(son_len)
        cols["depth_u"].append(depth_u)
        cols["drawn_u"].append(drawn_u)
        cols["first_u"].append(first_u)
        cols["last_u"].append(last_u)
        cols["gain"].append(gain)
        cols["status"].append(status)
        cols["n_samples"].append(n_samples)
        cols["shade"].append(shade)
        cols["lat_i"].append(lat_i)
        cols["lon_i"].append(lon_i)
        cols["has_pos"].append(has_pos)
        cols["temp"].append(temp)
        cols["beam"].append(beam)
        cols["iid"].append(iid)
        cols["side_angle"].append(side_angle)
        cols["bw_across"].append(bw_across)
        cols["bw_along"].append(bw_along)
        cols["data_crc"].append(data_crc)

        pos = bend + 12
        if pbar is not None and pos - last_report > (8 << 20):
            pbar.update(pos - last_report)
            last_report = pos
    if pbar is not None:
        pbar.close()

    dtypes = {"off": np.int64, "tms": np.int64, "iid": np.int64, "depth_u": np.int64,
              "drawn_u": np.int64, "first_u": np.int64, "last_u": np.int64,
              "data_crc": np.int64, "lat_i": np.int64, "lon_i": np.int64,
              "temp": np.float32, "side_angle": np.float32, "bw_across": np.float32,
              "bw_along": np.float32, "has_pos": bool}
    rec = {k: np.asarray(v, dtype=dtypes.get(k, np.int32)) for k, v in cols.items()}
    rec["n_resync"] = n_resync
    return rec


def decode_depths(rec):
    """Convert the VarInt depth fields to metres.

    The fields are zig-zag encoded millimetres. Zig-zag encodings of
    non-negative numbers are always even, so the parity of the raw values
    tells us (per file, not per value) whether zig-zag is in use.
    """
    ping = rec["state"] == 2
    raw = np.concatenate([rec[k][ping] for k in ("depth_u", "last_u")])
    raw = raw[(raw > 0) & (raw < 2**31 - 2)]
    odd_fraction = float(np.mean(raw & 1)) if raw.size else 0.0
    zigzag = odd_fraction < 0.05
    out = {}
    for key, name in (("depth_u", "depth_m"), ("drawn_u", "drawn_m"),
                      ("first_u", "first_m"), ("last_u", "last_m")):
        u = rec[key]
        v = np.where(u & 1, -((u + 1) >> 1), u >> 1) if zigzag else u.copy()
        m = v.astype(np.float64) / 1000.0
        m[(u < 0) | (np.abs(v) >= 2**30)] = np.nan     # missing field or "no value" sentinel
        out[name] = m
    out["zigzag"] = zigzag
    out["odd_fraction"] = odd_fraction
    return out


def summarize_channels(rec, header):
    """One summary dict per channel id found in the records."""
    ping = (rec["state"] == 2) & (rec["n_samples"] > 0)
    out = {}
    for cid in np.unique(rec["chan"][ping]):
        m = ping & (rec["chan"] == cid)
        beams = rec["beam"][m]
        beam = int(np.bincount(beams[beams >= 0]).argmax()) if np.any(beams >= 0) else -1
        ang = rec["side_angle"][m]
        ang = ang[np.isfinite(ang)]
        info = dict(header["channels"].get(int(cid), {}))
        info.pop("gain_table", None)
        info.update({
            "channel_id": int(cid),
            "pings": int(m.sum()),
            "beam": beam,
            "beam_name": BEAM_NAMES.get(beam, "unknown"),
            "side_angle_deg": float(np.median(ang)) if ang.size else None,
            "median_samples": int(np.median(rec["n_samples"][m])),
        })
        for key, src in (("beamwidth_across_deg", "bw_across"), ("beamwidth_along_deg", "bw_along")):
            v = rec[src][m]
            v = v[np.isfinite(v)]
            info[key] = float(np.median(v)) if v.size else None
        out[int(cid)] = info
    return out


def select_side_channels(channels, port_override=PORT_CHANNEL_OVERRIDE_ID, star_override=STAR_CHANNEL_OVERRIDE_ID):
    """Pick the port and starboard sidescan channels from the decoded beam data."""
    def side_of(c):
        ang = c.get("side_angle_deg")
        if c["beam"] in (2, 3) or (ang is not None and abs(ang) > 1.0 and c["beam"] not in (1, 4)):
            if ang is not None and abs(ang) > 1.0:
                return "port" if ang < 0 else "star"
            return "port" if c["beam"] == 2 else "star"
        return None

    picked = {}
    for side, override in (("port", port_override), ("star", star_override)):
        if override is not None:
            if int(override) not in channels:
                raise ValueError(f"{side} channel override {override} not present "
                                 f"(channels: {sorted(channels)})")
            picked[side] = int(override)
            continue
        other_override = star_override if side == "port" else port_override
        cands = [c for c in channels.values() if side_of(c) == side and c["channel_id"] != other_override]
        if cands:
            # several sidescan frequencies may be recorded; use the one with most pings
            cands.sort(key=lambda c: (-c["pings"], c["channel_id"]))
            picked[side] = cands[0]["channel_id"]
            if len(cands) > 1:
                others = ", ".join(str(c["channel_id"]) for c in cands[1:])
                print(f"  NOTE: additional {side} sidescan channels present ({others}); "
                      f"using {picked[side]}. Set the *_CHANNEL_OVERRIDE_ID to change.")
    return picked.get("port"), picked.get("star")


def collect_dem_soundings(mm, rec, depths, channels, track, settings):
    """Select one downward beam's recorded instrument depths and vessel positions."""
    depth = depths["depth_m"]
    first = np.fmax(depths["first_m"], 0.0)
    in_range = ((rec["state"] == 2) & (rec["n_samples"] > 0) & np.isfinite(depth)
                & np.isfinite(depths["last_m"]) & (depth > first) & (depth < depths["last_m"]))
    candidates = sorted((c for c in channels.values() if c["beam"] in (1, 4)),
                        key=lambda c: (c["beam"], -c["pings"], c["channel_id"]))
    for channel in candidates:
        cid = channel["channel_id"]
        beam = channel["beam"]
        rows = np.flatnonzero(in_range & (rec["chan"] == cid)
                              & ((rec["beam"] == beam) | (rec["beam"] < 0)))
        if not rows.size:
            continue
        nav = track.at(rec["tms"][rows] / 1000.0)
        keep = np.flatnonzero(nav["valid"] & (nav["speed"] >= MIN_SPEED_MS))
        if VERIFY_CRC:
            selected = rows[keep]
            starts = rec["off"][selected] + rec["body_off"][selected]
            sizes = rec["dsize"][selected]
            crcs = rec["data_crc"][selected]
            crc_ok = np.fromiter(
                (garmin_crc(mm[start:start + size]) == crc for start, size, crc in zip(starts, sizes, crcs)),
                dtype=bool, count=len(selected))
            keep = keep[crc_ok]
        if not keep.size:
            continue
        # An automatic sidescan alignment may absorb timing bias specific to that imagery.
        forward = settings.offset_forward_m or 0.0
        starboard = settings.offset_starboard_m or 0.0
        position = {"pe": nav["e"][keep], "pn": nav["n"][keep], "heading": nav["heading"][keep]}
        eastings, northings = transducer_position(position, forward, starboard)
        return {"eastings": eastings, "northings": northings, "depths_m": depth[rows[keep]],
                "source_channel": cid, "source_beam": channel["beam_name"],
                "offset_forward_m": forward, "offset_starboard_m": starboard}
    return None


def load_samples(mm, rec, idx, label):
    """Read the sonar samples of the given records into a (pings, samples) uint16 array.

    Samples start immediately after the record body structure. If the unit
    also stored a shading plane it follows the intensity samples, so reading
    from the front is correct in both cases.
    """
    n = len(idx)
    ns = rec["n_samples"][idx].astype(np.int64)
    son_len = rec["son_len"][idx].astype(np.int64)
    width = int(ns.max())
    out = np.zeros((n, width), dtype=np.uint16)
    good = np.ones(n, dtype=bool)
    n_crc = n_short = n_bytes = 0
    offs = rec["off"][idx]
    body_off = rec["body_off"][idx]
    son_off = rec["son_off"][idx]
    dsize = rec["dsize"][idx]
    crcs = rec["data_crc"][idx]
    for k in _progress(range(n), f"  Reading {label} samples"):
        o = int(offs[k])
        body = mm[o + int(body_off[k]):o + int(body_off[k]) + int(dsize[k])]
        if VERIFY_CRC and garmin_crc(body) != int(crcs[k]):
            good[k] = False
            n_crc += 1
            continue
        rel = int(son_off[k]) - int(body_off[k])
        cnt = int(ns[k])
        if son_len[k] >= 2 * cnt:
            out[k, :cnt] = np.frombuffer(body, dtype="<u2", count=cnt, offset=rel)
        elif son_len[k] >= cnt:                      # 8-bit samples
            out[k, :cnt] = np.frombuffer(body, dtype=np.uint8, count=cnt, offset=rel).astype(np.uint16) << 8
            n_bytes += 1
        else:
            good[k] = False
            n_short += 1
    if n_crc:
        print(f"  WARNING: {n_crc} {label} records failed the CRC check and were skipped")
    if n_short:
        print(f"  WARNING: {n_short} {label} records were shorter than their sample count")
    if n_bytes:
        print(f"  NOTE: {n_bytes} {label} records hold 8-bit samples (scaled to 16-bit)")
    return out, good


# =============================================================================
# NAVIGATION
# =============================================================================

def determine_utm_epsg(lats, lons):
    """EPSG code of the UTM zone containing the survey."""
    lon = float(np.nanmedian(lons))
    lat = float(np.nanmedian(lats))
    zone = int((lon + 180.0) / 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


class Track:
    """Smoothed vessel track on a uniform time grid."""

    GRID_DT = 0.1            # seconds
    MAX_GAP_S = 3.0          # nav gaps longer than this split the track
    MAX_SPEED = 40.0         # m/s; faster jumps are treated as position glitches

    def __init__(self, t, e, n, pos_sigma_s, head_sigma_s):
        order = np.argsort(t, kind="stable")
        t, e, n = t[order], e[order], n[order]
        keep = self._reject_spikes(t, e, n)
        self.n_rejected = int((~keep).sum())
        t, e, n = t[keep], e[keep], n[keep]
        if t.size < 10:
            raise ValueError("not enough valid positions in file")
        dt = self.GRID_DT
        self.t0 = float(t[0])
        nb = int(math.ceil((float(t[-1]) - self.t0) / dt)) + 1
        b = np.clip(np.round((t - self.t0) / dt).astype(np.int64), 0, nb - 1)
        cnt = np.bincount(b, minlength=nb)
        self.e_ref = float(np.median(e))
        self.n_ref = float(np.median(n))
        se = np.bincount(b, weights=e - self.e_ref, minlength=nb)
        sn = np.bincount(b, weights=n - self.n_ref, minlength=nb)
        have = cnt > 0
        grid = np.arange(nb)
        eg = np.interp(grid, grid[have], se[have] / cnt[have])
        ng = np.interp(grid, grid[have], sn[have] / cnt[have])

        # distance (in grid steps) to the nearest populated node -> gap mask
        idx_have = np.flatnonzero(have)
        nearest = np.searchsorted(idx_have, grid)
        left = idx_have[np.clip(nearest - 1, 0, idx_have.size - 1)]
        right = idx_have[np.clip(nearest, 0, idx_have.size - 1)]
        gap = np.minimum(np.abs(grid - left), np.abs(right - grid)) * dt
        self.in_gap = gap > self.MAX_GAP_S / 2.0

        self.e = np.empty(nb)
        self.n = np.empty(nb)
        self.speed = np.zeros(nb)
        self.heading = np.zeros(nb)
        self.curvature = np.zeros(nb)
        # smooth each continuous stretch on its own
        edges = np.flatnonzero(np.diff(self.in_gap.astype(np.int8)) != 0) + 1
        bounds = np.concatenate([[0], edges, [nb]])
        for a, bnd in zip(bounds[:-1], bounds[1:]):
            sl = slice(a, bnd)
            if self.in_gap[a] or bnd - a < 5:
                self.e[sl], self.n[sl] = eg[sl], ng[sl]
                self.in_gap[sl] = True
                continue
            ep = gaussian_filter1d(eg[sl], pos_sigma_s / dt, mode="nearest")
            npos = gaussian_filter1d(ng[sl], pos_sigma_s / dt, mode="nearest")
            eh = gaussian_filter1d(eg[sl], head_sigma_s / dt, mode="nearest")
            nh = gaussian_filter1d(ng[sl], head_sigma_s / dt, mode="nearest")
            self.e[sl], self.n[sl] = ep, npos
            self.speed[sl] = np.hypot(np.gradient(ep, dt), np.gradient(npos, dt))
            ve, vn = np.gradient(eh, dt), np.gradient(nh, dt)
            hd = np.unwrap(np.arctan2(ve, vn))
            self.heading[sl] = hd
            vh = np.maximum(np.hypot(ve, vn), 0.05)
            self.curvature[sl] = np.gradient(hd, dt) / vh          # rad per metre
        self.nb = nb

    @classmethod
    def _reject_spikes(cls, t, e, n):
        keep = np.ones(t.size, dtype=bool)
        for _ in range(3):
            idx = np.flatnonzero(keep)
            if idx.size < 3:
                break
            dtt = np.maximum(np.diff(t[idx]), 0.02)
            v = np.hypot(np.diff(e[idx]), np.diff(n[idx])) / dtt
            fast = v > cls.MAX_SPEED
            bad = np.zeros(idx.size, dtype=bool)
            bad[1:-1] = fast[:-1] & fast[1:]
            if not bad.any():
                break
            keep[idx[bad]] = False
        return keep

    def at(self, t):
        """Interpolate the track at times t -> dict of arrays."""
        x = (np.asarray(t, dtype=np.float64) - self.t0) / self.GRID_DT
        grid = np.arange(self.nb)
        inside = (x >= 0) & (x <= self.nb - 1)
        gap = np.interp(x, grid, self.in_gap.astype(np.float64)) > 0
        return {
            "e": np.interp(x, grid, self.e) + self.e_ref,
            "n": np.interp(x, grid, self.n) + self.n_ref,
            "speed": np.interp(x, grid, self.speed),
            "heading": np.interp(x, grid, self.heading),
            "curvature": np.interp(x, grid, self.curvature),
            "valid": inside & ~gap,
        }


# =============================================================================
# ALTITUDE
# =============================================================================

def _valid_altitude(depth, max_range):
    return np.isfinite(depth) & (depth > 0.2) & (depth + NADIR_MARGIN_M < max_range)


def _altitude_runs(valid, breaks):
    """Contiguous usable pings within a navigation leg and sample-range setting."""
    if not valid.size:
        return []
    starts = valid & (breaks | np.r_[True, ~valid[:-1]])
    ends = valid & np.r_[breaks[1:] | ~valid[1:], True]
    return zip(np.flatnonzero(starts), np.flatnonzero(ends) + 1)


def first_return_range(raw, r0, dr, lo_m, hi_m, width=16, sample_counts=None):
    """Find a dark-to-bright step that stands above range and local echo variability."""
    n, ns = raw.shape
    w = int(min(width, max(2, ns // 16)))
    if ns < 2 * w:
        return np.full(n, np.nan), np.full(n, np.nan)
    cs = np.zeros((n, ns + 1), dtype=np.float64)
    np.cumsum(raw, axis=1, out=cs[:, 1:])
    step = (cs[:, 2 * w:] - 2.0 * cs[:, w:-w] + cs[:, :-2 * w]) / w
    c = np.arange(w, ns - w + 1)[None, :]
    rng = r0[:, None] + c * dr[:, None]
    valid = (rng >= lo_m[:, None]) & (rng <= hi_m[:, None]) & np.isfinite(step)
    if sample_counts is not None:
        valid &= c + w <= sample_counts[:, None]
    out = np.full(n, np.nan)
    contrast = np.full(n, np.nan)
    rows = np.flatnonzero(valid.any(axis=1))
    if rows.size:
        candidates = np.where(valid[rows], step[rows], np.nan)
        best = np.nanargmax(candidates, axis=1)
        peak = candidates[np.arange(rows.size), best]
        # A sharp bottom produces a triangular response over 2*w nearby step
        # positions. Those positions belong to the candidate, not the background.
        elsewhere = valid[rows] & (np.abs(np.arange(step.shape[1]) - best[:, None]) >= w)
        enough = elsewhere.sum(axis=1) >= 4
        baseline = np.zeros(rows.size)
        spread = np.zeros(rows.size)
        if enough.any():
            other = np.where(elsewhere[enough], candidates[enough], np.nan)
            baseline[enough] = np.nanmedian(other, axis=1)
            spread[enough] = 1.4826 * np.nanmedian(np.abs(other - baseline[enough, None]), axis=1)
        samples = (best + w)[:, None] + np.arange(w)
        before = raw[rows[:, None], samples - w]
        after = raw[rows[:, None], samples]
        stderr = np.sqrt((before.var(axis=1, ddof=1) + after.var(axis=1, ddof=1)) / w)
        # A noise-only trace also has a strongest positive change. Compare it with
        # typical competing steps and with uncertainty in these two local means.
        found = (peak > 5 * stderr) & (peak > np.maximum(0, baseline) + 5 * spread)
        out[rows[found]] = rng[rows[found], best[found]]
        contrast[rows[found]] = peak[found]
    return out, contrast


def first_return_check(wf, r0, dr, ns, depth):
    """Summarise sampled first-return residuals relative to valid recorded depths."""
    rows = np.flatnonzero(np.isfinite(depth))
    if rows.size > 4000:
        rows = rows[np.linspace(0, rows.size - 1, 4000, dtype=int)]
    diffs = []
    for block in range(0, rows.size, 512):
        i = rows[block:block + 512]
        picked, _ = first_return_range(wf[i], r0[i], dr[i], depth[i] - 0.75,
                                       depth[i] + 0.75, sample_counts=ns[i])
        diff = picked - depth[i]
        diffs.extend(diff[np.isfinite(diff)])
    count = len(diffs)
    enough = count >= 50 and count >= 0.5 * rows.size
    check = {"search_half_width_m": 0.75, "sampled_pings": int(rows.size), "matched_pings": count,
             "status": "sufficient matches" if enough else "insufficient matches",
             "signed_median_m": None, "absolute_p95_m": None, "scaled_mad_m": None}
    if count:
        diff = np.asarray(diffs)
        med = np.median(diff)
        check.update(signed_median_m=float(med), absolute_p95_m=float(np.percentile(np.abs(diff), 95)),
                     scaled_mad_m=float(1.4826 * np.median(np.abs(diff - med))))
    return check


def altitude_from_sidescan(wf, r0, dr, max_range, ns):
    """Track the seabed within one contiguous run, requiring a return on the ping itself."""
    n = len(wf)
    coarse = np.full(n, np.nan)
    alt = np.full(n, np.nan)
    minimum = max(0.2, BLANKING_M)
    for a in range(0, n, 512):
        b = min(n, a + 512)
        lo, hi = max(0, a - 4), min(n, b + 4)
        smoothed = uniform_filter1d(wf[lo:hi].astype(np.float32), 9, axis=0, mode="nearest")
        coarse[a:b], _ = first_return_range(smoothed[a - lo:b - lo], r0[a:b], dr[a:b], np.full(b - a, minimum),
                                            max_range[a:b] - NADIR_MARGIN_M, width=24, sample_counts=ns[a:b])
    # A missing return breaks the track. The neighbourhood guides the finer search
    # but cannot supply an altitude on a ping without its own positive return.
    for start, end in _runs(np.flatnonzero(np.isfinite(coarse))):
        guide = median_filter(coarse[start:end], size=31, mode="nearest")
        for a in range(start, end, 512):
            b = min(a + 512, end)
            centre = guide[a - start:b - start]
            reach = np.maximum(0.4, 0.15 * centre)
            alt[a:b], _ = first_return_range(wf[a:b], r0[a:b], dr[a:b], np.maximum(centre - reach, minimum),
                                             np.minimum(centre + reach, max_range[a:b] - NADIR_MARGIN_M),
                                             width=10, sample_counts=ns[a:b])
    return alt


def resolve_altitudes(wf, side, sel, source, configured_offset):
    """Resolve each eligible ping from its recorded depth or its own sidescan return."""
    raw = side["depth"][sel]
    maximum = side["max_range"][sel]
    r0, dr, ns = side["r0"][sel], side["dr"][sel], side["ns"][sel]
    recorded = np.where(_valid_altitude(raw, maximum), raw, np.nan)
    dt = np.diff(side["t"][sel])
    changes = np.any(np.diff(side["group_key"][sel], axis=0) != 0, axis=1)
    breaks = np.r_[True, (np.diff(sel) != 1) | (dt < 0) | (dt > 0.5) | changes]
    spikes = 0
    check = None
    offset = 0.0
    offset_source = "none"
    if source == "auto":
        for a, b in _altitude_runs(np.isfinite(recorded), breaks):
            d = recorded[a:b]
            local = median_filter(d, size=9, mode="nearest")
            anomalous = np.abs(d - local) > np.maximum(0.25, 0.10 * local)
            spikes += int(anomalous.sum())
            d[anomalous] = np.nan
        check = first_return_check(wf, r0, dr, ns, recorded)
        if (check["status"] == "sufficient matches" and abs(check["signed_median_m"]) > 0.08
                and check["scaled_mad_m"] < 0.15):
            offset = check["signed_median_m"]
            offset_source = "first-return check"
    if source != "sidescan" and configured_offset is not None:
        offset = float(configured_offset)
        offset_source = "configured"
    alt = recorded + offset
    alt[~_valid_altitude(alt, maximum)] = np.nan
    if source == "sidescan":
        alt.fill(np.nan)
    from_recorded = int(np.isfinite(alt).sum())
    if source != "recorded":
        for a, b in _altitude_runs(~np.isfinite(alt), breaks):
            alt[a:b] = altitude_from_sidescan(wf[a:b], r0[a:b], dr[a:b], maximum[a:b], ns[a:b])
        alt[~_valid_altitude(alt, maximum)] = np.nan
    missing = int(np.isnan(alt).sum())
    sources = {"recorded_pings": from_recorded, "sidescan_pings": len(alt) - missing - from_recorded,
               "unresolved_pings": missing, "recorded_spikes_rejected": spikes,
               "recorded_offset_m": offset, "recorded_offset_source": offset_source,
               "first_return_check": check}
    return alt, sources


# =============================================================================
# RADIOMETRY
# =============================================================================

def absorption_db_per_m(freq_khz, temp_c, salinity_ppt, depth_m=2.0, ph=8.0):
    """Francois & Garrison (1982) seawater absorption, returned in dB per metre."""
    f, t, s, d = float(freq_khz), float(temp_c), max(float(salinity_ppt), 0.0), float(depth_m)
    c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * d
    theta = 273.0 + t
    boric = mgso4 = 0.0
    if s > 0:
        a1 = (8.86 / c) * 10.0 ** (0.78 * ph - 5.0)
        f1 = 2.8 * math.sqrt(s / 35.0) * 10.0 ** (4.0 - 1245.0 / theta)
        boric = a1 * f1 * f * f / (f1 * f1 + f * f)
        a2 = 21.44 * (s / c) * (1.0 + 0.025 * t)
        p2 = 1.0 - 1.37e-4 * d + 6.2e-9 * d * d
        f2 = (8.17 * 10.0 ** (8.0 - 1990.0 / theta)) / (1.0 + 0.0018 * (s - 35.0))
        mgso4 = a2 * p2 * f2 * f * f / (f2 * f2 + f * f)
    if t <= 20.0:
        a3 = 4.937e-4 - 2.59e-5 * t + 9.11e-7 * t * t - 1.50e-8 * t ** 3
    else:
        a3 = 3.964e-4 - 1.146e-5 * t + 1.45e-7 * t * t - 6.5e-10 * t ** 3
    p3 = 1.0 - 3.83e-5 * d + 4.9e-10 * d * d
    return (boric + mgso4 + a3 * p3 * f * f) / 1000.0


def _binned_median(bin_idx, values, n_bins, min_count=400):
    """Median of `values` for each bin via a 2-D histogram; (median, count)."""
    li = ((values - LEVEL_MIN_DB) / LEVEL_BIN_DB).astype(np.int64)
    np.clip(li, 0, N_LEVEL_BINS - 1, out=li)
    hist = np.bincount(bin_idx.astype(np.int64) * N_LEVEL_BINS + li,
                       minlength=n_bins * N_LEVEL_BINS).reshape(n_bins, N_LEVEL_BINS)
    cnt = hist.sum(axis=1)
    cdf = np.cumsum(hist, axis=1)
    med = np.full(n_bins, np.nan)
    ok = cnt >= min_count
    med[ok] = LEVEL_MIN_DB + LEVEL_BIN_DB * (np.argmax(cdf[ok] >= (cnt[ok, None] + 1) // 2, axis=1) + 0.5)
    return med, cnt


def _fill_and_smooth(curve, count, sigma_bins):
    """Interpolate empty bins, hold the ends, and smooth."""
    ok = np.isfinite(curve)
    if ok.sum() == 0:
        return np.zeros_like(curve)
    grid = np.arange(curve.size)
    filled = np.interp(grid, grid[ok], curve[ok])
    if sigma_bins > 0:
        filled = gaussian_filter1d(filled, sigma_bins, mode="nearest")
    return filled


class Radiometry:
    """Range law + empirical angular response and range residual for one side."""

    def __init__(self, alpha_db_m, n_range_bins):
        self.alpha = float(alpha_db_m)
        self.n_range_bins = int(n_range_bins)
        self.B = np.zeros((1, N_ANGLE_BINS), dtype=np.float32)      # per table id
        self.C = np.zeros((1, self.n_range_bins), dtype=np.float32)
        self.D = [None]              # per table id: (altitude classes, angle) shape residual
        self.D_alt = [None]          # per table id: class centre altitudes

    def level_db(self, raw, r):
        """Raw counts -> dB with the residual range law applied. r: slant range (m)."""
        lev = raw.astype(np.float32)
        lev *= np.float32(1.0 / COUNTS_PER_DB)
        rr = np.maximum(r, 0.05)
        lev += (RESIDUAL_SPREADING_DB * np.log10(rr) + 2.0 * self.alpha * rr).astype(np.float32)
        return lev

    def geometry(self, raw, r0, dr, alt, n_valid):
        """Common per-sample geometry for a block of pings."""
        n, ns = raw.shape
        j = np.arange(ns, dtype=np.float32)[None, :]
        r = r0[:, None].astype(np.float32) + (j + 0.5) * dr[:, None].astype(np.float32)
        cosv = alt[:, None].astype(np.float32) / r
        valid = (r >= (alt[:, None] + NADIR_MARGIN_M)) & (raw > 0) & (j < n_valid[:, None]) \
            & (r >= BLANKING_M)
        theta = np.degrees(np.arccos(np.clip(cosv, 0.0, 1.0)))
        ti = np.minimum((theta * (1.0 / ANGLE_BIN_DEG)).astype(np.int32), N_ANGLE_BINS - 1)
        ri = np.minimum((r * (1.0 / RANGE_BIN_M)).astype(np.int32), self.n_range_bins - 1)
        return r, valid, ti, ri

    def fit(self, wf, r0, dr, alt, n_valid, group, label):
        """Fit B(angle) and C(range) for each acquisition group (range setting)."""
        ids, counts = np.unique(group, return_counts=True)
        order = np.argsort(-counts)
        ids, counts = ids[order], counts[order]
        self.table_of_group = {}
        self.offset_of_group = {}
        tables_b, tables_c, tables_d, tables_d_alt = [], [], [], []
        main_tid = None
        for gid, cnt in zip(ids, counts):
            members = np.flatnonzero(group == gid)
            if cnt < 400 and main_tid is not None:
                # too few pings for an own table: reuse the main table plus a level offset
                sel = members[::max(1, cnt // 200)]
                raw = wf[sel]
                r, valid, ti, ri = self.geometry(raw, r0[sel], dr[sel], alt[sel], n_valid[sel])
                z = self.level_db(raw, r) - tables_b[main_tid][ti] - tables_c[main_tid][ri]
                off = float(np.median(z[valid])) if valid.sum() > 500 else 0.0
                self.table_of_group[int(gid)] = main_tid
                self.offset_of_group[int(gid)] = off
                continue
            sel = members[::max(1, cnt // 8000)]
            # altitude classes (equal ping counts) for the altitude-dependent shape term
            n_cls = int(np.clip(cnt // 5000, 1, 8))      # >= ~1 km of track per class
            edges = np.quantile(alt[sel], np.linspace(0.0, 1.0, n_cls + 1))
            cls_of = np.clip(np.searchsorted(edges, alt[sel], side="right") - 1, 0, n_cls - 1)
            lev_l, ti_l, ri_l, ci_l = [], [], [], []
            for a in range(0, sel.size, 2000):
                s = sel[a:a + 2000]
                raw = wf[s]
                r, valid, ti, ri = self.geometry(raw, r0[s], dr[s], alt[s], n_valid[s])
                lev = self.level_db(raw, r)
                lev_l.append(lev[valid])
                ti_l.append(ti[valid].astype(np.int16))
                ri_l.append(ri[valid].astype(np.int16))
                ci_l.append(np.broadcast_to(cls_of[a:a + 2000, None].astype(np.int8), valid.shape)[valid])
            lev = np.concatenate(lev_l)
            ti = np.concatenate(ti_l)
            ri = np.concatenate(ri_l)
            ci = np.concatenate(ci_l)
            del lev_l, ti_l, ri_l, ci_l
            c_curve = np.zeros(self.n_range_bins)
            b_curve = np.zeros(N_ANGLE_BINS)
            n_iter = 3 if FIT_RANGE_RESIDUAL else 1
            for it in range(n_iter):
                med, cb = _binned_median(ti, lev - c_curve[ri].astype(np.float32), N_ANGLE_BINS)
                b_curve = _fill_and_smooth(med, cb, 1.0)
                if not FIT_RANGE_RESIDUAL:
                    break
                med, cc = _binned_median(ri, lev - b_curve[ti].astype(np.float32), self.n_range_bins)
                c_curve = _fill_and_smooth(med, cc, 1.5 / RANGE_BIN_M)
                wsum = cc.sum()
                if wsum > 0:
                    shift = float((c_curve * cc).sum() / wsum)
                    c_curve -= shift
            d_shape, d_alt = None, None
            if not APPLY_ANGULAR_NORMALIZATION:
                level = float(np.median(lev)) if lev.size else 0.0
                b_curve = np.full(N_ANGLE_BINS, level)
                c_curve = np.zeros(self.n_range_bins)
            elif n_cls >= 2:
                # What is left varies slowly with altitude (shallow water behaves a little
                # differently). Remove only its *shape* across the swath per altitude class;
                # each class keeps its mean level, so real depth-related contrast survives.
                resid = lev - b_curve[ti].astype(np.float32) - c_curve[ri].astype(np.float32)
                med, cd = _binned_median(ci.astype(np.int64) * N_ANGLE_BINS + ti, resid,
                                         n_cls * N_ANGLE_BINS, min_count=40)
                med = med.reshape(n_cls, N_ANGLE_BINS)
                cd = cd.reshape(n_cls, N_ANGLE_BINS)
                d_shape = np.zeros((n_cls, N_ANGLE_BINS), dtype=np.float32)
                for k in range(n_cls):
                    if np.isfinite(med[k]).sum() < 20:
                        continue
                    curve = _fill_and_smooth(med[k], cd[k], 2.0 / ANGLE_BIN_DEG)
                    wk = cd[k].astype(np.float64)
                    curve -= float((curve * wk).sum() / max(wk.sum(), 1.0))
                    d_shape[k] = curve
                d_alt = np.array([np.median(alt[sel][cls_of == k]) if np.any(cls_of == k)
                                  else 0.5 * (edges[k] + edges[k + 1]) for k in range(n_cls)])
            tid = len(tables_b)
            tables_b.append(b_curve.astype(np.float32))
            tables_c.append(c_curve.astype(np.float32))
            tables_d.append(d_shape)
            tables_d_alt.append(d_alt)
            self.table_of_group[int(gid)] = tid
            self.offset_of_group[int(gid)] = 0.0
            if main_tid is None:
                main_tid = tid
            del lev, ti, ri, ci
        self.B = np.stack(tables_b)
        self.C = np.stack(tables_c)
        self.D = tables_d
        self.D_alt = tables_d_alt
        self.tid = np.array([self.table_of_group[int(g)] for g in group], dtype=np.int32)
        self.offset = np.array([self.offset_of_group[int(g)] for g in group], dtype=np.float32)
        # plateau level used to judge how much signal is left at each angle
        b0 = self.B[main_tid]
        lo, hi = int(40 / ANGLE_BIN_DEG), int(65 / ANGLE_BIN_DEG)
        self.plateau = float(np.median(b0[lo:hi]))
        self.main_tid = main_tid
        probe = (np.array([5, 10, 20, 30, 45, 60, 70, 80, 85]) / ANGLE_BIN_DEG).astype(int)
        print(f"  {label} angular response (dB) at 5/10/20/30/45/60/70/80/85 deg: "
              + " ".join(f"{v:.1f}" for v in b0[probe]))
        if FIT_RANGE_RESIDUAL:
            c0 = self.C[main_tid]
            print(f"  {label} range residual: {c0.min():+.2f} .. {c0.max():+.2f} dB")
        if self.D[main_tid] is not None:
            d0 = self.D[main_tid][:, int(20 / ANGLE_BIN_DEG):]
            print(f"  {label} altitude-dependent shape term: {d0.min():+.2f} .. {d0.max():+.2f} dB "
                  f"({d0.shape[0]} altitude classes)")
        if len(tables_b) > 1 or len(self.table_of_group) > 1:
            print(f"  {label}: {len(self.table_of_group)} range settings, {len(tables_b)} response tables")

    def normalize(self, raw, r0, dr, alt, n_valid, sl):
        """Normalised backscatter (dB, NaN where invalid) for pings in slice `sl`."""
        r, valid, ti, ri = self.geometry(raw, r0[sl], dr[sl], alt[sl], n_valid[sl])
        z = self.level_db(raw, r)
        tids = self.tid[sl]
        tid = tids[:, None]
        z -= self.B[tid, ti]
        z -= self.C[tid, ri]
        z -= self.offset[sl][:, None]
        a = alt[sl]
        for t_id in np.unique(tids):
            d = self.D[t_id]
            if d is None:
                continue
            rows = np.flatnonzero(tids == t_id)
            centres = self.D_alt[t_id]
            pos = np.clip(np.interp(a[rows], centres, np.arange(centres.size)), 0, centres.size - 1)
            k0 = np.minimum(pos.astype(np.int64), centres.size - 2) if centres.size > 1 else pos.astype(np.int64)
            frac = (pos - k0).astype(np.float32)[:, None]
            k1 = np.minimum(k0 + 1, centres.size - 1)
            t_rows = ti[rows]
            z[rows] -= (1.0 - frac) * d[k0[:, None], t_rows] + frac * d[k1[:, None], t_rows]
        z[~valid] = np.nan
        return z


def estimate_stripes(seg_mean, seg_len_m, window, min_extent_m):
    """Per-ping level anomaly (dB) for every range segment, relative to neighbouring pings.

    seg_mean: (pings, segments) mean normalised dB, NaN where a segment holds no seabed.

    A stripe is something that (a) is short along track - it differs from the running
    median of the surrounding pings - and (b) is wide across track - it survives a
    running median across range. Seabed features narrower than `min_extent_m` across
    track, or longer than half the window along track, therefore pass untouched;
    gain steps, roll effects and pings that lost the bottom are captured.
    """
    valid = np.isfinite(seg_mean)
    n, n_seg = seg_mean.shape
    rows = np.arange(n)
    # carry the first valid segment inward so the water column does not disturb the filters
    first = np.argmax(valid, axis=1)
    first_val = np.where(valid[rows, first], seg_mean[rows, first], 0.0)
    inner = np.arange(n_seg)[None, :] < first[:, None]
    filled = np.where(inner, first_val[:, None], seg_mean)
    filled = np.where(np.isfinite(filled), filled, 0.0).astype(np.float32)

    win = int(window) | 1
    background = median_filter(filled, size=(win, 1), mode="nearest")
    hp = filled - background

    wr = int(round(2.0 * float(min_extent_m) / seg_len_m)) | 1
    wr = max(3, min(wr, (n_seg - 1) | 1))
    stripe = median_filter(hp, size=(1, wr), mode="nearest")
    stripe = gaussian_filter1d(stripe, max(wr / 8.0, 0.7), axis=1, mode="nearest")
    # shrink corrections that are within the estimation noise
    noise = 1.4826 * float(np.median(np.abs(hp[valid]))) if valid.any() else 1.0
    tau = 2.0 * 1.25 * noise / math.sqrt(wr)
    denominator = stripe ** 2 + tau ** 2
    stripe = np.divide(stripe ** 3, denominator, out=np.zeros_like(stripe), where=denominator > 0)
    return np.clip(stripe, -18.0, 12.0).astype(np.float32)


def transient_shadow_mask(g, has, box_bins, run_bins, drop_db, half_pings=2):
    """Ground-range runs that are much darker than the same range in the pings around them.

    g: (pings, bins) linear intensity, has: validity. A bin is flagged when the level
    averaged over `box_bins` of range lies `drop_db` below the median of the
    2 * half_pings + 1 pings centred on it for at least `run_bins` in a row. Anything
    lasting longer than half_pings pings moves that median and is therefore left alone.
    """
    win = 2 * int(half_pings) + 1
    w = has.astype(np.float32)
    num = uniform_filter1d((g * w).astype(np.float32), box_bins, axis=1, mode="nearest")
    den = uniform_filter1d(w, box_bins, axis=1, mode="nearest")
    ok = den > 0.5
    z = np.where(ok, 10.0 * np.log10(np.maximum(num, 1e-6) / np.maximum(den, 1e-6)), 0.0)
    med = median_filter(z, size=(win, 1), mode="nearest")
    enough = uniform_filter1d(ok.astype(np.float32), win, axis=0, mode="nearest") > 0.75
    cand = (ok & enough & (z - med < -drop_db)).astype(np.uint8)
    runs = minimum_filter1d(cand, run_bins, axis=1, mode="constant", cval=0)
    # back to the full run, plus the ends blurred by the range average and the neighbouring
    # ping on either side (a streak rarely starts and stops exactly on a ping boundary)
    runs = maximum_filter1d(runs, run_bins + 2 * box_bins, axis=1, mode="constant", cval=0)
    runs = maximum_filter1d(runs, 3, axis=0, mode="constant", cval=0)
    return (runs > 0) & has


def dropout_trust(stripe_db, threshold_db):
    """Only an attenuation is evidence of a signal dropout."""
    return 1.0 / (1.0 + (np.minimum(stripe_db, 0.0) / threshold_db) ** 4)


def apply_repair(g, requested, has, near_num, near_weight, wide_num, wide_weight):
    """Blend supported neighbor estimates and return the amount actually replaced."""
    near_ok, wide_ok = near_weight > 0.05, wide_weight > 0.05
    near_share = np.where(near_ok, np.clip(near_weight / 0.1, 0.0, 1.0), 0.0)
    near_share = np.where(wide_ok, near_share, 1.0)
    neighbor = (near_share * near_num / np.maximum(near_weight, 1e-6)
                + (1.0 - near_share) * wide_num / np.maximum(wide_weight, 1e-6))
    blend = np.where(has & (near_ok | wide_ok), requested, 0.0)
    return (1.0 - blend) * g + blend * neighbor, blend


# =============================================================================
# GRIDDING
# =============================================================================

class TileAccumulator:
    """Sparse sums of weighted intensity, total weight and reconstructed weight."""

    def __init__(self, height, width):
        self.height = int(height)
        self.width = int(width)
        self.tiles = {}

    def add_window(self, row0, col0, num, den, repaired=None):
        h, w = num.shape
        for ty in range(row0 // TILE, (row0 + h - 1) // TILE + 1):
            ra, rb = max(row0, ty * TILE), min(row0 + h, (ty + 1) * TILE)
            for tx in range(col0 // TILE, (col0 + w - 1) // TILE + 1):
                ca, cb = max(col0, tx * TILE), min(col0 + w, (tx + 1) * TILE)
                d = den[ra - row0:rb - row0, ca - col0:cb - col0]
                if not d.any():
                    continue
                tile = self.tiles.get((ty, tx))
                if tile is None:
                    tile = np.zeros((3, TILE, TILE), dtype=np.float32)
                    self.tiles[(ty, tx)] = tile
                rs = slice(ra - ty * TILE, rb - ty * TILE)
                cs = slice(ca - tx * TILE, cb - tx * TILE)
                tile[0, rs, cs] += num[ra - row0:rb - row0, ca - col0:cb - col0]
                tile[1, rs, cs] += d
                if repaired is not None:
                    tile[2, rs, cs] += repaired[ra - row0:rb - row0, ca - col0:cb - col0]

    def read(self, row0, col0, h, w, with_support=False):
        """Weighted sums for an arbitrary window, with zeros outside the data."""
        bands = 3 if with_support else 2
        sums = np.zeros((bands, h, w), dtype=np.float32)
        any_data = False
        for ty in range(max(row0, 0) // TILE, (row0 + h - 1) // TILE + 1):
            ra, rb = max(row0, ty * TILE), min(row0 + h, (ty + 1) * TILE)
            if rb <= ra:
                continue
            for tx in range(max(col0, 0) // TILE, (col0 + w - 1) // TILE + 1):
                tile = self.tiles.get((ty, tx))
                if tile is None:
                    continue
                ca, cb = max(col0, tx * TILE), min(col0 + w, (tx + 1) * TILE)
                if cb <= ca:
                    continue
                rs = slice(ra - ty * TILE, rb - ty * TILE)
                cs = slice(ca - tx * TILE, cb - tx * TILE)
                sums[:, ra - row0:rb - row0, ca - col0:cb - col0] = tile[:bands, rs, cs]
                any_data = True
        return (*sums, any_data)

    def memory_mb(self):
        return len(self.tiles) * 3 * TILE * TILE * 4 / 1e6


class Grid:
    """Output raster geometry (north-up, square pixels)."""

    def __init__(self, e_min, e_max, n_min, n_max, res, crs):
        self.res = float(res)
        self.e0 = math.floor(e_min / res) * res
        self.n0 = math.ceil(n_max / res) * res
        self.width = int(math.ceil((e_max - self.e0) / res)) + 1
        self.height = int(math.ceil((self.n0 - n_min) / res)) + 1
        self.crs = crs
        self.transform = from_origin(self.e0, self.n0, res, res)


def _accumulate(acc, grid, e, n, wv, gv, repaired_weight):
    """Add samples at map positions (e, n) to the accumulator.

    Every sample is shared between the four pixels around it (bilinear weights). Dropping
    each sample into the one pixel under it instead makes the picture jump by up to half a
    pixel in a regular pattern, which shows as a fine weave across the mosaic.
    """
    fx = (e - grid.e0) * (1.0 / grid.res) - 0.5
    fy = (grid.n0 - n) * (1.0 / grid.res) - 0.5
    col = np.floor(fx)
    row = np.floor(fy)
    keep = (wv > 0) & (row >= 0) & (row < grid.height - 1) & (col >= 0) & (col < grid.width - 1)
    if not keep.any():
        return
    fx, fy, col, row, wv, gv = fx[keep], fy[keep], col[keep], row[keep], wv[keep], gv[keep]
    repaired_weight = repaired_weight[keep]
    ax = (fx - col).astype(np.float32)
    ay = (fy - row).astype(np.float32)
    bx = 1.0 - ax
    by = 1.0 - ay
    col = col.astype(np.int64)
    row = row.astype(np.int64)
    r0, c0 = int(row.min()), int(col.min())
    h, wd = int(row.max()) - r0 + 2, int(col.max()) - c0 + 2
    lin = (row - r0) * wd + (col - c0)
    num = np.zeros(h * wd, dtype=np.float64)
    den = np.zeros(h * wd, dtype=np.float64)
    repairs = np.zeros(h * wd, dtype=np.float64)
    for shift, share in ((0, bx * by), (1, ax * by), (wd, bx * ay), (wd + 1, ax * ay)):
        idx = lin + shift
        num += np.bincount(idx, weights=gv * share, minlength=h * wd)
        den += np.bincount(idx, weights=wv * share, minlength=h * wd)
        repairs += np.bincount(idx, weights=repaired_weight * share, minlength=h * wd)
    acc.add_window(r0, c0, num.reshape(h, wd), den.reshape(h, wd), repairs.reshape(h, wd))


def splat_pairs(acc, grid, pe, pn, ux, uy, wg, w, repaired, first, k_sub, y_c, area):
    """Rasterise the quads between consecutive pings `first` and `first + 1`.

    Each quad is sampled k_sub times along track (bilinear in both value and
    position), so the grid is filled without holes and without a separate
    gap-filling pass.
    """
    t = (np.arange(k_sub, dtype=np.float64) + 0.5) / k_sub
    nxt = first + 1
    eb = pe[first][:, None] + t[None, :] * (pe[nxt] - pe[first])[:, None]
    nb = pn[first][:, None] + t[None, :] * (pn[nxt] - pn[first])[:, None]
    uxs = ux[first][:, None] + t[None, :] * (ux[nxt] - ux[first])[:, None]
    uys = uy[first][:, None] + t[None, :] * (uy[nxt] - uy[first])[:, None]
    e = eb.reshape(-1, 1) + uxs.reshape(-1, 1) * y_c[None, :]
    n = nb.reshape(-1, 1) + uys.reshape(-1, 1) * y_c[None, :]
    t32 = t.astype(np.float32)[None, :, None]
    a = area[:, None, :] / k_sub
    wv = ((1.0 - t32) * w[first][:, None, :] + t32 * w[nxt][:, None, :]) * a
    gv = ((1.0 - t32) * wg[first][:, None, :] + t32 * wg[nxt][:, None, :]) * a
    rw = ((1.0 - t32) * repaired[first][:, None, :] + t32 * repaired[nxt][:, None, :]) * a
    # A quad with only one valid endpoint extends that ping into an unsupported
    # interval. Its inferred share increases linearly toward the missing endpoint.
    if np.any(w[first] == 0) or np.any(w[nxt] == 0):
        missing = (1.0 - t32) * (w[first][:, None, :] == 0) + t32 * (w[nxt][:, None, :] == 0)
        rw += (wv - rw) * missing
    _accumulate(acc, grid, e.reshape(-1), n.reshape(-1), wv.reshape(-1), gv.reshape(-1), rw.reshape(-1))


def _runs(sorted_idx):
    """Split a sorted index array into contiguous (start, stop) runs."""
    if sorted_idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(sorted_idx) > 1) + 1
    starts = np.concatenate([[0], breaks])
    stops = np.concatenate([breaks, [sorted_idx.size]])
    return [(int(sorted_idx[s]), int(sorted_idx[e - 1]) + 1) for s, e in zip(starts, stops)]


def smooth_along(arr, sig):
    """Average adjacent pings using range-dependent Gaussian widths in ping units."""
    out = arr.copy()
    active = sig >= 0.3
    band = np.round(np.log(np.maximum(sig, 0.3)) / math.log(1.25)).astype(int)
    for bid in np.unique(band[active]):
        for c0, c1 in _runs(np.flatnonzero(active & (band == bid))):
            sigma = float(np.mean(sig[c0:c1]))
            out[:, c0:c1] = gaussian_filter1d(arr[:, c0:c1], sigma, axis=0,
                                              mode="nearest", truncate=3.0)
    return out


def joined_ping_pairs(selected, times, distances, median_interval):
    """Garmin may give consecutive pings the same timestamp on a continuous line."""
    dt = np.diff(times)
    return ((np.diff(selected) == 1) & (dt >= 0) & (dt < max(4.0 * median_interval, 0.5))
            & (distances <= MAX_FILL_DISTANCE))


def processing_chunks(sections, chunk_size, halo):
    """Yield core and halo bounds, clipping each halo to its own continuous ping section."""
    for start, stop in sections:
        for a in range(start, stop, chunk_size):
            b = min(a + chunk_size, stop)
            yield a, b, max(start, a - halo), min(stop, b + halo)


def splat_single(acc, grid, pe, pn, ux, uy, wg, w, repaired, rows, y_c, area):
    """Rasterise individual pings (no neighbour to interpolate to)."""
    e = pe[rows][:, None] + ux[rows][:, None] * y_c[None, :]
    n = pn[rows][:, None] + uy[rows][:, None] * y_c[None, :]
    _accumulate(acc, grid, e.reshape(-1), n.reshape(-1), (w[rows] * area).reshape(-1),
                (wg[rows] * area).reshape(-1), (repaired[rows] * area).reshape(-1))


# =============================================================================
# ONE SIDE
# =============================================================================

def prepare_side(mm, rec, depths, track, chan_id, side_name, range_override, range_scale):
    """Collect per-ping geometry and navigation for one sidescan channel."""
    idx = np.flatnonzero((rec["state"] == 2) & (rec["chan"] == chan_id) & (rec["n_samples"] > 0))
    n_total = idx.size
    t = rec["tms"][idx] / 1000.0
    ns = rec["n_samples"][idx].astype(np.int64)
    first = depths["first_m"][idx]
    last = depths["last_m"][idx]
    first = np.where(np.isfinite(first), first, 0.0)
    if range_override is not None:
        last = np.full(n_total, float(range_override))
        first = np.zeros(n_total)
    elif not np.any(np.isfinite(last) & (last > first)):
        if MAX_RANGE_FALLBACK is None:
            raise ValueError(f"{side_name}: no sample range in file; set MAX_RANGE_FALLBACK")
        last = np.full(n_total, float(MAX_RANGE_FALLBACK))
        first = np.zeros(n_total)
    range_ok = np.isfinite(last) & (last > first)
    first = first * range_scale
    last = np.where(range_ok, last, np.nan) * range_scale
    dr = (last - first) / np.maximum(ns, 1)
    nav = track.at(t)
    return {
        "idx": idx, "t": t, "ns": ns, "r0": first, "dr": dr, "max_range": last,
        "range_ok": range_ok, "nav": nav, "depth": depths["depth_m"][idx],
        "temp": rec["temp"][idx], "n_total": n_total,
        "group_key": np.stack([ns, np.round(first * 1000).astype(np.int64),
                               np.round(np.nan_to_num(last) * 1000).astype(np.int64)], axis=1),
    }


def compute_side(mm, rec, side, side_name, sign, heading_offset_deg, chan_info, res,
                 alpha, report, settings):
    """Radiometric + geometric processing of one side.

    Returns the ground-range waterfall (weighted intensity and weight per ping and
    ground-range bin) together with the navigation needed to place it on the map.
    """
    t_start = time.time()
    nav = side["nav"]
    source = settings.altitude_source
    keep = nav["valid"] & (nav["speed"] >= MIN_SPEED_MS) & side["range_ok"]
    n_slow = int((nav["valid"] & (nav["speed"] < MIN_SPEED_MS)).sum())
    sel = np.flatnonzero(keep)
    if sel.size < 20:
        print(f"  {side_name}: not enough usable pings ({sel.size}); side skipped")
        return None
    wf, good = load_samples(mm, rec, side["idx"][sel], side_name)
    if not good.all():
        wf, sel = wf[good], sel[good]
    if not sel.size:
        print(f"  {side_name}: no intact sonar pings; side skipped")
        return None

    # ---- altitude -----------------------------------------------------------
    alt, depth_info = resolve_altitudes(wf, side, sel, source, ALTITUDE_OFFSET_M)
    check = depth_info["first_return_check"]
    if check is not None:
        med = check["signed_median_m"]
        report[f"{side_name.lower()}_first_return_minus_depth_m"] = med
        msg = f"{check['matched_pings']} matches / {check['sampled_pings']} checked"
        if med is not None:
            msg += f", signed median {med:+.3f} m, absolute P95 {check['absolute_p95_m']:.3f} m"
        print(f"  {side_name} first-return check: {msg} ({check['status']})")
    if depth_info["sidescan_pings"] and depth_info["recorded_pings"]:
        alt_note = "recorded depth with sidescan fallback"
    elif depth_info["sidescan_pings"]:
        alt_note = "tracked from sidescan first return"
    else:
        alt_note = "recorded bottom depth"
    if depth_info["recorded_offset_m"]:
        alt_note += f" ({depth_info['recorded_offset_m']:+.3f} m offset)"
    usable = np.isfinite(alt)
    n = int(usable.sum())
    if n < 20:
        report[side_name.lower()] = {"channel_id": chan_info["channel_id"], "pings_used": 0,
                                     "pings_total": int(side["n_total"]), "altitude": depth_info}
        print(f"  {side_name}: only {n} pings with usable altitude; side skipped")
        return None
    if not usable.all():
        wf, sel, alt = wf[usable], sel[usable], alt[usable]
    r0, dr, ns = side["r0"][sel], side["dr"][sel], side["ns"][sel]
    max_range = side["max_range"][sel]
    t = side["t"][sel]
    pe, pn = nav["e"][sel], nav["n"][sel]
    heading = nav["heading"][sel]
    curvature = nav["curvature"][sel]
    print(f"  {side_name}: {n} of {side['n_total']} pings used "
          f"({n_slow} below {MIN_SPEED_MS} m/s, {depth_info['unresolved_pings']} without altitude)")
    print(f"  {side_name} altitude: {alt_note}; {np.min(alt):.2f}-{np.max(alt):.2f} m, "
          f"median {np.median(alt):.2f} m")

    # ---- radiometric model ----------------------------------------------------
    n_range_bins = int(math.ceil(float(np.max(max_range)) / RANGE_BIN_M)) + 2
    rad = Radiometry(alpha, n_range_bins)
    _, group = np.unique(side["group_key"][sel], axis=0, return_inverse=True)
    group = np.asarray(group).reshape(-1)
    rad.fit(wf, r0, dr, alt, ns, group, side_name)

    # ---- stripes: per-ping level anomalies by range segment ----------------------
    width = wf.shape[1]
    n_seg = int(min(64, max(8, width // 16)))
    seg_len = width // n_seg
    seg_len_m = seg_len * float(np.median(dr))
    stripe = np.zeros((n, n_seg), dtype=np.float32)
    med_dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    med_dt = min(max(med_dt, 0.005), 5.0)
    step = np.hypot(np.diff(pe), np.diff(pn))
    med_step = max(float(np.median(step)) if n > 1 else 0.2, 0.01)
    joined = joined_ping_pairs(sel, t, step, med_dt)
    edges = np.r_[0, np.flatnonzero(~joined) + 1, n]
    sections = list(zip(edges[:-1], edges[1:]))
    destripe_win = max(15, int(round(DESTRIPE_WINDOW_S / med_dt))) | 1
    if settings.apply_destripe and n > 2 * destripe_win:
        seg_mean = np.full((n, n_seg), np.nan, dtype=np.float32)
        for a in _progress(range(0, n, 4000), f"  {side_name} stripe analysis"):
            sl = slice(a, min(n, a + 4000))
            z = rad.normalize(wf[sl], r0, dr, alt, ns, sl)
            np.clip(z, -15.0, 12.0, out=z)
            z = z[:, :n_seg * seg_len].reshape(z.shape[0], n_seg, seg_len)
            cnt = np.isfinite(z).sum(axis=2)
            with np.errstate(invalid="ignore"):
                m = np.nansum(z, axis=2) / np.maximum(cnt, 1)
            m[cnt < max(4, seg_len // 4)] = np.nan
            seg_mean[sl] = m
        for start, stop in sections:
            if stop - start > 2 * destripe_win:
                stripe[start:stop] = estimate_stripes(seg_mean[start:stop], seg_len_m,
                                                       destripe_win, DESTRIPE_MIN_EXTENT_M)
        del seg_mean
    # sample -> segment interpolation (same for every ping)
    seg_pos = np.clip((np.arange(width) + 0.5) / seg_len - 0.5, 0.0, n_seg - 1.0)
    seg_k0 = np.minimum(seg_pos.astype(np.int64), n_seg - 2)
    seg_w = (seg_pos - seg_k0).astype(np.float32)[None, :]
    drop_db = max(float(DROPOUT_DB), 0.5)
    trust_all = dropout_trust(stripe, drop_db)
    stripe_rms = float(np.sqrt(np.mean(stripe.astype(np.float64) ** 2)))
    dropout_pct = 100.0 * float(np.mean(trust_all < 0.5))
    print(f"  {side_name} stripes: rms {stripe_rms:.2f} dB; "
          f"{dropout_pct:.1f}% of the swath flagged as signal dropout")
    del trust_all

    # ---- ground-range geometry ---------------------------------------------------
    dy = GROUND_BIN_FRACTION * res
    max_ground = float(np.sqrt(np.maximum(np.max(max_range) ** 2 - np.min(alt) ** 2, 1.0)))
    if settings.swath_limit_m is not None:
        max_ground = min(max_ground, float(settings.swath_limit_m))
    nb = int(math.ceil(max_ground / dy))
    y_lo = (np.arange(nb) * dy)[None, :]
    y_hi = y_lo + dy
    y_c = (np.arange(nb) + 0.5) * dy

    hdg = heading + math.radians(heading_offset_deg)
    # unit vector pointing to this side (starboard = +, port = -)
    ux = sign * np.cos(hdg)
    uy = -sign * np.sin(hdg)

    bw = ALONG_TRACK_BEAMWIDTH_DEG
    if bw is None:
        bw = chan_info.get("beamwidth_along_deg") or 1.5
        if not (0.1 <= bw <= 10.0):
            bw = 1.5
    bw_rad = math.radians(bw)
    nadir_ramp = max(float(NADIR_WEIGHT_ANGLE_DEG), 1.0)
    b_main = rad.B[rad.main_tid].astype(np.float64)
    power = float(OVERLAP_SHARPNESS)
    lo_db, hi_db = CLIP_DB
    despeckle = bool(settings.apply_speckle_filter)
    multilook = float(MULTILOOK_FACTOR) if despeckle else 0.0
    across_fwhm = min(ACROSS_SMOOTH_FACTOR * med_step, ACROSS_SMOOTH_MAX_M) if despeckle else 0.0
    across_sigma = across_fwhm / 2.355 / dy                      # in ground-range bins
    # along-track filters reach the same distance whatever the ping spacing
    halo = int(min(max(math.ceil(3.5 * ALONG_REACH_M / med_step), 16), 512))
    max_sigma = halo / 3.5
    shadow_half = int(min(max(round(TRANSIENT_MAX_S / med_dt), 1), halo // 2))

    shadow_box = max(3, int(round(min(0.75, 0.5 * TRANSIENT_MIN_LENGTH_M) / dy)))
    shadow_run = max(3, int(round(TRANSIENT_MIN_LENGTH_M / dy)) - shadow_box // 2 * 2)
    n_shadow = n_bins = 0
    wg_all = np.zeros((n, nb), dtype=np.float32)
    wm_all = np.zeros((n, nb), dtype=np.float32)
    # Store fractions separately from the potentially very small mosaic weights.
    repair_all = np.zeros((n, nb), dtype=np.float16)
    chunks = list(processing_chunks(sections, PROCESS_CHUNK, halo))
    for a, b, lo, hi in _progress(chunks, f"  {side_name} processing"):
        sl = slice(lo, hi)
        m = hi - lo
        z = rad.normalize(wf[sl], r0, dr, alt, ns, sl)
        st = stripe[sl]
        s_full = st[:, seg_k0] * (1.0 - seg_w) + st[:, seg_k0 + 1] * seg_w     # (pings, samples)
        if settings.apply_destripe:
            z -= s_full
        np.clip(z, lo_db, hi_db, out=z)
        valid = np.isfinite(z)
        inten = np.where(valid, np.power(10.0, z * 0.1, dtype=np.float32), 0.0).astype(np.float64)
        del z

        # ---- slant range -> ground range (box average / linear interpolation) ----
        ci = np.zeros((m, width + 1))
        cv = np.zeros((m, width + 1))
        np.cumsum(inten, axis=1, out=ci[:, 1:])
        np.cumsum(valid, axis=1, out=cv[:, 1:])
        h2 = (alt[sl] ** 2)[:, None]
        inv_dr = (1.0 / dr[sl])[:, None]
        r0c = r0[sl][:, None]
        ua = (np.sqrt(y_lo ** 2 + h2) - r0c) * inv_dr
        ub = (np.sqrt(y_hi ** 2 + h2) - r0c) * inv_dr
        mid = 0.5 * (ua + ub)
        narrow = (ub - ua) < 1.0
        ua = np.where(narrow, mid - 0.5, ua)
        ub = np.where(narrow, mid + 0.5, ub)
        lim = ns[sl][:, None].astype(np.float64)
        ua = np.clip(ua, 0.0, lim)
        ub = np.clip(ub, 0.0, lim)

        def integ(cum, src, u):
            k = np.minimum(u.astype(np.int64), width - 1)
            return np.take_along_axis(cum, k, axis=1) + (u - k) * np.take_along_axis(src, k, axis=1)

        vsum = integ(cv, valid, ub) - integ(cv, valid, ua)
        isum = integ(ci, inten, ub) - integ(ci, inten, ua)
        del ci, cv, inten
        has = vsum > 0.3
        g = np.where(has, isum / np.maximum(vsum, 1e-6), 0.0)
        mid_idx = np.clip(mid.astype(np.int64), 0, width - 1)
        s_bin = np.take_along_axis(s_full, mid_idx, axis=1)               # stripe level per ground bin
        trust = dropout_trust(s_bin, drop_db) if settings.apply_destripe else np.ones_like(g)
        # share of every bin that is rebuilt from the pings around it
        rebuild = 1.0 - trust if FILL_DROPOUTS else np.zeros_like(g)
        del s_full, vsum, isum
        if FILL_TRANSIENT_SHADOWS:
            n_bins += int(has[a - lo:b - lo].sum())
        if FILL_TRANSIENT_SHADOWS and m > 2 * shadow_half + 2:
            shadow = transient_shadow_mask(g, has, shadow_box, shadow_run, float(TRANSIENT_DB), shadow_half)
            trust = np.where(shadow, 0.0, trust)
            rebuild = np.where(shadow, 1.0, rebuild)
            n_shadow += int(shadow[a - lo:b - lo].sum())
            del shadow

        # ---- nadir: extend the first valid bins inward to the track line ----------
        first_valid = np.argmax(has, axis=1)
        rows = np.arange(m)
        any_valid = has[rows, first_valid]
        repair_share = (has & (trust == 0)).astype(np.float32)
        if NADIR_FILL:
            take = np.minimum(first_valid[:, None] + np.arange(3)[None, :], nb - 1)
            tv = np.take_along_axis(has, take, axis=1)
            fill_val = (np.take_along_axis(g, take, axis=1) * tv).sum(axis=1) / np.maximum(tv.sum(axis=1), 1)
            inner = (np.arange(nb)[None, :] < first_valid[:, None]) & any_valid[:, None]
            g = np.where(inner, fill_val[:, None], g)
            trust = np.where(inner, trust[rows, first_valid][:, None], trust)
            rebuild = np.where(inner, rebuild[rows, first_valid][:, None], rebuild)
            repair_share[inner] = 1.0
            has = has | inner
        wq = has * trust
        supported = wq > 0

        # ---- along-track averaging: beam footprint, plus the strip under the boat ----
        spacing = max(float(np.median(step[lo:hi - 1])) if hi - lo > 2 else med_step, 0.02)
        alt_med = float(np.median(alt[sl]))
        sig = multilook * bw_rad * np.sqrt(y_c ** 2 + alt_med ** 2) / spacing / 2.355
        y_first = float(np.median(y_c[first_valid[any_valid]])) if any_valid.any() else 0.0
        if NADIR_SMOOTH_M > 0 and y_first > 0:
            taper = np.clip(1.0 - (y_c - y_first) / (1.5 * y_first), 0.0, 1.0)
            sig = np.maximum(sig, taper * NADIR_SMOOTH_M / spacing / 2.355)
        sig = np.minimum(sig, max_sigma)
        if m > 1 and np.any(sig >= 0.3):
            gw = smooth_along(g * wq, sig)
            ws = smooth_along(wq, sig)
            ok = has & (ws > 0.02)
            supported |= ok
            g = np.where(ok, gw / np.maximum(ws, 1e-6), g)
            if repair_share.any():
                donor_share = smooth_along(repair_share * wq, sig) / np.maximum(ws, 1e-6)
                np.maximum(repair_share, donor_share, out=repair_share, where=ok)
            del gw
        else:
            ws = wq.copy()
        # ---- rebuild samples that lost signal from the surrounding pings --------------
        # A gap of a ping or two is bridged from the pings right next to it, which keeps the
        # grain of the picture; longer gaps have to reach further and come out smoother.
        if m > 8 and rebuild.any():
            near = np.minimum(np.maximum(sig, 1.0), max_sigma)
            wide = np.minimum(np.maximum(3.0 * sig, 0.8 / spacing), max_sigma)
            gn = smooth_along(g * wq, near)
            wn = smooth_along(wq, near)
            gw = smooth_along(g * wq, wide)
            ww = smooth_along(wq, wide)
            g, blend = apply_repair(g, rebuild, has, gn, wn, gw, ww)
            repair_share += (1.0 - repair_share) * blend
            supported |= blend > 0
            del gn, wn, gw, ww, blend
        # A rejected echo without suitable neighbors has no intensity estimate.
        has = supported
        if across_sigma >= 0.4:
            hw = has.astype(np.float64)
            num = gaussian_filter1d(g * hw, across_sigma, axis=1, mode="constant", truncate=3.0)
            den = gaussian_filter1d(hw, across_sigma, axis=1, mode="constant", truncate=3.0)
            g = np.where(has, num / np.maximum(den, 1e-6), 0.0)
            donor_share = gaussian_filter1d(repair_share * hw, across_sigma, axis=1,
                                            mode="constant", truncate=3.0) / np.maximum(den, 1e-6)
            np.maximum(repair_share, donor_share, out=repair_share, where=has)
            del hw, num, den

        # ---- mosaic weight: geometry x signal quality x turn compression ------------------
        theta = np.degrees(np.arctan2(y_c[None, :], alt[sl][:, None]))
        q = np.clip(theta / nadir_ramp, 0.03, 1.0)
        q = q * q * (3.0 - 2.0 * q)                                   # smoothstep
        ti = np.minimum((theta / ANGLE_BIN_DEG).astype(np.int64), N_ANGLE_BINS - 1)
        q *= np.power(10.0, np.minimum(b_main[ti] - rad.plateau, 0.0) / 20.0)
        turn = 1.0 - sign * curvature[sl][:, None] * y_c[None, :]
        q *= np.where(turn >= 1.0, 1.0 / np.maximum(turn, 1.0), np.clip(turn, 0.0, 1.0))
        q *= np.clip(np.minimum(ws, trust), 0.02, 1.0)
        wm = np.where(has, np.power(np.maximum(q, 1e-4), power), 0.0)
        wm[turn < 0.05] = 0.0
        core = slice(a - lo, b - lo)
        wg_all[a:b] = (wm * g)[core]
        wm_all[a:b] = wm[core]
        repair_all[a:b] = np.clip(repair_share[core], 0.0, 1.0)
    del wf
    report[f"{side_name.lower()}"] = {
        "channel_id": chan_info["channel_id"],
        "pings_used": int(n),
        "pings_total": int(side["n_total"]),
        "altitude_source": alt_note,
        "altitude": depth_info,
        "altitude_median_m": round(float(np.median(alt)), 3),
        "slant_range_m": round(float(np.median(max_range)), 3),
        "sample_spacing_m": round(float(np.median(dr)), 5),
        "along_track_beamwidth_deg": bw,
        "median_ping_spacing_m": round(med_step, 3),
        "median_ping_interval_s": round(med_dt, 4),
        "destripe_window_pings": int(destripe_win),
        "stripe_rms_db": round(stripe_rms, 2),
        "dropout_percent": round(dropout_pct, 2),
        "transient_shadow_percent": round(100.0 * n_shadow / max(n_bins, 1), 3),
        "seconds": round(time.time() - t_start, 1),
    }
    if FILL_TRANSIENT_SHADOWS:
        print(f"  {side_name} transient shadows: {100.0 * n_shadow / max(n_bins, 1):.2f}% of valid bins flagged")
    print(f"  {side_name} processed in {time.time() - t_start:.0f} s")
    return {
        "name": side_name, "wg": wg_all, "wm": wm_all, "repair_share": repair_all,
        "pe": pe, "pn": pn, "heading": heading,
        "ux": ux, "uy": uy, "joined": joined, "y_c": y_c, "dy": dy, "med_step": med_step,
        "alt_median": float(np.median(alt)),
    }


def transducer_position(prod, forward_m, starboard_m):
    """Map position of the transducer for every ping (GPS position + lever arm)."""
    heading = prod["heading"]
    te = prod["pe"] + forward_m * np.sin(heading) + starboard_m * np.cos(heading)
    tn = prod["pn"] + forward_m * np.cos(heading) - starboard_m * np.sin(heading)
    return te, tn


def make_grid(products, forward_m, starboard_m, res, crs):
    """Output grid that holds every side's swath."""
    e_min = n_min = math.inf
    e_max = n_max = -math.inf
    for prod in products.values():
        if prod is None:
            continue
        te, tn = transducer_position(prod, forward_m, starboard_m)
        reach = float(prod["y_c"][-1]) + prod["dy"] + 1.0
        e_min = min(e_min, float(te.min()) - reach)
        e_max = max(e_max, float(te.max()) + reach)
        n_min = min(n_min, float(tn.min()) - reach)
        n_max = max(n_max, float(tn.max()) + reach)
    return Grid(e_min, e_max, n_min, n_max, res, crs)


def splat_side(prod, grid, forward_m, starboard_m):
    """Place one side's ground-range waterfall on the output grid."""
    t_start = time.time()
    res = grid.res
    wg, wm, y_c, dy = prod["wg"], prod["wm"], prod["y_c"], prod["dy"]
    ux, uy, joined = prod["ux"], prod["uy"], prod["joined"]
    te, tn = transducer_position(prod, forward_m, starboard_m)
    n = wg.shape[0]
    lone_area = prod["med_step"] * dy / (res * res)
    acc = TileAccumulator(grid.height, grid.width)
    for a in _progress(range(0, n, PROCESS_CHUNK), f"  {prod['name']} gridding"):
        b = min(n, a + PROCESS_CHUNK)
        hi = min(n, b + 1)
        sl = slice(a, hi)
        pe_l, pn_l, ux_l, uy_l = te[sl], tn[sl], ux[sl], uy[sl]
        wg_l, wm_l = wg[sl], wm[sl]
        repaired_l = prod["repair_share"][sl] * wm_l
        first_idx = np.arange(a, min(b, n - 1))
        if first_idx.size:
            de = (te[first_idx + 1] - te[first_idx])[:, None] + \
                (ux[first_idx + 1] - ux[first_idx])[:, None] * y_c[None, :]
            dn = (tn[first_idx + 1] - tn[first_idx])[:, None] + \
                (uy[first_idx + 1] - uy[first_idx])[:, None] * y_c[None, :]
            dist = np.hypot(de, dn)
            dmax = dist.max(axis=1)
            ok_pair = joined[first_idx] & (dmax <= MAX_FILL_DISTANCE)
            k_need = np.clip(np.ceil(dmax / res), 1, None).astype(int)
            area = (dist * dy / (res * res)).astype(np.float32)
            loc = first_idx - a
            for kk in np.unique(k_need[ok_pair]):
                pick = np.flatnonzero(ok_pair & (k_need == kk))
                for s0 in range(0, pick.size, 256):
                    p = pick[s0:s0 + 256]
                    splat_pairs(acc, grid, pe_l, pn_l, ux_l, uy_l, wg_l, wm_l, repaired_l, loc[p], int(kk),
                                y_c, area[p])
            # isolated pings (recording gaps): draw them one nominal ping spacing wide
            lone = np.flatnonzero(~ok_pair)
            if lone.size:
                splat_single(acc, grid, pe_l, pn_l, ux_l, uy_l, wg_l, wm_l, repaired_l, loc[lone], y_c, lone_area)
        if b == n:
            splat_single(acc, grid, pe_l, pn_l, ux_l, uy_l, wg_l, wm_l, repaired_l,
                         np.array([n - 1 - a]), y_c, lone_area)
    print(f"  {prod['name']} gridded in {time.time() - t_start:.0f} s "
          f"({len(acc.tiles)} tiles, {acc.memory_mb():.0f} MB)")
    return acc


# =============================================================================
# GPS ANTENNA -> TRANSDUCER OFFSET
# =============================================================================
# A feature is recorded when the *transducer* is abeam of it, but the file stores the
# position of the GPS antenna. Lines run in opposite directions therefore draw the same
# feature twice, roughly 2 x offset apart. The registration measures an effective
# correction for this survey. A timing lag also produces a shift along the track.
#
# Only overlaps seen with the same look direction are compared (e.g. the starboard side
# of a northbound line with the port side of a southbound one): shadows then fall the
# same way in both.

def _ncc_terms(a, mask_a, b, mask_b, k_rows, k_cols):
    """Pieces of the masked zero-mean cross-correlation of two images for small shifts.

    Returns (cov, var_a, var_b, count), each (2*k_rows+1, 2*k_cols+1); element
    [dr+k_rows, dc+k_cols] compares a[x] with b[x + (dr, dc)] over pixels valid in both.
    """
    h, w = a.shape
    shape = (sfft.next_fast_len(h + k_rows + 1, real=True),
             sfft.next_fast_len(w + k_cols + 1, real=True))
    rows = np.arange(-k_rows, k_rows + 1) % shape[0]
    cols = np.arange(-k_cols, k_cols + 1) % shape[1]

    def fwd(x):
        return sfft.rfft2(x, s=shape, workers=-1)

    def corr(fx, fy):
        return sfft.irfft2(np.conj(fx) * fy, s=shape, workers=-1)[np.ix_(rows, cols)]

    ma = mask_a.astype(np.float64)
    mb = mask_b.astype(np.float64)
    a = np.where(mask_a, a, 0.0).astype(np.float64)
    b = np.where(mask_b, b, 0.0).astype(np.float64)
    f_a, f_b, f_ma, f_mb = fwd(a), fwd(b), fwd(ma), fwd(mb)
    cnt = np.maximum(np.round(corr(f_ma, f_mb)), 0.0)
    safe = np.maximum(cnt, 1.0)
    s_a = corr(f_a, f_mb)
    s_b = corr(f_ma, f_b)
    cov = corr(f_a, f_b) - s_a * s_b / safe
    var_a = np.maximum(corr(fwd(a * a), f_mb) - s_a * s_a / safe, 0.0)
    var_b = np.maximum(corr(f_ma, fwd(b * b)) - s_b * s_b / safe, 0.0)
    return cov, var_a, var_b, cnt


def _registration_peak(terms, min_count, pixel_m):
    """Find the best overlap-supported shift and check for other peaks in two dimensions."""
    cov = sum(t[0] for t in terms)
    var_a = sum(t[1] for t in terms)
    var_b = sum(t[2] for t in terms)
    cnt = sum(t[3] for t in terms)
    ok = cnt >= max(min_count, 0.3 * float(cnt.max()))
    if not ok.any():
        return None
    c = np.where(ok, cov / np.sqrt(np.maximum(var_a * var_b, 1e-9)), -np.inf)
    k_rows, k_cols = c.shape[0] // 2, c.shape[1] // 2
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)
    interior = (2 <= i < c.shape[0] - 2) and (1 <= j < c.shape[1] - 1)

    def vertex(y0, y1, y2):
        curv = y0 - 2.0 * y1 + y2
        if not np.isfinite(curv) or curv >= 0:
            return 0.0
        return float(np.clip(0.5 * (y0 - y2) / curv, -0.5, 0.5))

    d_row = i - k_rows + (vertex(c[i - 1, j], c[i, j], c[i + 1, j]) if 0 < i < c.shape[0] - 1 else 0.0)
    d_col = j - k_cols + (vertex(c[i, j - 1], c[i, j], c[i, j + 1]) if 0 < j < c.shape[1] - 1 else 0.0)
    profile = c[:, j][ok[:, j]]
    contrast = float(c[i, j] - profile.min()) if profile.size > 4 else 0.0

    # Compare distinct local maxima beyond the main smoothing footprint,
    # including alternatives on the search boundary.
    neighborhood = maximum_filter1d(maximum_filter1d(c, 3, axis=0), 3, axis=1)
    alternatives = ok & (c == neighborhood)
    peak_radius = max(1, int(math.ceil(2 * OFFSET_SMOOTH_M / pixel_m)))
    alternatives[max(0, i - peak_radius):i + peak_radius + 1,
                 max(0, j - peak_radius):j + peak_radius + 1] = False
    competitor = float(c[alternatives].max()) if alternatives.any() else None
    # A nearly flat ridge may have just one local maximum. Check all supported
    # shifts that imply a materially different boat-frame correction.
    rows, cols = np.ogrid[:c.shape[0], :c.shape[1]]
    far_forward = abs(rows - k_rows - d_row) * 0.5 * pixel_m > OFFSET_HALF_TOLERANCE_M
    far_across = abs(cols - k_cols - d_col) * 0.5 * pixel_m > OFFSET_HALF_TOLERANCE_ACROSS_M
    far = ok & (far_forward | far_across)
    distant = float(c[far].max()) if far.any() else None
    correlation = float(c[i, j])
    reason = None
    if correlation < OFFSET_MIN_CORRELATION:
        reason = "weak correlation"
    elif not interior:
        reason = "peak at the edge of the search range"
    elif competitor is not None and competitor >= OFFSET_MAX_COMPETING_RATIO * correlation:
        reason = "ambiguous correlation peaks"
    elif not (ok & far_forward).any() or not (ok & far_across).any():
        reason = "insufficient supported shifts to confirm the peak width"
    elif distant is not None and distant >= OFFSET_MAX_DISTANT_RATIO * correlation:
        reason = "broad correlation peak with poorly constrained offsets"
    elif contrast < 0.5 * correlation:
        reason = "indistinct along-track correlation peak"
    return {"row_shift": float(d_row), "col_shift": float(d_col), "correlation": correlation,
            "contrast": contrast, "competing_correlation": None if competitor is None else round(competitor, 3),
            "distant_correlation": None if distant is None else round(distant, 3),
            "rejection": reason}


def estimate_transducer_offset(products):
    """Estimate the effective survey alignment from reciprocal lines.

    Returns (forward_m, starboard_m, info); either value is None when it could not be
    measured reliably (no lines run in opposite directions, featureless seabed, ...).
    """
    info = {"method": "registration of lines run in opposite directions",
            "interpretation": "Effective survey alignment can include timing and navigation bias."}
    prods = [p for p in products.values() if p is not None]

    def fail(reason):
        info["status"] = reason
        return None, None, info

    if not prods:
        return fail("no data")
    hdg = np.concatenate([p["heading"] for p in prods])
    # principal survey axis (headings folded modulo 180 degrees)
    phi = 0.5 * math.atan2(float(np.sin(2.0 * hdg).sum()), float(np.cos(2.0 * hdg).sum()))
    sphi, cphi = math.sin(phi), math.cos(phi)
    cos_tol = math.cos(math.radians(OFFSET_HEADING_TOL_DEG))
    info["survey_axis_deg"] = round(math.degrees(phi) % 180.0, 1)

    # ---- working grids: rows along the survey axis, columns across it -------------------
    # four images: (lines run along / against the axis) x (looking to +across / -across)
    px = float(OFFSET_PIXEL_M)
    parts = []
    lo_s = lo_c = math.inf
    hi_s = hi_c = -math.inf
    n_dir = [0, 0]
    for p in prods:
        along = np.cos(p["heading"] - phi)
        direction = np.where(along >= cos_tol, 0, np.where(along <= -cos_tol, 1, -1))
        y = p["y_c"]
        j0 = int(np.searchsorted(y, max(1.5 * p["alt_median"], 3.0)))   # clear of the nadir strip
        kb = max(1, int(round(0.5 * px / p["dy"])))                     # range bins per half pixel
        nblk = (y.size - j0) // kb
        use = direction >= 0
        if nblk < 4 or not use.any():
            continue
        yb = y[j0:j0 + nblk * kb].reshape(nblk, kb).mean(axis=1)
        s0 = p["pe"] * sphi + p["pn"] * cphi
        c0 = p["pe"] * cphi - p["pn"] * sphi
        ds = p["ux"] * sphi + p["uy"] * cphi
        dc = p["ux"] * cphi - p["uy"] * sphi
        image = np.where(use, 2 * direction + (dc < 0), -1)
        for yy in (yb[0], yb[-1]):
            lo_s = min(lo_s, float((s0 + ds * yy)[use].min()))
            hi_s = max(hi_s, float((s0 + ds * yy)[use].max()))
            lo_c = min(lo_c, float((c0 + dc * yy)[use].min()))
            hi_c = max(hi_c, float((c0 + dc * yy)[use].max()))
        n_dir[0] += int((direction == 0).sum())
        n_dir[1] += int((direction == 1).sum())
        parts.append((p, image, j0, kb, nblk, yb, s0, c0, ds, dc))
    if not parts or min(n_dir) < 200:
        return fail("the survey has no lines run in opposite directions")
    px = max(px, math.sqrt(max(hi_s - lo_s, px) * max(hi_c - lo_c, px) / OFFSET_MAX_PIXELS))
    height = int(math.ceil((hi_s - lo_s) / px)) + 1
    width = int(math.ceil((hi_c - lo_c) / px)) + 1
    num = np.zeros((4, height * width))
    den = np.zeros((4, height * width))
    sample_counts = np.zeros((4, height * width), dtype=np.float32)
    for p, image, j0, kb, nblk, yb, s0, c0, ds, dc in parts:
        j1 = j0 + nblk * kb
        n = image.size
        for a in range(0, n, 16384):
            sl = slice(a, min(n, a + 16384))
            img_sel = image[sl]
            if not (img_sel >= 0).any():
                continue
            wm = p["wm"][sl, j0:j1]
            shape = (wm.shape[0], nblk, kb)
            observed = ((wm > 0) & (p["repair_share"][sl, j0:j1] <= np.float32(SUPPORT_TOLERANCE))).reshape(shape)
            g_blk = np.sum(p["wg"][sl, j0:j1].reshape(shape), axis=2, where=observed, dtype=np.float64)
            w_blk = np.sum(wm.reshape(shape), axis=2, where=observed, dtype=np.float64)
            n_blk = observed.sum(axis=2)
            row = np.floor((s0[sl, None] + ds[sl, None] * yb[None, :] - lo_s) / px).astype(np.int64)
            col = np.floor((c0[sl, None] + dc[sl, None] * yb[None, :] - lo_c) / px).astype(np.int64)
            flat = np.clip(row, 0, height - 1) * width + np.clip(col, 0, width - 1)
            for k in range(4):
                pick = img_sel == k
                if not pick.any():
                    continue
                f = flat[pick].ravel()
                base, top = int(f.min()), int(f.max()) + 1
                num[k, base:top] += np.bincount(f - base, weights=g_blk[pick].ravel())
                den[k, base:top] += np.bincount(f - base, weights=w_blk[pick].ravel())
                sample_counts[k, base:top] += np.bincount(f - base, weights=n_blk[pick].ravel())
    num = num.reshape(4, height, width)
    den = den.reshape(4, height, width)

    # ---- band-passed dB images --------------------------------------------------------------
    first = parts[0][0]
    nominal = (px / max(first["med_step"], 0.02)) * (px / first["dy"])
    mask = sample_counts.reshape(4, height, width) >= max(4.0, 0.2 * nominal)
    del sample_counts
    sig_lo = max(OFFSET_SMOOTH_M / px, 0.5)
    sig_hi = OFFSET_HIGHPASS_M / px
    band = np.zeros((4, height, width), dtype=np.float32)
    for k in range(4):
        m = mask[k].astype(np.float32)
        db = np.ones_like(num[k], dtype=np.float32)
        np.divide(num[k], den[k], out=db, where=mask[k])
        np.maximum(db, 1e-9, out=db)
        np.log10(db, out=db)
        db *= 10.0
        fine = gaussian_filter(db, sig_lo) / np.maximum(gaussian_filter(m, sig_lo), 1e-3)
        fine = np.where(mask[k], fine, 0.0)
        coarse = gaussian_filter(fine, sig_hi) / np.maximum(gaussian_filter(m, sig_hi), 1e-3)
        band[k] = np.where(mask[k], np.clip(fine - coarse, -8.0, 8.0), 0.0)
    del num, den
    looks = ((0, 2), (1, 3))                          # same look direction, opposite travel
    both = (mask[0] & mask[2]) | (mask[1] & mask[3])
    overlap_m2 = float(both.sum()) * px * px
    info.update({"pixel_m": round(px, 3), "overlap_m2": round(overlap_m2, 0)})
    if overlap_m2 < OFFSET_MIN_OVERLAP_M2:
        return fail("lines run in opposite directions do not overlap enough")

    # ---- registration ---------------------------------------------------------------------------
    k_rows = int(math.ceil(2.0 * OFFSET_MAX_M / px)) + 2
    k_cols = int(math.ceil(2.0 * OFFSET_MAX_ACROSS_M / px)) + 1
    min_px = OFFSET_MIN_OVERLAP_M2 / (px * px)

    def register(row_lo, row_hi, min_count):
        terms = []
        for ia, ib in looks:
            m_a = mask[ia].copy()
            m_a[:row_lo] = False
            m_a[row_hi:] = False
            terms.append(_ncc_terms(band[ia], m_a, band[ib], mask[ib], k_rows, k_cols))
        return _registration_peak(terms, min_count, px)

    peak = register(0, height, 0.5 * min_px)
    if peak is None:
        return fail("lines run in opposite directions do not overlap enough")
    forward = 0.5 * peak["row_shift"] * px
    starboard = 0.5 * peak["col_shift"] * px
    info.update({"forward_estimate_m": round(forward, 2), "starboard_estimate_m": round(starboard, 2),
                 "correlation": round(peak["correlation"], 3), "contrast": round(peak["contrast"], 3),
                 "competing_correlation": peak["competing_correlation"], "distant_correlation": peak["distant_correlation"]})
    if peak["rejection"]:
        return fail(peak["rejection"])

    # the two halves of the survey (split along its axis) must tell the same story
    cum = both.sum(axis=1).cumsum()
    mid = int(np.searchsorted(cum, 0.5 * cum[-1]))
    halves = [register(0, mid, 0.15 * min_px), register(mid, height, 0.15 * min_px)]
    if any(h is None for h in halves):
        return fail("offset could not be confirmed on both halves of the survey")
    half_fwd = [round(0.5 * h["row_shift"] * px, 2) for h in halves]
    half_stb = [round(0.5 * h["col_shift"] * px, 2) for h in halves]
    info.update({"half_forward_m": half_fwd, "half_starboard_m": half_stb,
                 "half_correlations": [round(h["correlation"], 3) for h in halves],
                 "half_competing_correlations": [h["competing_correlation"] for h in halves],
                 "half_distant_correlations": [h["distant_correlation"] for h in halves]})
    for i, half in enumerate(halves, 1):
        if half["rejection"]:
            return fail(f"{half['rejection']} in survey half {i}")
    if max(abs(h - forward) for h in half_fwd) > OFFSET_HALF_TOLERANCE_M:
        return fail(f"halves of the survey disagree ({half_fwd[0]:+.1f} / {half_fwd[1]:+.1f} m)")
    info["status"] = "ok"
    if max(abs(h - starboard) for h in half_stb) > OFFSET_HALF_TOLERANCE_ACROSS_M:
        info["status"] = "ok (sideways offset not consistent, 0 used)"
        starboard = None
    return forward, starboard, info


# =============================================================================
# OUTPUT
# =============================================================================

MIN_WEIGHT = 1e-18
SUPPORT_TOLERANCE = 0.01
SUPPORT_LABELS = {1: "Observed", 2: "Reconstructed", 3: "Mixed"}
SUPPORT_COLORS = {0: (0, 0, 0, 0), 1: (28, 128, 116, 255),
                  2: (218, 152, 50, 255), 3: (134, 96, 164, 255)}


def mosaic_block_db(accs, row0, col0, h, w, halo=0, with_support=False):
    """Backscatter (dB, NaN = no data), optionally paired with its observation classes."""
    sig = float(MOSAIC_SMOOTH_SIGMA_PX)
    pad = max(int(halo), int(math.ceil(3 * sig)) if sig > 0 else 0)
    sums = np.zeros((3 if with_support else 2, h + 2 * pad, w + 2 * pad), dtype=np.float32)
    any_data = False
    for acc in accs:
        if acc is None:
            continue
        *bands, has = acc.read(row0 - pad, col0 - pad, h + 2 * pad, w + 2 * pad, with_support)
        if has:
            for result, band in zip(sums, bands):
                result += band
            any_data = True
    if not any_data:
        return None
    num, den = sums[:2]
    covered = den > MIN_WEIGHT
    if with_support:
        repair_share = sums[2] / np.maximum(den, MIN_WEIGHT)
    if sig > 0:
        num = gaussian_filter(num, sig, mode="constant")
        den = gaussian_filter(den, sig, mode="constant")
        if with_support:
            smoothed = gaussian_filter(sums[2], sig, mode="constant") / np.maximum(den, MIN_WEIGHT)
            np.maximum(repair_share, smoothed, out=repair_share)
    out = np.full(num.shape, np.nan, dtype=np.float32)
    good = covered & (den > MIN_WEIGHT) & (num > 0) & np.isfinite(num) & np.isfinite(den)
    out[good] = 10.0 * np.log10(num[good] / den[good])
    extra = pad - int(halo)
    if extra > 0:
        out = out[extra:-extra, extra:-extra]
    if with_support:
        classes = np.zeros(good.shape, dtype=np.uint8)
        classes[good] = 3
        classes[good & (repair_share <= SUPPORT_TOLERANCE)] = 1
        classes[good & (repair_share >= 1.0 - SUPPORT_TOLERANCE)] = 2
        if extra > 0:
            classes = classes[extra:-extra, extra:-extra]
        return out, classes
    return out


def iter_blocks(grid):
    for r in range(0, grid.height, BLOCK):
        for c in range(0, grid.width, BLOCK):
            yield r, c, min(BLOCK, grid.height - r), min(BLOCK, grid.width - c)


def occupied_blocks(grid, accs):
    """Blocks of the output grid touched by any accumulator tile."""
    per = BLOCK // TILE
    keys = set()
    for acc in accs:
        if acc is not None:
            keys.update((ty // per, tx // per) for ty, tx in acc.tiles)
    return [(r, c, h, w) for r, c, h, w in iter_blocks(grid) if (r // BLOCK, c // BLOCK) in keys]


def mosaic_percentiles(grid, accs, percents):
    """dB percentiles of the mosaic (from a histogram) and the number of covered pixels."""
    edges = np.arange(-60.0, 60.0001, 0.05)
    hist = np.zeros(edges.size - 1, dtype=np.int64)
    for r, c, h, w in occupied_blocks(grid, accs):
        db = mosaic_block_db(accs, r, c, h, w)
        if db is None:
            continue
        v = db[np.isfinite(db)]
        if v.size:
            hist += np.histogram(np.clip(v, -59.99, 59.99), bins=edges)[0]
    total = int(hist.sum())
    if total == 0:
        raise ValueError("no sidescan pixels with usable intensity; no raster can be produced")
    cdf = np.cumsum(hist) / total
    centres = 0.5 * (edges[:-1] + edges[1:])
    return {p: float(centres[min(np.searchsorted(cdf, p / 100.0), centres.size - 1)]) for p in percents}, total


def stretch_limits(pct):
    """dB limits of the 8-bit output.

    The smallest range (at least STRETCH_MIN_RANGE_DB) that holds both tail percentiles
    while the median stays inside the STRETCH_MEDIAN_GREY band; within that freedom the
    median is put as near the darker end of the band as possible.
    """
    g_lo, g_hi = sorted(min(max(float(g), 0.05), 0.95) for g in np.atleast_1d(STRETCH_MEDIAN_GREY)[[0, -1]])
    p_lo, med, p_hi = pct[STRETCH_LOW_PCT], pct[50.0], pct[STRETCH_HIGH_PCT]
    span = max(p_hi - p_lo, float(STRETCH_MIN_RANGE_DB), (med - p_lo) / g_hi, (p_hi - med) / (1.0 - g_lo), 1.0)
    lo = min(max(med - g_lo * span, p_hi - span), p_lo)
    return lo, lo + span


def to_uint8(values, lo, hi):
    out = np.zeros(values.shape, dtype=np.uint8)
    ok = np.isfinite(values)
    scaled = (values[ok] - lo) * (254.0 / (hi - lo)) + 1.0
    out[ok] = np.clip(np.rint(scaled), 1, 255).astype(np.uint8)
    return out


def _open_geotiff(path, grid):
    return rasterio.open(
        path, "w", driver="GTiff", height=grid.height, width=grid.width, count=1,
        dtype="uint8", crs=grid.crs, transform=grid.transform, nodata=0,
        compress="lzw", predictor=2, tiled=True, blockxsize=BLOCK, blockysize=BLOCK,
        BIGTIFF="IF_SAFER")


def _add_overviews(path, grid, resampling=Resampling.average):
    levels = []
    f = 2
    while max(grid.width, grid.height) / f >= 256 and f <= 256:
        levels.append(f)
        f *= 2
    if not levels:
        return
    with rasterio.Env(COMPRESS_OVERVIEW="LZW", PREDICTOR_OVERVIEW="2"):
        with rasterio.open(path, "r+") as dst:
            dst.build_overviews(levels, resampling)
            dst.update_tags(ns="rio_overview", resampling=resampling.name)


def write_intensity(path, grid, accs, lo, hi, description, build_overviews=BUILD_OVERVIEWS, support_path=None):
    blocks = occupied_blocks(grid, accs)
    counts = np.zeros(4, dtype=np.int64)
    dst = support = None
    with ExitStack() as files:
        for r, c, h, w in _progress(blocks, f"  Writing {os.path.basename(path)}"):
            block = mosaic_block_db(accs, r, c, h, w, with_support=support_path is not None)
            if block is None:
                continue
            db = block[0] if support_path is not None else block
            if dst is None:
                if not np.isfinite(db).any():
                    continue
                dst = files.enter_context(_open_geotiff(path, grid))
                if support_path is not None:
                    support = files.enter_context(_open_geotiff(support_path, grid))
            window = Window(c, r, w, h)
            if support is not None:
                classes = block[1]
                support.write(classes, 1, window=window)
                counts += np.bincount(classes.ravel(), minlength=4)
            dst.write(to_uint8(db, lo, hi), 1, window=window)
        if dst is None:
            if support_path is not None:
                raise ValueError("no sidescan pixels with usable intensity")
            print(f"  No usable intensity for {path}; side raster skipped")
            return False
        if support is not None:
            support.write_colormap(1, SUPPORT_COLORS)
            support.set_band_description(1, "Observation support of merged intensity")
            support.update_tags(CLASS_LABELS=json.dumps(SUPPORT_LABELS), NODATA_CLASS="0",
                                OBSERVED_MAX_RECONSTRUCTION_SHARE=str(SUPPORT_TOLERANCE),
                                RECONSTRUCTED_MIN_RECONSTRUCTION_SHARE=str(1 - SUPPORT_TOLERANCE),
                                METHOD="Mosaic-weighted local repair share, including nadir extension and "
                                       "applied echo replacement. Smoothing carries repairs into neighbors "
                                       "and preserves local reconstruction. Gridding interpolates support "
                                       "between pings; the inferred share increases toward a missing endpoint.")
        dst.update_tags(
            SOURCE=description, STRETCH_LO_DB=f"{lo:.2f}", STRETCH_HI_DB=f"{hi:.2f}",
            UNITS="relative backscatter, linear in dB (1..255), 0 = nodata",
            RADIOMETRIC_REFERENCE="Survey-specific normalization")
    if build_overviews:
        _add_overviews(path, grid)
        if support_path:
            _add_overviews(support_path, grid, Resampling.nearest)
    print(f"  Wrote {path}")
    if support_path:
        print(f"  Wrote {support_path}")
        coverage = {"rendered_pixels": int(counts[1:].sum()),
                    "observed_pixels": int(counts[1]), "reconstructed_pixels": int(counts[2]),
                    "mixed_pixels": int(counts[3])}
        for key, value in list(coverage.items()):
            coverage[key.replace("_pixels", "_ha")] = value * grid.res ** 2 / 10000.0
        coverage["reconstruction_share_tolerance"] = SUPPORT_TOLERANCE
        return coverage
    return True


def texture_block(accs, r, c, h, w, radius):
    """Local standard deviation (dB) of the speckle-suppressed mosaic."""
    pre = float(TEXTURE_PRESMOOTH_PX)
    halo = radius + int(math.ceil(3 * pre)) + 1
    db = mosaic_block_db(accs, r, c, h, w, halo=halo)
    if db is None:
        return None
    valid = np.isfinite(db)
    if not valid.any():
        return None
    v = valid.astype(np.float32)
    x = np.where(valid, db, 0.0).astype(np.float32)
    if pre > 0:
        sv = gaussian_filter(v, pre, mode="constant")
        x = gaussian_filter(x, pre, mode="constant") / np.maximum(sv, 1e-3)
        x[~valid] = 0.0
    size = 2 * radius + 1
    cnt = uniform_filter(v, size, mode="constant")
    mean = uniform_filter(x * v, size, mode="constant") / np.maximum(cnt, 1e-6)
    msq = uniform_filter(x * x * v, size, mode="constant") / np.maximum(cnt, 1e-6)
    std = np.sqrt(np.maximum(msq - mean * mean, 0.0))
    std[(cnt < 0.5) | ~valid] = np.nan
    return std[halo:-halo, halo:-halo]


def write_texture(path, grid, accs, build_overviews=BUILD_OVERVIEWS):
    radius = max(1, int(round(0.5 * TEXTURE_WINDOW_M / grid.res)))
    blocks = occupied_blocks(grid, accs)
    stored = {}
    edges = np.arange(0.0, 20.0001, 0.01)
    hist = np.zeros(edges.size - 1, dtype=np.int64)
    for r, c, h, w in _progress(blocks, "  Texture analysis"):
        tex = texture_block(accs, r, c, h, w, radius)
        if tex is None or not np.isfinite(tex).any():
            continue
        stored[(r, c, h, w)] = tex.astype(np.float16)
        v = tex[np.isfinite(tex)]
        hist += np.histogram(np.clip(v, 0.0, 19.99), bins=edges)[0]
    total = hist.sum()
    if total == 0:
        print("  Texture: no data")
        return None
    cdf = np.cumsum(hist) / total
    lo = float(edges[np.searchsorted(cdf, 0.02)])
    hi = float(edges[min(np.searchsorted(cdf, 0.98) + 1, edges.size - 1)])
    if hi - lo < 0.1:
        hi = lo + 0.1
    with _open_geotiff(path, grid) as dst:
        for (r, c, h, w), tex in stored.items():
            dst.write(to_uint8(tex.astype(np.float32), lo, hi), 1, window=Window(c, r, w, h))
        dst.update_tags(
            SOURCE="local standard deviation of backscatter (dB)",
            WINDOW_M=f"{(2 * radius + 1) * grid.res:.2f}",
            STRETCH_LO_DB=f"{lo:.2f}", STRETCH_HI_DB=f"{hi:.2f}",
            UNITS="std-dev of dB (1..255), 0 = nodata; high = rough / patchy, low = smooth")
    if build_overviews:
        _add_overviews(path, grid)
    print(f"  Wrote {path}")
    return lo, hi


def write_metadata_csv(meta_dir, rec, depths, header, track, transformer, epsg, channels,
                       port_id, star_id, written_files=None):
    """Per-ping metadata in the layout the companion scripts expect."""
    import pandas as pd

    ping = np.flatnonzero((rec["state"] == 2) & (rec["dsize"] > 0))
    lat = rec["lat_i"][ping] * MAP_UNIT_TO_DEG
    lon = rec["lon_i"][ping] * MAP_UNIT_TO_DEG
    has = rec["has_pos"][ping] & ~((rec["lat_i"][ping] == 0) & (rec["lon_i"][ping] == 0))
    lat = np.where(has, lat, np.nan)
    lon = np.where(has, lon, np.nan)
    e = np.full(ping.size, np.nan)
    n = np.full(ping.size, np.nan)
    if has.any():
        e[has], n[has] = transformer.transform(lon[has], lat[has])
    t = rec["tms"][ping] / 1000.0
    nav = track.at(t)
    start = header.get("recorded_utc")
    ns = rec["n_samples"][ping]
    first = depths["first_m"][ping]
    last = depths["last_m"][ping]
    df = pd.DataFrame({
        "index": rec["off"][ping],
        "channel_id": rec["chan"][ping],
        "beam": rec["beam"][ping],
        "sequence_cnt": rec["seq"][ping],
        "time_s": np.round(t, 3),
        "lat": lat, "lon": lon, "e": np.round(e, 3), "n": np.round(n, 3),
        "utm_zone": epsg % 100,
        "inst_dep_m": np.round(depths["depth_m"][ping], 3),
        "drawn_dep_m": np.round(depths["drawn_m"][ping], 3),
        "min_range": np.round(first, 3),
        "max_range": np.round(last, 3),
        "ping_cnt": ns,
        "pixM": np.where(ns > 0, (last - first) / np.maximum(ns, 1), np.nan),
        "gain": rec["gain"][ping],
        "tempC": np.round(rec["temp"][ping], 3),
        "interrogation_id": rec["iid"][ping],
        "smooth_e": np.round(nav["e"], 3),
        "smooth_n": np.round(nav["n"], 3),
        "instr_heading": np.round(np.degrees(nav["heading"]) % 360.0, 2),
        "speed_ms": np.round(nav["speed"], 3),
        "son_offset": rec["son_off"][ping],
    })
    if start is not None:
        stamp = pd.to_datetime(start.replace(tzinfo=None)) + pd.to_timedelta(t, unit="s")
        df.insert(5, "date", stamp.strftime("%Y-%m-%d"))
        df.insert(6, "time", stamp.strftime("%H:%M:%S.%f"))
    os.makedirs(meta_dir, exist_ok=True)

    def write(frame, filename):
        path = os.path.join(meta_dir, filename)
        frame.to_csv(path, index=False)
        if written_files is not None:
            written_files.append(path)

    write(df, ALL_METADATA)
    for cid, side in ((port_id, "Port"), (star_id, "Starboard")):
        if cid is not None:
            write(df[df["channel_id"] == cid], SIDE_METADATA[side])
    dat = {
        "magic_number": RSD_HEADER_MAGIC,
        "format_version": header.get("format_version"),
        "channel_count": header.get("channel_count"),
        "unit_software_version": header.get("unit_software_version"),
        "unit_id_type": header.get("unit_id"),
        "unit_product_number": header.get("unit_product_number"),
        "date_time_of_recording": header.get("recording_gdate"),
        "recorded_utc": start.strftime("%Y-%m-%d %H:%M:%S") if start is not None else None,
    }
    write(pd.DataFrame([dat]), UNIT_METADATA)
    write(pd.DataFrame(list(channels.values())), CHANNEL_METADATA)
    print(f"  Wrote {os.path.join(meta_dir, ALL_METADATA)} ({len(df)} records)")


# =============================================================================
# DRIVER
# =============================================================================

def configured_settings():
    """Use any local CLI overrides from the configuration block."""
    return MosaicSettings(
        resolution_m=OUTPUT_RESOLUTION, write_side_rasters=WRITE_SIDE_RASTERS,
        write_texture=WRITE_TEXTURE, write_dem=WRITE_DEM, write_metadata_csv=WRITE_METADATA_CSV,
        build_overviews=BUILD_OVERVIEWS, altitude_source=ALTITUDE_SOURCE.lower(),
        swath_limit_m=SWATH_LIMIT_M, salinity_ppt=SALINITY_PPT,
        offset_forward_m=TRANSDUCER_OFFSET_FORWARD_M, offset_starboard_m=TRANSDUCER_OFFSET_STARBOARD_M,
        port_channel_id=PORT_CHANNEL_OVERRIDE_ID, starboard_channel_id=STAR_CHANNEL_OVERRIDE_ID,
        apply_destripe=APPLY_DESTRIPE, apply_speckle_filter=APPLY_SPECKLE_FILTER,
    )


def process_single_rsd(file_path, settings=None, output_root=None, on_stage=None):
    """Process one RSD and return the report. A stage callback receives human-readable text."""
    t_all = time.time()
    source = Path(file_path).expanduser()
    settings = configured_settings() if settings is None else settings
    plan = plan_outputs(source, output_root)
    print("=" * 60)
    print(f"Processing RSD: {source.stem}")
    print("=" * 60)
    report = {"file": source.name, "resolution_m": settings.resolution_m,
              "settings": asdict(settings), "metadata_files": []}
    with source.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        plan.processed_dir.mkdir(parents=True, exist_ok=True)
        return _process(mm, report, t_all, settings, plan, on_stage)


def _process(mm, report, t_all, settings, plan, on_stage):
    def stage(label):
        if on_stage is not None:
            on_stage(label)

    # ---- decode the file ------------------------------------------------------
    stage("Reading RSD records")
    header = read_rsd_header(mm)
    rec = scan_rsd_records(mm)
    depths = decode_depths(rec)
    channels = summarize_channels(rec, header)
    n_ping = int((rec["state"] == 2).sum())
    recorded = header.get("recorded_utc")
    print(f"  Unit product {header.get('unit_product_number')}, software "
          f"{header.get('unit_software_version')}, recorded "
          f"{recorded.strftime('%Y-%m-%d %H:%M:%S UTC') if recorded else 'unknown'}")
    print(f"  {n_ping} sonar records, {len(channels)} channels"
          + (f", {rec['n_resync']} resync events (damaged data skipped)" if rec["n_resync"] else ""))
    if header.get("header_crc_ok") is False:
        print("  WARNING: file header CRC mismatch")
    if not depths["zigzag"]:
        print(f"  NOTE: depth fields look unsigned in this file (odd fraction {depths['odd_fraction']:.2f})")
    for cid in sorted(channels):
        c = channels[cid]
        f0, f1 = c.get("start_freq_hz"), c.get("end_freq_hz")
        freq = f"{f0 / 1000:.0f}-{f1 / 1000:.0f} kHz" if f0 and f1 else "freq n/a"
        print(f"    channel {cid}: {c['beam_name']:<19s} {c['pings']:>7d} pings, {freq}, "
              f"{c['median_samples']} samples")
    port_id, star_id = select_side_channels(channels, settings.port_channel_id, settings.starboard_channel_id)
    if port_id is None and star_id is None:
        raise ValueError("no sidescan channels identified in this file; if one of the channels listed "
                         "above is sidescan, set PORT_CHANNEL_OVERRIDE_ID / STAR_CHANNEL_OVERRIDE_ID")
    print(f"  Sidescan channels: port={port_id}, starboard={star_id}")

    # ---- navigation -------------------------------------------------------------
    stage("Preparing navigation")
    ping = (rec["state"] == 2) & rec["has_pos"] & ~((rec["lat_i"] == 0) & (rec["lon_i"] == 0))
    lat = rec["lat_i"][ping] * MAP_UNIT_TO_DEG
    lon = rec["lon_i"][ping] * MAP_UNIT_TO_DEG
    sane = (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
    lat, lon = lat[sane], lon[sane]
    if lat.size < 10:
        raise ValueError("file contains no usable positions")
    epsg = determine_utm_epsg(lat, lon)
    crs = CRS.from_epsg(epsg)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    e, n = transformer.transform(lon, lat)
    t_nav = rec["tms"][ping][sane] / 1000.0

    side_ids = [c for c in (port_id, star_id) if c is not None]
    ref = (rec["state"] == 2) & (rec["chan"] == side_ids[0])
    ping_dt = float(np.median(np.diff(rec["tms"][ref]))) / 1000.0 if ref.sum() > 2 else 0.1
    ping_dt = min(max(ping_dt, 0.01), 2.0)
    pos_sigma = max(POSITION_SMOOTH_S / math.sqrt(12.0), 0.0)
    head_sigma = max(HEADING_SMOOTH_S / math.sqrt(12.0), pos_sigma, 0.3)
    track = Track(t_nav, np.asarray(e), np.asarray(n), pos_sigma, head_sigma)
    moving = track.speed[~track.in_gap]
    print(f"  Projection: EPSG:{epsg} (UTM zone {epsg % 100}{'N' if epsg < 32700 else 'S'})")
    print(f"  Navigation: ping interval {ping_dt * 1000:.0f} ms, median speed "
          f"{np.median(moving):.2f} m/s, smoothing {pos_sigma:.1f} s (position) / "
          f"{head_sigma:.1f} s (heading)"
          + (f", {track.n_rejected} position spikes removed" if track.n_rejected else ""))

    # ---- per-side geometry -------------------------------------------------------------
    sides = {}
    if port_id is not None:
        sides["Port"] = (prepare_side(mm, rec, depths, track, port_id, "Port",
                                      PORT_MAX_RANGE_OVERRIDE_M, PORT_RANGE_SCALE),
                         -1.0, PORT_HEADING_OFFSET_DEG, channels[port_id])
    if star_id is not None:
        sides["Starboard"] = (prepare_side(mm, rec, depths, track, star_id, "Starboard",
                                           STARBOARD_MAX_RANGE_OVERRIDE_M, STARBOARD_RANGE_SCALE),
                              1.0, STARBOARD_HEADING_OFFSET_DEG, channels[star_id])
    # ---- absorption ----------------------------------------------------------------------
    first_side = next(iter(sides.values()))
    info = first_side[3]
    temps = first_side[0]["temp"]
    temps = temps[np.isfinite(temps) & (temps > -2) & (temps < 45)]
    water_temp = float(np.median(temps)) if temps.size else 15.0
    f0, f1 = info.get("start_freq_hz"), info.get("end_freq_hz")
    freq_khz = 0.5 * (f0 + f1) / 1000.0 if f0 and f1 else None
    if ABSORPTION_COEFF is not None:
        alpha = float(ABSORPTION_COEFF)
        print(f"  Absorption: {alpha:.4f} dB/m (configured)")
    elif freq_khz:
        alpha = absorption_db_per_m(freq_khz, water_temp, settings.salinity_ppt)
        print(f"  Absorption: {alpha:.4f} dB/m ({freq_khz:.0f} kHz, {water_temp:.1f} C, "
              f"{settings.salinity_ppt:g} ppt)")
    else:
        alpha = 0.06
        print(f"  Absorption: {alpha:.4f} dB/m (frequency not in file; default)")
    report.update({
        "unit_product_number": header.get("unit_product_number"),
        "unit_software_version": header.get("unit_software_version"),
        "recorded_utc": recorded.strftime("%Y-%m-%d %H:%M:%S") if recorded else None,
        "epsg": epsg, "frequency_khz": freq_khz, "water_temp_c": round(water_temp, 2),
        "absorption_db_per_m": round(alpha, 5), "counts_per_db": round(COUNTS_PER_DB, 3),
        "radiometric_reference": "Survey-specific normalization. Fixed stretch controls display only.",
        "repair_settings": {"nadir_fill": NADIR_FILL, "nadir_margin_m": NADIR_MARGIN_M,
                            "nadir_smooth_m": NADIR_SMOOTH_M, "fill_dropouts": FILL_DROPOUTS,
                            "dropout_db": DROPOUT_DB, "fill_transient_shadows": FILL_TRANSIENT_SHADOWS,
                            "transient_db": TRANSIENT_DB, "transient_max_s": TRANSIENT_MAX_S,
                            "transient_min_length_m": TRANSIENT_MIN_LENGTH_M},
        "navigation": {"position_window_s": POSITION_SMOOTH_S, "heading_window_s": HEADING_SMOOTH_S,
                       "position_sigma_s": pos_sigma, "heading_sigma_s": head_sigma},
        "channels": channels,
        "depth_fields_zigzag": bool(depths["zigzag"]),
    })

    if settings.write_metadata_csv:
        stage("Writing metadata")
        try:
            write_metadata_csv(plan.meta_dir, rec, depths, header, track, transformer, epsg,
                               channels, port_id, star_id, report["metadata_files"])
        except Exception as exc:                      # metadata is a by-product; keep going
            report["metadata_warning"] = str(exc)
            print(f"  WARNING: could not write metadata CSV ({exc})")

    dem_soundings = None
    if settings.write_dem:
        stage("Reading depth soundings")
        dem_soundings = collect_dem_soundings(mm, rec, depths, channels, track, settings)

    # ---- process each side ------------------------------------------------------------------
    products = {}
    for name, (side, sign, hoff, cinfo) in sides.items():
        print(f"\n--- Processing {name} Side ---")
        stage(f"Processing {name.lower()} side")
        products[name] = compute_side(mm, rec, side, name, sign, hoff, cinfo, settings.resolution_m,
                                      alpha, report, settings)
    del rec
    if all(prod is None for prod in products.values()):
        raise ValueError("no side has enough usable pings after navigation, speed, range and altitude checks")

    # ---- where was the transducer? ------------------------------------------------------------
    print("\n--- Mosaicking ---")
    stage("Mosaicking")
    forward, starboard = settings.offset_forward_m, settings.offset_starboard_m
    offset_info = {"source": "configured"}
    forward_source = starboard_source = "configured"
    if forward is None or starboard is None:
        t_off = time.time()
        m_fwd, m_stb, offset_info = estimate_transducer_offset(products)
        offset_info["seconds"] = round(time.time() - t_off, 1)
        if m_fwd is None:
            offset_info["source"] = "not measurable"
            print(f"  Reciprocal-line registration could not establish an offset ({offset_info.get('status')}).")
        else:
            offset_info["source"] = "measured"
            print(f"  Effective survey offset from lines run in opposite directions "
                  f"(correlation {offset_info['correlation']:.2f}):\n"
                  f"    {m_fwd:+.2f} m forward (survey halves "
                  f"{' / '.join(f'{h:+.2f}' for h in offset_info['half_forward_m'])}), "
                  + (f"{m_stb:+.2f} m to starboard (halves "
                     f"{' / '.join(f'{h:+.2f}' for h in offset_info['half_starboard_m'])})"
                     if m_stb is not None else "sideways offset not measurable"))
        if forward is None:
            forward = m_fwd if m_fwd is not None else 0.0
            forward_source = "registered" if m_fwd is not None else "zero fallback"
        if starboard is None:
            starboard = m_stb if m_stb is not None else 0.0
            starboard_source = "registered" if m_stb is not None else "zero fallback"
    forward, starboard = float(forward), float(starboard)
    print(f"  Applying {forward:+.2f} m forward ({forward_source}) and "
          f"{starboard:+.2f} m starboard ({starboard_source}).")
    offset_info.update({"forward_m": round(forward, 3), "starboard_m": round(starboard, 3),
                        "forward_source": forward_source, "starboard_source": starboard_source})
    report["transducer_offset"] = offset_info

    grid = make_grid(products, forward, starboard, settings.resolution_m, crs)
    print(f"  Grid: {grid.width} x {grid.height} pixels at {settings.resolution_m * 100:.1f} cm")
    report.update({"grid_width": grid.width, "grid_height": grid.height})
    accs = {}
    for name in list(products):
        prod = products[name]
        accs[name] = None if prod is None else splat_side(prod, grid, forward, starboard)
        products[name] = None                        # release the waterfall of this side
        del prod
    live = [a for a in accs.values() if a is not None and a.tiles]
    if not live:
        raise ValueError("no sidescan data could be gridded")

    # ---- outputs ---------------------------------------------------------------------------------
    stage("Writing GeoTIFFs")
    print("\n--- Writing GeoTIFFs ---")
    probe = (0.5, 1.0, 2.0, 5.0, 25.0, 50.0, 75.0, 95.0, 98.0, 99.0, 99.5)
    pct, _ = mosaic_percentiles(grid, live, sorted(set(probe + (STRETCH_LOW_PCT, STRETCH_HIGH_PCT))))
    report["mosaic_db_percentiles"] = {f"{k:g}": round(v, 2) for k, v in pct.items()}
    if FIXED_STRETCH_LO is not None and FIXED_STRETCH_HI is not None:
        lo, hi = float(FIXED_STRETCH_LO), float(FIXED_STRETCH_HI)
        print(f"  Stretch: fixed {lo:.1f} .. {hi:.1f} dB")
    else:
        lo, hi = stretch_limits(pct)
        print("  Mosaic dB percentiles: " + ", ".join(f"{k:g}%={v:+.1f}" for k, v in pct.items()))
        grey = (pct[50.0] - lo) / (hi - lo)
        print(f"  Stretch: {lo:.1f} .. {hi:.1f} dB, median at {grey:.0%} grey")
    report["stretch_lo_db"] = round(lo, 2)
    report["stretch_hi_db"] = round(hi, 2)
    outputs = {"intensity": str(plan.intensity_path), "observation_support": str(plan.observation_support_path)}
    coverage = write_intensity(plan.intensity_path, grid, live, lo, hi, "merged port + starboard sidescan mosaic",
                               settings.build_overviews, support_path=plan.observation_support_path)
    report["coverage"] = coverage
    report["covered_ha"] = round(coverage["rendered_ha"], 3)
    print(f"  Rendered {coverage['rendered_ha']:.3f} ha "
          f"({coverage['observed_ha']:.3f} ha observed, {coverage['mixed_ha']:.3f} ha mixed, "
          f"{coverage['reconstructed_ha']:.3f} ha reconstructed)")
    if settings.write_side_rasters:
        for name, fname in SIDE_RASTERS.items():
            if accs.get(name) is not None and accs[name].tiles:
                path = plan.processed_dir / fname
                if write_intensity(path, grid, [accs[name]], lo, hi, f"{name.lower()} sidescan",
                                   settings.build_overviews):
                    outputs[fname] = str(path)
    if settings.write_texture:
        tex = write_texture(plan.texture_path, grid, live, settings.build_overviews)
        if tex:
            outputs["texture"] = str(plan.texture_path)
            report["texture_stretch_db"] = [round(tex[0], 3), round(tex[1], 3)]
    if settings.write_dem:
        if dem_soundings is None:
            report["dem_warning"] = "No traditional or down-imaging channel supplied usable depth soundings."
        else:
            stage("Writing bathymetric DEM")
            try:
                from mosaic_dem import write_depth_dem

                report["dem"] = write_depth_dem(plan.dem_path, crs=crs, survey=report["file"],
                                                build_overviews=settings.build_overviews, **dem_soundings)
                outputs["dem"] = str(plan.dem_path)
                print(f"  Wrote {plan.dem_path} ({report['dem']['soundings']:,} depth soundings)")
            except (ImportError, ValueError, OSError, rasterio.errors.RasterioError) as exc:
                report["dem_warning"] = str(exc)
        if "dem_warning" in report:
            print(f"  WARNING: DEM skipped. {report['dem_warning']}")
    report["outputs"] = outputs
    report["seconds"] = round(time.time() - t_all, 1)
    with plan.report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"Done in {time.time() - t_all:.0f} s. Output files saved to: {plan.processed_dir}")
    print("=" * 60)
    return report


# === Execution ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Garmin sidescan recordings to GeoTIFF mosaics.")
    parser.add_argument("--dem", action=argparse.BooleanOptionalAction, default=WRITE_DEM,
                        help="include a 5 m bathymetric depth GeoTIFF from downward soundings")
    parser.add_argument("paths", nargs="*", help="RSD files or folders containing recordings")
    args = parser.parse_intermixed_args()
    print("=" * 60)
    print("Garmin Sidescan Mosaic Generator")
    print("=" * 60)

    inputs = expand_inputs(args.paths) if args.paths else [RSD_FILE]
    missing = [p for p in inputs if not os.path.exists(p)]
    if missing or not inputs:
        for p in missing:
            print(f"Input RSD file does not exist: {p}")
        print("Set GARMIN_RSD_FILE environment variable, edit RSD_FILE in the script, "
              "or pass .RSD files / folders on the command line.")
        sys.exit(1)

    failed = 0
    settings = replace(configured_settings(), write_dem=args.dem)
    for path in inputs:
        try:
            process_single_rsd(path, settings=settings)
        except Exception as exc:
            failed += 1
            print(f"\nERROR processing {path}: {exc}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
