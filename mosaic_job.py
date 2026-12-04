"""Settings and output paths shared by the mosaic processor and its desktop UI."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class MosaicSettings:
    resolution_m: float = 0.05
    write_side_rasters: bool = True
    write_texture: bool = True
    write_metadata_csv: bool = True
    build_overviews: bool = True
    altitude_source: str = "auto"
    swath_limit_m: Optional[float] = None
    salinity_ppt: float = 15.0
    offset_forward_m: Optional[float] = None
    offset_starboard_m: Optional[float] = None
    port_channel_id: Optional[int] = None
    starboard_channel_id: Optional[int] = None
    apply_destripe: bool = True
    apply_speckle_filter: bool = True
    write_dem: bool = False

    def __post_init__(self):
        for key in ("write_side_rasters", "write_texture", "write_metadata_csv", "build_overviews",
                    "apply_destripe", "apply_speckle_filter", "write_dem"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be true or false")
        for key in ("resolution_m", "salinity_ppt", "swath_limit_m", "offset_forward_m", "offset_starboard_m"):
            value = getattr(self, key)
            if value is None and key not in ("resolution_m", "salinity_ppt"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if self.resolution_m <= 0:
            raise ValueError("Pixel size must be greater than zero")
        if self.swath_limit_m is not None and self.swath_limit_m <= 0:
            raise ValueError("Swath limit must be greater than zero")
        if self.salinity_ppt < 0:
            raise ValueError("Salinity must be zero or greater")
        if self.altitude_source not in ("auto", "recorded", "sidescan"):
            raise ValueError("Altitude source must be auto, recorded, or sidescan")
        for channel_id in (self.port_channel_id, self.starboard_channel_id):
            if channel_id is not None and (type(channel_id) is not int or channel_id < 0):
                raise ValueError("Channel IDs must be non-negative integers")
        if self.port_channel_id is not None and self.port_channel_id == self.starboard_channel_id:
            raise ValueError("Port and starboard must use different channel IDs")


SIDE_RASTERS = {"Port": "port_intensity.tif", "Starboard": "star_intensity.tif"}
SIDE_METADATA = {"Port": "B002_ss_port_meta.csv", "Starboard": "B003_ss_star_meta.csv"}
ALL_METADATA = "All-Garmin-Sonar-MetaData.csv"
UNIT_METADATA = "DAT_meta.csv"
CHANNEL_METADATA = "channels.csv"


@dataclass(frozen=True)
class OutputPlan:
    base_dir: Path

    @property
    def processed_dir(self):
        return self.base_dir / "processed"

    @property
    def meta_dir(self):
        return self.base_dir / "meta"

    @property
    def report_path(self):
        return self.processed_dir / "mosaic_report.json"

    @property
    def intensity_path(self):
        return self.processed_dir / "intensity.tif"

    @property
    def observation_support_path(self):
        return self.processed_dir / "observation_support.tif"

    @property
    def texture_path(self):
        return self.processed_dir / "texture.tif"

    @property
    def dem_path(self):
        return self.processed_dir / "dem.tif"

    def expected_files(self, settings, *, port=True, starboard=True):
        """List potential products, including those that depend on available data."""
        paths = [self.intensity_path, self.observation_support_path, self.report_path]
        sides = [name for name, available in (("Port", port), ("Starboard", starboard)) if available]
        if settings.write_side_rasters:
            paths.extend(self.processed_dir / SIDE_RASTERS[name] for name in sides)
        if settings.write_texture:
            paths.append(self.texture_path)
        if settings.write_dem:
            paths.append(self.dem_path)
        if settings.write_metadata_csv:
            paths.extend(self.meta_dir / name for name in (ALL_METADATA, UNIT_METADATA, CHANNEL_METADATA))
            paths.extend(self.meta_dir / SIDE_METADATA[name] for name in sides)
        return tuple(paths)


def plan_outputs(input_path, output_root=None):
    """Plan paths without creating directories or opening the recording."""
    source = Path(input_path).expanduser().absolute()
    parent = source.parent if output_root is None else Path(output_root).expanduser().absolute()
    return OutputPlan(parent / f"garmin_output_{source.stem}")


def expand_inputs(paths):
    """Expand each folder to its immediate RSD files in filename order."""
    files = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() == ".rsd" and p.is_file()))
        else:
            files.append(path)
    return files
