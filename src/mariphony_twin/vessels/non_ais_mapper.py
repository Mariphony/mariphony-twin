"""Non-AIS dark fleet mapper fusing AIS tracks with coastal passive acoustics.

Quantifies the spatial coastal noise gap (dB re 1 uPa^2/Hz) between AIS-only
vessel noise models and passive-acoustic-fused total vessel noise maps,
exporting regular lat-lon grids and GeoJSON FeatureCollections.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

EARTH_RADIUS_M: float = 6_371_000.0


class AisVesselTrack(BaseModel):
    """Known AIS-tracked vessel position and source characteristics.

    Parameters
    ----------
    vessel_id
        MMSI or vessel identifier.
    lat_deg
        WGS84 latitude in decimal degrees.
    lon_deg
        WGS84 longitude in decimal degrees.
    source_level_db
        Monopole spectral source level in dB re 1 uPa^2 m^2 / Hz.
    speed_knots
        Vessel speed over ground in knots.
    """

    model_config = ConfigDict(extra="forbid")

    vessel_id: str = Field(min_length=1)
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float = Field(ge=-180.0, le=180.0)
    source_level_db: float = Field(default=162.0, ge=80.0, le=230.0)
    speed_knots: float = Field(default=12.0, ge=0.0, le=60.0)


class AcousticBoatDetection(BaseModel):
    """Coastal passive-acoustic small-vessel / boat detection at a node.

    Parameters
    ----------
    node_id
        Acoustic receiver node identifier.
    lat_deg
        Receiver WGS84 latitude in decimal degrees.
    lon_deg
        Receiver WGS84 longitude in decimal degrees.
    received_psd_db
        Measured total band-averaged PSD in dB re 1 uPa^2 / Hz.
    detection_radius_m
        Effective coastal spatial attribution radius in meters.
    frequency_hz
        Center frequency of the vessel band in Hz.
    confidence
        Classifier confidence in [0.0, 1.0].
    """

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float = Field(ge=-180.0, le=180.0)
    received_psd_db: float = Field(ge=20.0, le=220.0)
    detection_radius_m: float = Field(default=5000.0, gt=0.0, le=100_000.0)
    frequency_hz: float = Field(default=250.0, gt=0.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class GridBounds(BaseModel):
    """Regular latitude-longitude evaluation grid specification.

    Parameters
    ----------
    min_lat, max_lat
        Latitude bounds in decimal degrees.
    min_lon, max_lon
        Longitude bounds in decimal degrees.
    nx, ny
        Number of grid cells along longitude (``nx``) and latitude (``ny``).
    """

    model_config = ConfigDict(extra="forbid")

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    nx: int = Field(default=20, ge=2, le=250)
    ny: int = Field(default=20, ge=2, le=250)

    @model_validator(mode="after")
    def _check_bounds(self) -> GridBounds:
        if self.max_lat <= self.min_lat or self.max_lon <= self.min_lon:
            msg = "max_lat must exceed min_lat and max_lon must exceed min_lon"
            raise ValueError(msg)
        return self


class NoiseGapResult(BaseModel):
    """Spatial coastal noise-gap output from AIS + acoustic fusion.

    Parameters
    ----------
    latitudes_deg
        1-D grid latitudes of length ``ny``.
    longitudes_deg
        1-D grid longitudes of length ``nx``.
    ais_only_psd_db
        2-D grid (``ny x nx``) of AIS-predicted PSD in dB re 1 uPa^2 / Hz.
    fused_total_psd_db
        2-D grid (``ny x nx``) of acoustic-fused total PSD in dB re 1 uPa^2 / Hz.
    noise_gap_db
        2-D grid (``ny x nx``) of unmapped dark-fleet delta (``fused - ais_only``) in dB.
    max_noise_gap_db
        Maximum spatial noise gap in dB.
    mean_noise_gap_db
        Mean spatial noise gap in dB.
    estimated_dark_fleet_fraction
        Fraction of total excess vessel acoustic intensity attributable to non-AIS craft.
    geojson
        GeoJSON ``FeatureCollection`` of grid cell centroids with noise-gap properties.
    """

    model_config = ConfigDict(extra="forbid")

    latitudes_deg: list[float]
    longitudes_deg: list[float]
    ais_only_psd_db: list[list[float]]
    fused_total_psd_db: list[list[float]]
    noise_gap_db: list[list[float]]
    max_noise_gap_db: float
    mean_noise_gap_db: float
    estimated_dark_fleet_fraction: float
    geojson: dict[str, Any]


def _haversine_grid_m(
    lat1_deg: float,
    lon1_deg: float,
    lat2_grid_deg: NDArray[np.float64],
    lon2_grid_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute great-circle distance in meters from a point to a 2-D lat/lon grid."""
    lat1 = math.radians(lat1_deg)
    lon1 = math.radians(lon1_deg)
    lat2 = np.radians(lat2_grid_deg)
    lon2 = np.radians(lon2_grid_deg)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return np.asarray(EARTH_RADIUS_M * c, dtype=np.float64)


def _haversine_point_m(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    lat1, lon1 = math.radians(lat1_deg), math.radians(lon1_deg)
    lat2, lon2 = math.radians(lat2_deg), math.radians(lon2_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_M * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def _coastal_transmission_loss_db(
    distance_m: NDArray[np.float64] | float,
    absorption_db_per_km: float = 0.015,
) -> NDArray[np.float64] | float:
    """Practical coastal spreading (15*log10(R)) plus linear absorption."""
    if isinstance(distance_m, np.ndarray):
        r = np.maximum(25.0, distance_m)
        return 15.0 * np.log10(r) + absorption_db_per_km * (r / 1000.0)
    r_scalar = max(25.0, distance_m)
    return 15.0 * math.log10(r_scalar) + absorption_db_per_km * (r_scalar / 1000.0)


def map_non_ais_noise_gap(
    ais_tracks: list[AisVesselTrack],
    acoustic_detections: list[AcousticBoatDetection],
    grid_bounds: GridBounds,
    ambient_baseline_db: float = 65.0,
) -> NoiseGapResult:
    """Fuse AIS tracks and passive-acoustic detections to map the non-AIS noise gap.

    Parameters
    ----------
    ais_tracks
        Known AIS-broadcasting vessels in the domain.
    acoustic_detections
        Passive-acoustic small-vessel detections from coastal hydrophone nodes.
    grid_bounds
        Regular lat-lon grid specification.
    ambient_baseline_db
        Natural background ambient PSD in dB re 1 uPa^2 / Hz.

    Returns
    -------
    NoiseGapResult
        AIS-only grid, acoustic-fused grid, dB noise gap, dark-fleet fraction,
        and GeoJSON FeatureCollection.
    """
    lats = np.linspace(grid_bounds.min_lat, grid_bounds.max_lat, grid_bounds.ny, dtype=np.float64)
    lons = np.linspace(grid_bounds.min_lon, grid_bounds.max_lon, grid_bounds.nx, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    ambient_intensity = 10.0 ** (ambient_baseline_db / 10.0)
    ais_intensity_grid = np.full_like(lat_grid, ambient_intensity, dtype=np.float64)

    for vessel in ais_tracks:
        dist_m = _haversine_grid_m(vessel.lat_deg, vessel.lon_deg, lat_grid, lon_grid)
        tl_db = _coastal_transmission_loss_db(dist_m)
        rl_db = vessel.source_level_db - tl_db
        ais_intensity_grid += 10.0 ** (rl_db / 10.0)

    dark_intensity_weighted = np.zeros_like(lat_grid, dtype=np.float64)
    dark_weight_sum = np.zeros_like(lat_grid, dtype=np.float64)
    for det in acoustic_detections:
        # Evaluate AIS-only predicted intensity at the hydrophone node
        ais_at_node = ambient_intensity
        for vessel in ais_tracks:
            d_m = _haversine_point_m(vessel.lat_deg, vessel.lon_deg, det.lat_deg, det.lon_deg)
            tl = float(_coastal_transmission_loss_db(d_m))
            ais_at_node += 10.0 ** ((vessel.source_level_db - tl) / 10.0)

        measured_intensity = 10.0 ** (det.received_psd_db / 10.0)
        excess_intensity = max(0.0, measured_intensity - ais_at_node) * det.confidence

        if excess_intensity > 0.0:
            dist_to_cell = _haversine_grid_m(det.lat_deg, det.lon_deg, lat_grid, lon_grid)
            sigma = det.detection_radius_m
            spatial_weight = np.exp(-0.5 * (dist_to_cell / sigma) ** 2)
            dark_intensity_weighted += excess_intensity * spatial_weight
            dark_weight_sum += spatial_weight

    # Normalize overlapping detection kernels so co-located hydrophones do not N-count intensity
    dark_intensity_grid = dark_intensity_weighted / np.maximum(1.0, dark_weight_sum)

    fused_intensity_grid = ais_intensity_grid + dark_intensity_grid
    ais_only_db = 10.0 * np.log10(ais_intensity_grid)
    fused_total_db = 10.0 * np.log10(fused_intensity_grid)
    noise_gap_db = np.maximum(0.0, fused_total_db - ais_only_db)

    excess_ais = float(np.sum(np.maximum(0.0, ais_intensity_grid - ambient_intensity)))
    excess_dark = float(np.sum(dark_intensity_grid))
    total_vessel_excess = excess_ais + excess_dark
    dark_fraction = (excess_dark / total_vessel_excess) if total_vessel_excess > 0.0 else 0.0

    features: list[dict[str, Any]] = []
    for iy in range(grid_bounds.ny):
        for ix in range(grid_bounds.nx):
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(float(lons[ix]), 6), round(float(lats[iy]), 6)],
                    },
                    "properties": {
                        "ais_only_psd_db": round(float(ais_only_db[iy, ix]), 3),
                        "fused_total_psd_db": round(float(fused_total_db[iy, ix]), 3),
                        "noise_gap_db": round(float(noise_gap_db[iy, ix]), 3),
                    },
                }
            )

    return NoiseGapResult(
        latitudes_deg=[float(x) for x in lats],
        longitudes_deg=[float(x) for x in lons],
        ais_only_psd_db=[[round(float(v), 3) for v in row] for row in ais_only_db],
        fused_total_psd_db=[[round(float(v), 3) for v in row] for row in fused_total_db],
        noise_gap_db=[[round(float(v), 3) for v in row] for row in noise_gap_db],
        max_noise_gap_db=round(float(np.max(noise_gap_db)), 3),
        mean_noise_gap_db=round(float(np.mean(noise_gap_db)), 3),
        estimated_dark_fleet_fraction=round(dark_fraction, 6),
        geojson={"type": "FeatureCollection", "features": features},
    )
