"""Emerging ocean industry acoustic source-level and spatial propagation models.

Delegates seawater sound speed, pH-aware Francois-Garrison absorption, and
spherical-wave particle motion to ``mariphony-physics``.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

import numpy as np
from mariphony_physics.particle_motion import (
    spherical_wave_particle_acceleration,
    spherical_wave_particle_velocity,
)
from mariphony_physics.seawater import sound_absorption_db_per_km, sound_speed_m_s
from pydantic import BaseModel, ConfigDict, Field

SEAWATER_DENSITY_KG_M3: float = 1025.0


class SeawaterEnvironment(BaseModel):
    """Oceanographic state for acoustic propagation.

    Parameters
    ----------
    temperature_c
        Seawater temperature in degrees Celsius.
    salinity_psu
        Practical salinity in PSU.
    depth_m
        Receiver/propagation depth in meters.
    ph
        Seawater pH (total scale) for boric-acid absorption.
    """

    model_config = ConfigDict(extra="forbid")

    temperature_c: float = Field(default=4.0, ge=-2.0, le=22.0)
    salinity_psu: float = Field(default=34.5, ge=30.0, le=35.0)
    depth_m: float = Field(default=100.0, ge=0.0, le=8000.0)
    ph: float = Field(default=8.05, ge=6.5, le=8.5)


class DeepSeaMiningSource(BaseModel):
    """Polymetallic nodule mining acoustic source (collector + riser + dewatering plume)."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["deep_sea_mining"] = "deep_sea_mining"
    collector_sl_db: float = Field(default=188.0, ge=120.0, le=230.0)
    riser_pipe_sl_db: float = Field(default=176.0, ge=100.0, le=220.0)
    dewatering_plume_sl_db: float = Field(default=172.0, ge=100.0, le=220.0)
    collector_depth_m: float = Field(default=4000.0, ge=500.0, le=6500.0)
    plume_depth_m: float = Field(default=1200.0, ge=100.0, le=4000.0)
    frequency_hz: float = Field(default=400.0, ge=20.0, le=50_000.0)

    def effective_source_contributions(self) -> list[tuple[float, float]]:
        """Return ``(source_level_db, source_depth_m)`` tuples for all sub-sources."""
        riser_depth_m = 0.5 * (self.collector_depth_m + self.plume_depth_m)
        return [
            (self.collector_sl_db, self.collector_depth_m),
            (self.riser_pipe_sl_db, riser_depth_m),
            (self.dewatering_plume_sl_db, self.plume_depth_m),
        ]


class FloatingOffshoreWindSource(BaseModel):
    """Floating offshore wind turbine structural vibration + stochastic mooring-line snaps."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["floating_offshore_wind"] = "floating_offshore_wind"
    turbine_power_mw: float = Field(default=15.0, ge=1.0, le=30.0)
    continuous_sl_db: float = Field(default=166.0, ge=110.0, le=210.0)
    mooring_snap_sl_db: float = Field(default=204.0, ge=140.0, le=240.0)
    snap_probability: float = Field(default=0.05, ge=0.0, le=1.0)
    source_depth_m: float = Field(default=35.0, ge=5.0, le=300.0)
    frequency_hz: float = Field(default=120.0, ge=10.0, le=10_000.0)
    seed: int = Field(default=42)

    def effective_source_contributions(self) -> list[tuple[float, float]]:
        """Return continuous turbine + stochastic mooring-line snap contributions."""
        rng = np.random.default_rng(self.seed)
        # Scale continuous SL slightly with turbine rating relative to 15 MW reference
        rated_sl = self.continuous_sl_db + 10.0 * math.log10(self.turbine_power_mw / 15.0)
        contribs: list[tuple[float, float]] = [(rated_sl, self.source_depth_m)]
        if rng.random() < self.snap_probability:
            contribs.append((self.mooring_snap_sl_db, self.source_depth_m + 40.0))
        return contribs


class AquacultureDeterrentSource(BaseModel):
    """Aquaculture acoustic deterrent device (ADD) and service vessel noise."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["aquaculture_deterrent"] = "aquaculture_deterrent"
    add_sl_db: float = Field(default=192.0, ge=130.0, le=225.0)
    duty_cycle: float = Field(default=0.25, gt=0.0, le=1.0)
    service_boat_sl_db: float = Field(default=164.0, ge=110.0, le=205.0)
    num_pens: int = Field(default=4, ge=1, le=50)
    source_depth_m: float = Field(default=10.0, ge=1.0, le=100.0)
    frequency_hz: float = Field(default=10_000.0, ge=500.0, le=50_000.0)

    def effective_source_contributions(self) -> list[tuple[float, float]]:
        """Return duty-cycled ADD array + service boat source levels."""
        array_add_sl = self.add_sl_db + 10.0 * math.log10(self.num_pens * self.duty_cycle)
        return [
            (array_add_sl, self.source_depth_m),
            (self.service_boat_sl_db, 3.0),
        ]


class AutonomousMarineDroneSource(BaseModel):
    """AUV / USV propulsion and active sonar footprint model."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["autonomous_marine_drone"] = "autonomous_marine_drone"
    propulsion_sl_db: float = Field(default=152.0, ge=100.0, le=195.0)
    active_sonar_sl_db: float = Field(default=210.0, ge=140.0, le=245.0)
    sonar_duty_cycle: float = Field(default=0.10, ge=0.0, le=1.0)
    source_depth_m: float = Field(default=50.0, ge=0.5, le=6000.0)
    frequency_hz: float = Field(default=50_000.0, ge=200.0, le=400_000.0)

    def effective_source_contributions(self) -> list[tuple[float, float]]:
        """Return propulsion and optional duty-cycled active sonar contributions."""
        contribs: list[tuple[float, float]] = [(self.propulsion_sl_db, self.source_depth_m)]
        if self.sonar_duty_cycle > 0.0:
            sonar_avg_sl = self.active_sonar_sl_db + 10.0 * math.log10(self.sonar_duty_cycle)
            contribs.append((sonar_avg_sl, self.source_depth_m))
        return contribs


EmergingSource = Annotated[
    DeepSeaMiningSource
    | FloatingOffshoreWindSource
    | AquacultureDeterrentSource
    | AutonomousMarineDroneSource,
    Field(discriminator="source_type"),
]


class RadialFootprintPoint(BaseModel):
    """Acoustic pressure and particle-motion level at a given horizontal range."""

    model_config = ConfigDict(extra="forbid")

    range_m: float
    spl_db: float
    particle_velocity_m_s: float
    particle_accel_db: float


class SourceFootprintResult(BaseModel):
    """Spatial propagation footprint and radial profile for an emerging source."""

    model_config = ConfigDict(extra="forbid")

    source_type: str
    frequency_hz: float
    sound_speed_m_s: float
    absorption_db_per_km: float
    radial_profile: list[RadialFootprintPoint]
    geojson: dict[str, Any]


def _safe_absorption_db_per_km(env: SeawaterEnvironment, frequency_hz: float) -> float:
    """Call mariphony-physics Francois-Garrison absorption within its validated range."""
    fg_depth = min(env.depth_m, 3500.0)
    if frequency_hz < 200.0:
        alpha_200 = sound_absorption_db_per_km(
            temperature_c=env.temperature_c,
            salinity_psu=env.salinity_psu,
            depth_m=fg_depth,
            frequency_hz=200.0,
            ph=env.ph,
        )
        # Include boric-acid relaxation denominator factor (f1^2 + f^2)
        f_khz = frequency_hz / 1000.0
        t_k = env.temperature_c + 273.0
        f1 = 2.8 * math.sqrt(env.salinity_psu / 35.0) * (10.0 ** (4.0 - 1245.0 / t_k))
        scale = ((f_khz / 0.2) ** 2) * ((f1 * f1 + 0.04) / (f1 * f1 + f_khz * f_khz))
        return float(alpha_200 * scale)
    return float(
        sound_absorption_db_per_km(
            temperature_c=env.temperature_c,
            salinity_psu=env.salinity_psu,
            depth_m=fg_depth,
            frequency_hz=min(frequency_hz, 500_000.0),
            ph=env.ph,
        )
    )


def _circle_polygon_coords(
    center_lat_deg: float, center_lon_deg: float, radius_m: float, n_pts: int = 36
) -> list[list[float]]:
    """Build a closed GeoJSON polygon ring around a WGS84 center."""
    earth_r = 6_371_000.0
    lat_rad = math.radians(center_lat_deg)
    ring: list[list[float]] = []
    for k in range(n_pts + 1):
        theta = 2.0 * math.pi * (k % n_pts) / n_pts
        d_lat = (radius_m * math.cos(theta)) / earth_r
        d_lon = (radius_m * math.sin(theta)) / (earth_r * max(1e-6, math.cos(lat_rad)))
        ring.append(
            [
                round(center_lon_deg + math.degrees(d_lon), 6),
                round(center_lat_deg + math.degrees(d_lat), 6),
            ]
        )
    return ring


def simulate_source_footprint(
    source: EmergingSource,
    env: SeawaterEnvironment | None = None,
    ranges_m: list[float] | None = None,
    origin_lat_deg: float = 14.5,
    origin_lon_deg: float = -125.0,
    spreading_exponent: float = 18.0,
) -> SourceFootprintResult:
    """Simulate spatial SPL and particle-motion footprint for an emerging ocean source.

    Parameters
    ----------
    source
        Configured emerging ocean noise source model.
    env
        Seawater environment; defaults to deep/temperate ocean conditions.
    ranges_m
        Horizontal ranges in meters to evaluate.
    origin_lat_deg, origin_lon_deg
        WGS84 coordinates of the source center for GeoJSON output.
    spreading_exponent
        Geometric spreading factor (20.0 spherical, 15.0 practical, 18.0 mixed).

    Returns
    -------
    SourceFootprintResult
        Sound speed, absorption, radial SPL/particle-motion profile, and GeoJSON rings.
    """
    ocean = env or SeawaterEnvironment()
    eval_ranges = ranges_m or [10.0, 50.0, 100.0, 500.0, 1000.0, 2500.0, 5000.0, 10_000.0, 25_000.0]

    c_m_s = float(
        sound_speed_m_s(
            temperature_c=ocean.temperature_c,
            salinity_psu=ocean.salinity_psu,
            depth_m=ocean.depth_m,
        )
    )
    alpha_db_km = _safe_absorption_db_per_km(ocean, source.frequency_hz)
    contribs = source.effective_source_contributions()

    profile: list[RadialFootprintPoint] = []
    features: list[dict[str, Any]] = []

    for r_horiz in eval_ranges:
        if r_horiz <= 0.0:
            msg = "All evaluation ranges must be strictly positive"
            raise ValueError(msg)

        total_intensity = 0.0
        u_sq_sum = 0.0
        a_sq_sum = 0.0
        for sl_db, src_depth in contribs:
            slant_r = math.sqrt(r_horiz**2 + (ocean.depth_m - src_depth) ** 2)
            slant_r = max(1.0, slant_r)
            tl_db = spreading_exponent * math.log10(slant_r) + alpha_db_km * (slant_r / 1000.0)
            rl_db = sl_db - tl_db
            total_intensity += 10.0 ** (rl_db / 10.0)

            p_i_pa = (10.0 ** (rl_db / 20.0)) * 1e-6
            u_i = spherical_wave_particle_velocity(
                pressure_phasor_pa=complex(p_i_pa, 0.0),
                frequency_hz=source.frequency_hz,
                radius_m=slant_r,
                density_kg_m3=SEAWATER_DENSITY_KG_M3,
                sound_speed_m_s=c_m_s,
            )
            a_i = spherical_wave_particle_acceleration(
                pressure_phasor_pa=complex(p_i_pa, 0.0),
                frequency_hz=source.frequency_hz,
                radius_m=slant_r,
                density_kg_m3=SEAWATER_DENSITY_KG_M3,
                sound_speed_m_s=c_m_s,
            )
            u_sq_sum += float(np.sum(np.abs(u_i) ** 2))
            a_sq_sum += float(np.sum(np.abs(a_i) ** 2))

        spl_db = 10.0 * math.log10(max(1e-30, total_intensity))
        u_mag = math.sqrt(u_sq_sum)
        a_mag = math.sqrt(a_sq_sum)
        # Particle acceleration in dB re 1 um/s^2 (1 m/s^2 = 1e6 um/s^2)
        accel_db = 20.0 * math.log10(max(1e-30, a_mag * 1e6))

        profile.append(
            RadialFootprintPoint(
                range_m=r_horiz,
                spl_db=round(spl_db, 3),
                particle_velocity_m_s=u_mag,
                particle_accel_db=round(accel_db, 3),
            )
        )
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        _circle_polygon_coords(origin_lat_deg, origin_lon_deg, r_horiz)
                    ],
                },
                "properties": {
                    "range_m": r_horiz,
                    "spl_db": round(spl_db, 3),
                    "particle_accel_db": round(accel_db, 3),
                },
            }
        )

    return SourceFootprintResult(
        source_type=source.source_type,
        frequency_hz=source.frequency_hz,
        sound_speed_m_s=round(c_m_s, 3),
        absorption_db_per_km=round(alpha_db_km, 6),
        radial_profile=profile,
        geojson={"type": "FeatureCollection", "features": features},
    )
