"""FastAPI service for mariphony-twin (port 8003)."""

from __future__ import annotations

import os
from typing import Literal

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from mariphony_twin.ecology.multi_stressor import (
    MultiStressorCascadeResult,
    MultiStressorRequest,
    simulate_multi_stressor_cascade,
)
from mariphony_twin.ecology.pcod import PcodRequest, PcodResult, simulate_pcod
from mariphony_twin.ecology.sensitivity import (
    PcodSensitivityRequest,
    PcodSensitivityResult,
    compute_pcod_sobol_sensitivity,
)
from mariphony_twin.sources.emerging_noise import (
    EmergingSource,
    SeawaterEnvironment,
    SourceFootprintResult,
    simulate_source_footprint,
)
from mariphony_twin.vessels.non_ais_mapper import (
    AcousticBoatDetection,
    AisVesselTrack,
    GridBounds,
    NoiseGapResult,
    map_non_ais_noise_gap,
)


def _parse_cors_origins() -> list[str]:
    """Read comma-separated CORS origins from ``MARIPHONY_CORS_ORIGINS``."""
    raw = os.getenv(
        "MARIPHONY_CORS_ORIGINS",
        os.getenv("MARIPHONY_TWIN_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"),
    )
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


app = FastAPI(
    title="Mariphony Ocean Acoustic Digital Twin API",
    version="0.2.0",
    description=(
        "Non-AIS dark-fleet mapping, emerging ocean noise propagation (analytical & 2D ray-trace), "
        "PCoD bioenergetics + Sobol sensitivity, and multi-stressor trophic cascade simulation."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class NonAisGapRequest(BaseModel):
    """Request payload for ``POST /v1/vessels/non-ais-gap``."""

    model_config = ConfigDict(extra="forbid")

    ais_tracks: list[AisVesselTrack] = Field(default_factory=list)
    acoustic_detections: list[AcousticBoatDetection] = Field(default_factory=list)
    grid_bounds: GridBounds
    ambient_baseline_db: float = Field(default=65.0, ge=20.0, le=120.0)


class SourceFootprintRequest(BaseModel):
    """Request payload for ``POST /v1/sources/footprint``."""

    model_config = ConfigDict(extra="forbid")

    source: EmergingSource
    environment: SeawaterEnvironment = Field(default_factory=SeawaterEnvironment)
    ranges_m: list[float] | None = None
    origin_lat_deg: float = Field(default=14.5, ge=-90.0, le=90.0)
    origin_lon_deg: float = Field(default=-125.0, ge=-180.0, le=180.0)
    spreading_exponent: float = Field(default=18.0, ge=10.0, le=25.0)
    propagation_mode: Literal["analytical", "ray_trace"] = "analytical"
    sound_speed_profile: Literal["munk", "thermocline", "isovelocity"] = "munk"
    bathymetry_ranges_m: list[float] | None = None
    bathymetry_depths_m: list[float] | None = None


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok", "service": "mariphony-twin"}


@app.post("/v1/vessels/non-ais-gap", response_model=NoiseGapResult)
def post_non_ais_gap(payload: NonAisGapRequest) -> NoiseGapResult:
    """Fuse AIS tracks and passive acoustics to map the coastal non-AIS noise gap."""
    return map_non_ais_noise_gap(
        ais_tracks=payload.ais_tracks,
        acoustic_detections=payload.acoustic_detections,
        grid_bounds=payload.grid_bounds,
        ambient_baseline_db=payload.ambient_baseline_db,
    )


@app.post("/v1/sources/footprint", response_model=SourceFootprintResult)
def post_source_footprint(payload: SourceFootprintRequest) -> SourceFootprintResult:
    """Compute GeoJSON and radial SPL/particle-motion profile for an emerging source."""
    return simulate_source_footprint(
        source=payload.source,
        env=payload.environment,
        ranges_m=payload.ranges_m,
        origin_lat_deg=payload.origin_lat_deg,
        origin_lon_deg=payload.origin_lon_deg,
        spreading_exponent=payload.spreading_exponent,
        propagation_mode=payload.propagation_mode,
        sound_speed_profile=payload.sound_speed_profile,
        bathymetry_ranges_m=payload.bathymetry_ranges_m,
        bathymetry_depths_m=payload.bathymetry_depths_m,
    )


@app.post("/v1/ecology/pcod", response_model=PcodResult)
def post_pcod(payload: PcodRequest) -> PcodResult:
    """Run a 20-year stochastic PCoD bioenergetic simulation."""
    return simulate_pcod(payload)


@app.post("/v1/ecology/pcod-sensitivity", response_model=PcodSensitivityResult)
def post_pcod_sensitivity(payload: PcodSensitivityRequest) -> PcodSensitivityResult:
    """Compute Sobol first-order S_i and total-effect S_Ti indices for PCoD."""
    return compute_pcod_sobol_sensitivity(payload)


@app.post("/v1/ecology/multi-stressor-cascade", response_model=MultiStressorCascadeResult)
def post_multi_stressor_cascade(
    payload: MultiStressorRequest,
) -> MultiStressorCascadeResult:
    """Compute cumulative multi-stressor risk and 4-tier food-web cascade."""
    return simulate_multi_stressor_cascade(payload)


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8003, reload=False)
