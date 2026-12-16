"""Standardized AIS CSV/GeoJSON ingestion and Wales-Heitmeyer/Ross SL estimation.

Parses commercial AIS vessel track records (MMSI, position, speed over ground,
length, draught, ship category), estimates monopole underwater source levels
using Wales-Heitmeyer (2002) baseline spectra with Ross (1976) cavitation speed
scaling, and aggregates them into :class:`AisVesselTrack` objects for direct
fusion in :func:`map_non_ais_noise_gap`.

References
----------
Wales, S. C., & Heitmeyer, R. M. (2002). An ensemble source spectra model for
merchant ship-radiated noise. *J. Acoust. Soc. Am.*, 111(3), 1211-1231.
https://doi.org/10.1121/1.1427355

Ross, D. (1976). *Mechanics of Underwater Noise*. Pergamon Press.
"""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mariphony_twin.vessels.non_ais_mapper import (
    AcousticBoatDetection,
    AisVesselTrack,
    GridBounds,
    NoiseGapResult,
    map_non_ais_noise_gap,
)


class ShipCategory(StrEnum):
    """Coarse AIS vessel type categories for acoustic source-level offsets."""

    CARGO = "cargo"
    TANKER = "tanker"
    PASSENGER = "passenger"
    FISHING = "fishing"
    TUG = "tug"
    PLEASURE = "pleasure"
    OTHER = "other"


_CATEGORY_OFFSET_DB: dict[ShipCategory, float] = {
    ShipCategory.CARGO: 0.0,
    ShipCategory.TANKER: 1.5,
    ShipCategory.PASSENGER: -1.0,
    ShipCategory.FISHING: -6.0,
    ShipCategory.TUG: 2.0,
    ShipCategory.PLEASURE: -11.0,
    ShipCategory.OTHER: -3.0,
}


class RawAisRecord(BaseModel):
    """Single parsed AIS kinematic and vessel-dimension ping."""

    model_config = ConfigDict(extra="forbid")

    mmsi: str = Field(min_length=1, max_length=32)
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float = Field(ge=-180.0, le=180.0)
    sog_knots: float = Field(ge=0.0, le=60.0)
    length_m: float = Field(default=120.0, gt=1.0, le=500.0)
    draught_m: float = Field(default=8.0, gt=0.2, le=40.0)
    ship_type: ShipCategory = ShipCategory.CARGO


def _normalize_ship_category(raw: str | int | None) -> ShipCategory:
    """Map AIS numeric type codes or free-text labels to :class:`ShipCategory`."""
    if raw is None:
        return ShipCategory.OTHER
    text = str(raw).strip().lower()
    if text.isdigit():
        code = int(text)
        if 70 <= code <= 79:
            return ShipCategory.CARGO
        if 80 <= code <= 89:
            return ShipCategory.TANKER
        if 60 <= code <= 69:
            return ShipCategory.PASSENGER
        if code == 30:
            return ShipCategory.FISHING
        if code in {31, 32, 52}:
            return ShipCategory.TUG
        if code in {36, 37}:
            return ShipCategory.PLEASURE
        return ShipCategory.OTHER
    for cat in ShipCategory:
        if cat.value in text:
            return cat
    return ShipCategory.OTHER


def estimate_vessel_source_level_db(
    *,
    length_m: float,
    sog_knots: float,
    draught_m: float = 8.0,
    ship_type: ShipCategory = ShipCategory.CARGO,
    frequency_hz: float = 100.0,
) -> float:
    """Estimate monopole spectral source level (dB re 1 uPa^2 m^2 / Hz).

    Combines the Wales-Heitmeyer (2002) merchant ensemble spectrum with
    Ross (1976) cavitation speed scaling (``60 log10(v / v_ref)`` above
    minimum cavitation speed) and vessel length/draught scaling.

    Parameters
    ----------
    length_m
        Vessel overall length in meters.
    sog_knots
        Vessel speed over ground in knots.
    draught_m
        Vessel static draught in meters.
    ship_type
        Coarse AIS ship category.
    frequency_hz
        Evaluation frequency in Hz (default 100 Hz shipping band).

    Returns
    -------
    float
        Estimated spectral source level in dB re 1 uPa^2 m^2 / Hz, clamped to
        physically realizable bounds ``[100.0, 220.0]``.
    """
    f = max(10.0, float(frequency_hz))
    # Wales-Heitmeyer (2002) ensemble mean spectral density S0(f)
    sl_wh = (
        230.0 - 10.0 * math.log10(f**3.594) + 10.0 * math.log10((1.0 + (f / 340.0) ** 2) ** 0.917)
    )
    # Ross (1976) speed scaling relative to 12 kt reference (floor at 2 kt for machinery idle)
    v_eff = max(2.0, float(sog_knots))
    speed_term = 50.0 * math.log10(v_eff / 12.0) if v_eff >= 6.0 else 50.0 * math.log10(6.0 / 12.0)
    # Vessel length & draught displacement scaling relative to 150 m / 8 m reference
    size_term = 20.0 * math.log10(max(5.0, float(length_m)) / 150.0) + 5.0 * math.log10(
        max(0.5, float(draught_m)) / 8.0
    )
    cat_offset = _CATEGORY_OFFSET_DB[ship_type]
    return float(min(max(sl_wh + speed_term + size_term + cat_offset, 100.0), 220.0))


def parse_ais_csv(csv_text: str) -> list[RawAisRecord]:
    """Parse standardized AIS CSV text into validated :class:`RawAisRecord` items.

    Expected columns (case-insensitive): ``mmsi``, ``lat``/``lat_deg``,
    ``lon``/``lon_deg``, ``sog``/``sog_knots``, and optional ``length_m``/``length``,
    ``draught_m``/``draught``, ``ship_type``.
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    records: list[RawAisRecord] = []
    for raw_row in reader:
        row = {
            k.strip().lower(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k
        }
        mmsi = row.get("mmsi") or row.get("vessel_id")
        if not mmsi:
            continue
        lat_str = row.get("lat_deg") or row.get("lat") or row.get("latitude")
        lon_str = row.get("lon_deg") or row.get("lon") or row.get("longitude")
        sog_str = row.get("sog_knots") or row.get("sog") or row.get("speed_knots") or "0.0"
        if not lat_str or not lon_str:
            continue
        length_str = row.get("length_m") or row.get("length") or "120.0"
        draught_str = row.get("draught_m") or row.get("draught") or "8.0"
        records.append(
            RawAisRecord(
                mmsi=mmsi,
                lat_deg=float(lat_str),
                lon_deg=float(lon_str),
                sog_knots=float(sog_str),
                length_m=float(length_str),
                draught_m=float(draught_str),
                ship_type=_normalize_ship_category(row.get("ship_type")),
            )
        )
    return records


def parse_ais_geojson(geojson: dict[str, Any]) -> list[RawAisRecord]:
    """Parse a GeoJSON FeatureCollection of Point/LineString AIS tracks."""
    if geojson.get("type") != "FeatureCollection":
        msg = "AIS GeoJSON must be a FeatureCollection"
        raise ValueError(msg)
    records: list[RawAisRecord] = []
    for feature in geojson.get("features", []):
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        mmsi = str(props.get("mmsi") or props.get("vessel_id") or "").strip()
        if not mmsi:
            continue
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        points: list[tuple[float, float]] = []
        if gtype == "Point" and isinstance(coords, list) and len(coords) >= 2:
            points.append((float(coords[0]), float(coords[1])))
        elif gtype == "LineString" and isinstance(coords, list):
            for pt in coords:
                if isinstance(pt, list) and len(pt) >= 2:
                    points.append((float(pt[0]), float(pt[1])))
        for lon_deg, lat_deg in points:
            records.append(
                RawAisRecord(
                    mmsi=mmsi,
                    lat_deg=lat_deg,
                    lon_deg=lon_deg,
                    sog_knots=float(props.get("sog_knots", props.get("sog", 10.0))),
                    length_m=float(props.get("length_m", props.get("length", 120.0))),
                    draught_m=float(props.get("draught_m", props.get("draught", 8.0))),
                    ship_type=_normalize_ship_category(props.get("ship_type")),
                )
            )
    return records


def aggregate_ais_to_tracks(
    records: list[RawAisRecord],
    *,
    frequency_hz: float = 100.0,
) -> list[AisVesselTrack]:
    """Aggregate raw AIS pings per MMSI into acoustic :class:`AisVesselTrack` entries."""
    grouped: dict[str, list[RawAisRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.mmsi].append(rec)

    tracks: list[AisVesselTrack] = []
    for mmsi in sorted(grouped.keys()):
        pings = grouped[mmsi]
        mean_lat = sum(p.lat_deg for p in pings) / len(pings)
        mean_lon = sum(p.lon_deg for p in pings) / len(pings)
        mean_sog = sum(p.sog_knots for p in pings) / len(pings)
        mean_len = sum(p.length_m for p in pings) / len(pings)
        mean_draught = sum(p.draught_m for p in pings) / len(pings)
        sl_db = estimate_vessel_source_level_db(
            length_m=mean_len,
            sog_knots=mean_sog,
            draught_m=mean_draught,
            ship_type=pings[0].ship_type,
            frequency_hz=frequency_hz,
        )
        tracks.append(
            AisVesselTrack(
                vessel_id=mmsi,
                lat_deg=round(mean_lat, 6),
                lon_deg=round(mean_lon, 6),
                source_level_db=round(sl_db, 3),
                speed_knots=round(mean_sog, 3),
            )
        )
    return tracks


def fuse_ais_records_with_acoustics(
    ais_records: list[RawAisRecord],
    acoustic_detections: list[AcousticBoatDetection],
    grid_bounds: GridBounds,
    *,
    frequency_hz: float = 100.0,
    ambient_baseline_db: float = 65.0,
) -> NoiseGapResult:
    """Aggregate raw AIS records and fuse directly with coastal passive acoustics."""
    tracks = aggregate_ais_to_tracks(ais_records, frequency_hz=frequency_hz)
    return map_non_ais_noise_gap(
        ais_tracks=tracks,
        acoustic_detections=acoustic_detections,
        grid_bounds=grid_bounds,
        ambient_baseline_db=ambient_baseline_db,
    )
