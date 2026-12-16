"""Unit and API tests for v0.2.0 AIS ingestion, ray-traced footprints, and Sobol sensitivity."""

from __future__ import annotations

from api.main import app
from fastapi.testclient import TestClient

from mariphony_twin.ecology.pcod import TaxonPreset
from mariphony_twin.ecology.sensitivity import (
    PcodSensitivityRequest,
    compute_pcod_sobol_sensitivity,
)
from mariphony_twin.sources.emerging_noise import (
    DeepSeaMiningSource,
    FloatingOffshoreWindSource,
    SeawaterEnvironment,
    simulate_source_footprint,
)
from mariphony_twin.vessels.ais_ingest import (
    ShipCategory,
    aggregate_ais_to_tracks,
    estimate_vessel_source_level_db,
    fuse_ais_records_with_acoustics,
    parse_ais_csv,
    parse_ais_geojson,
)
from mariphony_twin.vessels.non_ais_mapper import AcousticBoatDetection, GridBounds


def test_ais_csv_and_geojson_ingest_and_fusion() -> None:
    csv_data = """mmsi,lat,lon,sog,length_m,draught_m,ship_type
366123456,36.75,-122.05,14.5,210,11.0,70
366123456,36.76,-122.04,15.5,210,11.0,70
366999000,36.72,-122.02,8.0,22,2.5,30
"""
    csv_records = parse_ais_csv(csv_data)
    assert len(csv_records) == 3
    tracks = aggregate_ais_to_tracks(csv_records, frequency_hz=100.0)
    assert len(tracks) == 2

    cargo_sl = estimate_vessel_source_level_db(
        length_m=210.0, sog_knots=15.0, draught_m=11.0, ship_type=ShipCategory.CARGO
    )
    fishing_sl = estimate_vessel_source_level_db(
        length_m=22.0, sog_knots=8.0, draught_m=2.5, ship_type=ShipCategory.FISHING
    )
    assert cargo_sl > fishing_sl

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-122.05, 36.75], [-122.03, 36.76]],
                },
                "properties": {
                    "mmsi": "366123456",
                    "sog_knots": 15.0,
                    "length_m": 210.0,
                    "ship_type": "cargo",
                },
            }
        ],
    }
    gj_records = parse_ais_geojson(geojson)
    assert len(gj_records) == 2

    bounds = GridBounds(min_lat=36.70, max_lat=36.80, min_lon=-122.10, max_lon=-121.95, nx=6, ny=6)
    detections = [
        AcousticBoatDetection(
            node_id="mb-01",
            lat_deg=36.74,
            lon_deg=-122.01,
            received_psd_db=108.0,
            detection_radius_m=4000.0,
        )
    ]
    gap = fuse_ais_records_with_acoustics(csv_records, detections, bounds)
    assert gap.max_noise_gap_db >= 0.0
    assert len(gap.ais_only_psd_db) == 6


def test_emerging_noise_ray_trace_propagation_mode() -> None:
    source = FloatingOffshoreWindSource(
        turbine_power_mw=15.0,
        source_depth_m=40.0,
        frequency_hz=150.0,
        snap_probability=0.0,
    )
    env = SeawaterEnvironment(temperature_c=10.0, salinity_psu=34.0, depth_m=80.0, ph=8.0)
    res = simulate_source_footprint(
        source=source,
        env=env,
        ranges_m=[500.0, 2000.0, 5000.0, 10_000.0],
        propagation_mode="ray_trace",
        sound_speed_profile="thermocline",
        bathymetry_ranges_m=[0.0, 5000.0, 10_000.0],
        bathymetry_depths_m=[300.0, 260.0, 220.0],
    )
    assert res.propagation_mode == "ray_trace"
    assert len(res.radial_profile) == 4
    # Sound level decays from 500 m to 10 km
    assert res.radial_profile[0].spl_db > res.radial_profile[-1].spl_db


def test_sobol_sensitivity_invariants_and_rankings() -> None:
    result = compute_pcod_sobol_sensitivity(
        PcodSensitivityRequest(
            taxon=TaxonPreset.ZIPHIIDAE,
            years=20,
            n_base_samples=64,
            seed=42,
        )
    )
    assert result.taxon == "ziphiidae"
    assert result.n_base_samples == 64
    assert result.total_model_evaluations == 64 * 6
    assert len(result.indices) == 4
    assert [idx.rank for idx in result.indices] == [1, 2, 3, 4]
    for item in result.indices:
        assert 0.0 <= item.first_order_si <= 1.0
        assert item.total_effect_sti >= item.first_order_si
    # Annual disturbance days should be a major driver of 20-year population uncertainty
    top_params = {result.indices[0].parameter, result.indices[1].parameter}
    assert "disturbance_days_per_year" in top_params


def test_v02_api_endpoints_ray_trace_and_pcod_sensitivity() -> None:
    client = TestClient(app)

    sens_resp = client.post(
        "/v1/ecology/pcod-sensitivity",
        json={"taxon": "baleen_whale", "years": 20, "n_base_samples": 32, "seed": 7},
    )
    assert sens_resp.status_code == 200, sens_resp.text
    sens_body = sens_resp.json()
    assert len(sens_body["indices"]) == 4
    assert sens_body["indices"][0]["rank"] == 1

    fp_resp = client.post(
        "/v1/sources/footprint",
        json={
            "source": DeepSeaMiningSource(frequency_hz=250.0).model_dump(mode="json"),
            "environment": {
                "temperature_c": 4.0,
                "salinity_psu": 34.5,
                "depth_m": 1200.0,
                "ph": 8.0,
            },
            "ranges_m": [1000.0, 5000.0, 15_000.0],
            "propagation_mode": "ray_trace",
            "sound_speed_profile": "munk",
        },
    )
    assert fp_resp.status_code == 200, fp_resp.text
    fp_body = fp_resp.json()
    assert fp_body["propagation_mode"] == "ray_trace"
    assert len(fp_body["radial_profile"]) == 3
