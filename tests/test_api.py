from api.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "mariphony-twin"}


def test_non_ais_gap_endpoint() -> None:
    payload = {
        "ais_tracks": [
            {"vessel_id": "MMSI-1", "lat_deg": 36.75, "lon_deg": -122.05, "source_level_db": 160.0}
        ],
        "acoustic_detections": [
            {
                "node_id": "NODE-1",
                "lat_deg": 36.70,
                "lon_deg": -121.90,
                "received_psd_db": 115.0,
                "detection_radius_m": 4000.0,
            }
        ],
        "grid_bounds": {
            "min_lat": 36.6,
            "max_lat": 36.9,
            "min_lon": -122.2,
            "max_lon": -121.8,
            "nx": 5,
            "ny": 5,
        },
    }
    resp = client.post("/v1/vessels/non-ais-gap", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["max_noise_gap_db"] > 0.0
    assert data["geojson"]["type"] == "FeatureCollection"


def test_source_footprint_endpoint() -> None:
    payload = {
        "source": {"source_type": "deep_sea_mining", "collector_sl_db": 190.0},
        "environment": {"temperature_c": 2.0, "salinity_psu": 34.7, "depth_m": 4000.0, "ph": 7.8},
        "ranges_m": [100.0, 1000.0, 5000.0],
    }
    resp = client.post("/v1/sources/footprint", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["radial_profile"]) == 3
    assert data["radial_profile"][0]["spl_db"] > data["radial_profile"][-1]["spl_db"]


def test_pcod_endpoint() -> None:
    resp = client.post(
        "/v1/ecology/pcod",
        json={"taxon": "baleen_whale", "disturbance_days_per_year": 120.0, "years": 20},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["mean_population"]) == 21
    assert data["final_population_change_pct"] < 0.0


def test_multi_stressor_cascade_endpoint() -> None:
    resp = client.post(
        "/v1/ecology/multi-stressor-cascade",
        json={
            "acoustic_pressure_stress": 0.4,
            "particle_motion_masking": 0.3,
            "thermal_anomaly_c": 2.0,
            "acidification_delta_ph": -0.25,
            "hypoxia_do_decline_frac": 0.25,
            "fishing_mortality_rate": 0.15,
            "interaction_mode": "synergistic",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["cumulative_risk_index"] > data["additive_risk_index"]
    assert set(data["biomass_trajectories"].keys()) == {
        "plankton_larvae",
        "forage_fish",
        "benthic_invertebrates",
        "apex_marine_mammals",
    }
