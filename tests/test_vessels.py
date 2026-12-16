from mariphony_twin.vessels.non_ais_mapper import (
    AcousticBoatDetection,
    AisVesselTrack,
    GridBounds,
    map_non_ais_noise_gap,
)


def test_dark_fleet_creates_positive_noise_gap() -> None:
    bounds = GridBounds(min_lat=36.6, max_lat=36.9, min_lon=-122.2, max_lon=-121.8, nx=6, ny=6)
    ais = [
        AisVesselTrack(vessel_id="MMSI-1", lat_deg=36.75, lon_deg=-122.05, source_level_db=160.0)
    ]
    acoustic = [
        AcousticBoatDetection(
            node_id="NODE-COAST-1",
            lat_deg=36.70,
            lon_deg=-121.90,
            received_psd_db=118.0,
            detection_radius_m=4000.0,
        )
    ]
    res = map_non_ais_noise_gap(ais, acoustic, bounds)
    assert res.max_noise_gap_db > 1.0
    assert res.mean_noise_gap_db > 0.0
    assert 0.0 < res.estimated_dark_fleet_fraction <= 1.0
    assert res.geojson["type"] == "FeatureCollection"
    assert len(res.geojson["features"]) == 36


def test_no_excess_acoustic_detections_yields_zero_gap() -> None:
    bounds = GridBounds(min_lat=36.6, max_lat=36.9, min_lon=-122.2, max_lon=-121.8, nx=4, ny=4)
    ais = [
        AisVesselTrack(vessel_id="MMSI-1", lat_deg=36.75, lon_deg=-122.00, source_level_db=175.0)
    ]
    res = map_non_ais_noise_gap(ais, [], bounds)
    assert res.max_noise_gap_db == 0.0
    assert res.estimated_dark_fleet_fraction == 0.0


def test_colocated_detections_do_not_double_count_intensity() -> None:
    bounds = GridBounds(min_lat=36.6, max_lat=36.8, min_lon=-122.0, max_lon=-121.8, nx=5, ny=5)
    det = AcousticBoatDetection(
        node_id="N1",
        lat_deg=36.70,
        lon_deg=-121.90,
        received_psd_db=112.0,
        detection_radius_m=3000.0,
    )
    single = map_non_ais_noise_gap([], [det], bounds)
    doubled = map_non_ais_noise_gap(
        [],
        [det, det.model_copy(update={"node_id": "N2"})],
        bounds,
    )
    assert abs(doubled.max_noise_gap_db - single.max_noise_gap_db) < 0.05
