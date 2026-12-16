from mariphony_twin.sources.emerging_noise import (
    AquacultureDeterrentSource,
    AutonomousMarineDroneSource,
    DeepSeaMiningSource,
    EmergingSource,
    FloatingOffshoreWindSource,
    SeawaterEnvironment,
    simulate_source_footprint,
)


def test_deep_sea_mining_decays_monotonically_with_range() -> None:
    src = DeepSeaMiningSource()
    env = SeawaterEnvironment(temperature_c=2.0, salinity_psu=34.7, depth_m=4000.0, ph=7.8)
    res = simulate_source_footprint(
        src,
        env=env,
        ranges_m=[50.0, 200.0, 1000.0, 5000.0, 20_000.0],
    )
    spls = [pt.spl_db for pt in res.radial_profile]
    accels = [pt.particle_accel_db for pt in res.radial_profile]
    assert all(spls[i] > spls[i + 1] for i in range(len(spls) - 1))
    assert all(accels[i] > accels[i + 1] for i in range(len(accels) - 1))
    assert res.sound_speed_m_s > 1450.0
    assert res.absorption_db_per_km > 0.0
    assert res.geojson["type"] == "FeatureCollection"
    assert len(res.geojson["features"]) == 5


def test_all_emerging_sources_produce_valid_footprints() -> None:
    sources: list[EmergingSource] = [
        FloatingOffshoreWindSource(snap_probability=1.0),
        AquacultureDeterrentSource(),
        AutonomousMarineDroneSource(),
    ]
    for src in sources:
        res = simulate_source_footprint(src, ranges_m=[100.0, 1000.0, 10_000.0])
        assert res.radial_profile[0].spl_db > res.radial_profile[-1].spl_db
