from mariphony_twin.ecology.multi_stressor import (
    InteractionMode,
    MultiStressorRequest,
    simulate_multi_stressor_cascade,
)


def test_zero_stress_keeps_trophic_biomass_at_equilibrium() -> None:
    res = simulate_multi_stressor_cascade(
        MultiStressorRequest(
            acoustic_pressure_stress=0.0,
            particle_motion_masking=0.0,
            thermal_anomaly_c=0.0,
            acidification_delta_ph=0.0,
            hypoxia_do_decline_frac=0.0,
            fishing_mortality_rate=0.0,
        )
    )
    assert res.cumulative_risk_index == 0.0
    for pct in res.final_biomass_change_pct.values():
        assert abs(pct) < 0.1


def test_synergistic_multi_stressors_accelerate_decline_vs_noise_alone() -> None:
    noise_only = simulate_multi_stressor_cascade(
        MultiStressorRequest(
            acoustic_pressure_stress=0.5,
            particle_motion_masking=0.3,
            thermal_anomaly_c=0.0,
            acidification_delta_ph=0.0,
            hypoxia_do_decline_frac=0.0,
            fishing_mortality_rate=0.0,
            interaction_mode=InteractionMode.ADDITIVE,
        )
    )
    multi_syn = simulate_multi_stressor_cascade(
        MultiStressorRequest(
            acoustic_pressure_stress=0.5,
            particle_motion_masking=0.3,
            thermal_anomaly_c=2.5,
            acidification_delta_ph=-0.3,
            hypoxia_do_decline_frac=0.4,
            fishing_mortality_rate=0.25,
            interaction_mode=InteractionMode.SYNERGISTIC,
        )
    )
    assert multi_syn.synergistic_interaction_bonus > 0.0
    assert multi_syn.cumulative_risk_index > noise_only.cumulative_risk_index
    assert (
        multi_syn.biomass_trajectories["apex_marine_mammals"][-1]
        < noise_only.biomass_trajectories["apex_marine_mammals"][-1]
    )


def test_plankton_collapse_cascades_to_forage_fish() -> None:
    res = simulate_multi_stressor_cascade(
        MultiStressorRequest(
            acoustic_pressure_stress=0.0,
            particle_motion_masking=1.0,
            thermal_anomaly_c=6.0,
            acidification_delta_ph=-0.8,
            hypoxia_do_decline_frac=0.0,
            fishing_mortality_rate=0.0,
            years=30,
        )
    )
    assert res.biomass_trajectories["plankton_larvae"][-1] < 0.5
    assert res.biomass_trajectories["forage_fish"][-1] < 0.5
    assert all(v >= 0.0 for series in res.biomass_trajectories.values() for v in series)
