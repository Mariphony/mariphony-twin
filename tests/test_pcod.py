import math

from mariphony_twin.ecology.pcod import PcodRequest, TaxonPreset, simulate_pcod


def test_zero_disturbance_yields_stable_baseline_population() -> None:
    for taxon in TaxonPreset:
        res = simulate_pcod(
            PcodRequest(
                taxon=taxon,
                disturbance_days_per_year=0.0,
                communication_masking_severity=0.0,
                environmental_sigma=0.0,
                years=20,
                n_simulations=50,
            )
        )
        assert math.isclose(res.final_population_change_pct, 0.0, abs_tol=0.05)
        assert res.quasi_extinction_probability == 0.0
        assert all(math.isclose(e, 1.0, abs_tol=1e-6) for e in res.mean_energy_reserve)


def test_chronic_disturbance_depletes_reserves_and_reduces_population() -> None:
    baseline = simulate_pcod(
        PcodRequest(taxon=TaxonPreset.ZIPHIIDAE, disturbance_days_per_year=0.0, years=20)
    )
    disturbed = simulate_pcod(
        PcodRequest(
            taxon=TaxonPreset.ZIPHIIDAE,
            disturbance_days_per_year=180.0,
            communication_masking_severity=0.7,
            years=20,
        )
    )
    assert disturbed.mean_energy_reserve[-1] < 0.85
    assert disturbed.mean_population[-1] < baseline.mean_population[-1]
    assert disturbed.final_population_change_pct < -10.0
    assert len(disturbed.years) == 21
