"""Stochastic Population Consequences of Disturbance (PCoD) bioenergetic simulator.

Links repeated days of acoustic foraging disruption and communication masking
to individual energy reserve depletion, juvenile/calf survival, fertility drop,
and 20-year Monte Carlo population trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class TaxonPreset(StrEnum):
    """Supported marine life-history presets for PCoD simulation."""

    ZIPHIIDAE = "ziphiidae"
    BALEEN_WHALE = "baleen_whale"
    VOCAL_TELEOST = "vocal_teleost"
    BENTHIC_CRUSTACEAN = "benthic_crustacean"


@dataclass(frozen=True)
class LifeHistoryParams:
    """Bioenergetic and demographic parameters for a marine taxon."""

    name: str
    initial_population: float
    carrying_capacity: float
    adult_survival: float
    juvenile_survival: float
    maturation_rate: float
    reserve_depletion_sensitivity: float
    reserve_recovery_rate: float
    juvenile_sensitivity_gamma: float
    fertility_sensitivity_gamma: float
    adult_sensitivity_gamma: float


TAXON_PRESETS: dict[TaxonPreset, LifeHistoryParams] = {
    TaxonPreset.ZIPHIIDAE: LifeHistoryParams(
        name="Deep-diving Beaked Whales (Ziphiidae)",
        initial_population=1500.0,
        carrying_capacity=2000.0,
        adult_survival=0.95,
        juvenile_survival=0.78,
        maturation_rate=0.14,
        reserve_depletion_sensitivity=0.85,
        reserve_recovery_rate=0.45,
        juvenile_sensitivity_gamma=2.2,
        fertility_sensitivity_gamma=2.5,
        adult_sensitivity_gamma=1.4,
    ),
    TaxonPreset.BALEEN_WHALE: LifeHistoryParams(
        name="Coastal Baleen Whales (Mysticeti)",
        initial_population=2500.0,
        carrying_capacity=3500.0,
        adult_survival=0.96,
        juvenile_survival=0.82,
        maturation_rate=0.16,
        reserve_depletion_sensitivity=0.75,
        reserve_recovery_rate=0.50,
        juvenile_sensitivity_gamma=2.0,
        fertility_sensitivity_gamma=2.3,
        adult_sensitivity_gamma=1.2,
    ),
    TaxonPreset.VOCAL_TELEOST: LifeHistoryParams(
        name="Vocal Teleost Fishes (Gadidae/Sciaenidae)",
        initial_population=80_000.0,
        carrying_capacity=120_000.0,
        adult_survival=0.68,
        juvenile_survival=0.45,
        maturation_rate=0.45,
        reserve_depletion_sensitivity=0.65,
        reserve_recovery_rate=0.70,
        juvenile_sensitivity_gamma=1.8,
        fertility_sensitivity_gamma=2.0,
        adult_sensitivity_gamma=1.1,
    ),
    TaxonPreset.BENTHIC_CRUSTACEAN: LifeHistoryParams(
        name="Benthic Crustaceans (Decapoda)",
        initial_population=200_000.0,
        carrying_capacity=300_000.0,
        adult_survival=0.62,
        juvenile_survival=0.40,
        maturation_rate=0.50,
        reserve_depletion_sensitivity=0.70,
        reserve_recovery_rate=0.65,
        juvenile_sensitivity_gamma=1.9,
        fertility_sensitivity_gamma=1.8,
        adult_sensitivity_gamma=1.2,
    ),
}


class PcodRequest(BaseModel):
    """Input configuration for a 20-year stochastic PCoD simulation."""

    model_config = ConfigDict(extra="forbid")

    taxon: TaxonPreset = TaxonPreset.ZIPHIIDAE
    disturbance_days_per_year: float = Field(default=60.0, ge=0.0, le=365.0)
    communication_masking_severity: float = Field(default=0.35, ge=0.0, le=1.0)
    years: int = Field(default=20, ge=1, le=100)
    n_simulations: int = Field(default=250, ge=10, le=2000)
    environmental_sigma: float = Field(default=0.03, ge=0.0, le=0.25)
    quasi_extinction_fraction: float = Field(default=0.10, gt=0.0, lt=1.0)
    seed: int = Field(default=42)


class PcodResult(BaseModel):
    """20-year Monte Carlo PCoD population & bioenergetic trajectory."""

    model_config = ConfigDict(extra="forbid")

    taxon: str
    taxon_label: str
    years: list[int]
    mean_population: list[float]
    p05_population: list[float]
    p50_population: list[float]
    p95_population: list[float]
    mean_energy_reserve: list[float]
    mean_juvenile_survival: list[float]
    mean_fertility_multiplier: list[float]
    quasi_extinction_probability: float
    final_population_change_pct: float


def simulate_pcod(request: PcodRequest) -> PcodResult:
    """Run a 20-year stochastic PCoD bioenergetic population simulation.

    Parameters
    ----------
    request
        PCoD simulation parameters including taxon preset, annual disturbance
        days, communication masking severity, and Monte Carlo sample size.

    Returns
    -------
    PcodResult
        Time-series of population quantiles, energy reserves, vital-rate
        modifiers, and quasi-extinction probability.
    """
    params = TAXON_PRESETS[request.taxon]
    rng = np.random.default_rng(request.seed)

    n_sim = request.n_simulations
    n_years = request.years
    pop_matrix = np.zeros((n_sim, n_years + 1), dtype=np.float64)
    reserve_matrix = np.zeros((n_sim, n_years + 1), dtype=np.float64)
    juv_surv_matrix = np.zeros((n_sim, n_years + 1), dtype=np.float64)
    fert_matrix = np.zeros((n_sim, n_years + 1), dtype=np.float64)

    # Calibrate baseline equilibrium adult-to-juvenile ratio and fecundity so that
    # zero disturbance (D=0) maintains a stable baseline population at N_0.
    s_a0 = params.adult_survival
    s_j0 = params.juvenile_survival
    m0 = params.maturation_rate

    # At equilibrium: A = s_a0*A + m0*s_j0*J => J/A = (1 - s_a0) / (m0 * s_j0)
    ja_ratio = (1.0 - s_a0) / max(1e-6, m0 * s_j0)
    a0 = params.initial_population / (1.0 + ja_ratio)
    j0 = params.initial_population - a0
    # Equilibrium fecundity f0 such that J = f0*A + (1 - m0)*s_j0*J
    f0 = (j0 * (1.0 - (1.0 - m0) * s_j0)) / max(1e-6, a0)

    adults = np.full(n_sim, a0, dtype=np.float64)
    juveniles = np.full(n_sim, j0, dtype=np.float64)
    reserves = np.ones(n_sim, dtype=np.float64)

    pop_matrix[:, 0] = adults + juveniles
    reserve_matrix[:, 0] = reserves
    juv_surv_matrix[:, 0] = s_j0
    fert_matrix[:, 0] = 1.0

    p_dist = request.disturbance_days_per_year / 365.0
    masking_factor = 1.0 + 0.75 * request.communication_masking_severity

    for yr in range(n_years):
        if p_dist == 0.0:
            dist_days = np.zeros(n_sim, dtype=np.float64)
        else:
            dist_days = rng.binomial(365, p_dist, size=n_sim).astype(np.float64)

        dist_frac = dist_days / 365.0
        undist_frac = 1.0 - dist_frac

        # Bioenergetic reserve update
        depletion = params.reserve_depletion_sensitivity * dist_frac * masking_factor
        recovery = params.reserve_recovery_rate * (1.0 - reserves) * undist_frac
        reserves = np.clip(reserves + recovery - depletion, 0.05, 1.0)

        # Vital-rate transfer functions
        juv_surv = s_j0 * (reserves**params.juvenile_sensitivity_gamma)
        adult_surv = s_a0 * (0.70 + 0.30 * (reserves**params.adult_sensitivity_gamma))
        fert_mult = reserves**params.fertility_sensitivity_gamma

        # Mild density-dependent compensation around baseline equilibrium
        total_n = adults + juveniles
        dd_factor = np.clip(
            1.0 + 0.15 * (1.0 - total_n / params.initial_population),
            0.25,
            1.25,
        )

        # Environmental stochasticity (zero when environmental_sigma == 0)
        if request.environmental_sigma > 0.0:
            env_noise = np.exp(
                rng.normal(0.0, request.environmental_sigma, size=n_sim)
                - 0.5 * (request.environmental_sigma**2)
            )
        else:
            env_noise = np.ones(n_sim, dtype=np.float64)

        recruits = f0 * fert_mult * dd_factor * adults * env_noise
        eff_juv_surv = np.clip(juv_surv * env_noise, 0.0, 1.0)
        eff_adult_surv = np.clip(adult_surv * env_noise, 0.0, 1.0)
        next_juveniles = recruits + (1.0 - m0) * eff_juv_surv * juveniles
        next_adults = eff_adult_surv * adults + m0 * eff_juv_surv * juveniles

        total_next = np.maximum(0.0, next_adults) + np.maximum(0.0, next_juveniles)
        cap_scale = np.where(
            total_next > params.carrying_capacity,
            params.carrying_capacity / np.maximum(1e-9, total_next),
            1.0,
        )
        adults = np.maximum(0.0, next_adults) * cap_scale
        juveniles = np.maximum(0.0, next_juveniles) * cap_scale

        pop_matrix[:, yr + 1] = adults + juveniles
        reserve_matrix[:, yr + 1] = reserves
        juv_surv_matrix[:, yr + 1] = juv_surv
        fert_matrix[:, yr + 1] = fert_mult

    qe_thresh = request.quasi_extinction_fraction * params.initial_population
    min_pop_per_sim = np.min(pop_matrix, axis=1)
    qe_prob = float(np.mean(min_pop_per_sim < qe_thresh))

    mean_pop = np.mean(pop_matrix, axis=0)
    pct_change = ((mean_pop[-1] - mean_pop[0]) / max(1e-9, mean_pop[0])) * 100.0

    return PcodResult(
        taxon=request.taxon.value,
        taxon_label=params.name,
        years=list(range(n_years + 1)),
        mean_population=[round(float(x), 2) for x in mean_pop],
        p05_population=[round(float(x), 2) for x in np.percentile(pop_matrix, 5, axis=0)],
        p50_population=[round(float(x), 2) for x in np.percentile(pop_matrix, 50, axis=0)],
        p95_population=[round(float(x), 2) for x in np.percentile(pop_matrix, 95, axis=0)],
        mean_energy_reserve=[round(float(x), 4) for x in np.mean(reserve_matrix, axis=0)],
        mean_juvenile_survival=[round(float(x), 4) for x in np.mean(juv_surv_matrix, axis=0)],
        mean_fertility_multiplier=[round(float(x), 4) for x in np.mean(fert_matrix, axis=0)],
        quasi_extinction_probability=round(qe_prob, 4),
        final_population_change_pct=round(float(pct_change), 2),
    )
