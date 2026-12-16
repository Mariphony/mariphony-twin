"""Variance-based Global Sensitivity Analysis (Sobol indices) for PCoD models.

Computes first-order (``S_i``) and total-effect (``S_Ti``) Sobol sensitivity
indices using the Saltelli et al. (2010) / Jansen (1999) quasi-Monte Carlo
estimators over key PCoD bioenergetic parameters:

1. ``disturbance_days_per_year``
2. ``communication_masking_severity`` (foraging / communication loss fraction)
3. ``reserve_depletion_sensitivity`` (metabolic energy-reserve depletion rate)
4. ``juvenile_sensitivity_gamma`` (calf / juvenile survival sensitivity)

References
----------
Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S.
(2010). Variance based sensitivity analysis of model output. Design and estimator
for the total sensitivity index. *Computer Physics Communications*, 181(2),
259-270. https://doi.org/10.1016/j.cpc.2009.09.018
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import qmc

from mariphony_twin.ecology.pcod import TAXON_PRESETS, LifeHistoryParams, TaxonPreset


class ParameterBounds(BaseModel):
    """Lower and upper uniform sampling bounds for one PCoD parameter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    low: float
    high: float


class PcodSensitivityRequest(BaseModel):
    """Input configuration for Sobol global sensitivity analysis of PCoD."""

    model_config = ConfigDict(extra="forbid")

    taxon: TaxonPreset = TaxonPreset.ZIPHIIDAE
    years: int = Field(default=20, ge=5, le=100)
    n_base_samples: int = Field(default=128, ge=16, le=2048)
    disturbance_days_bounds: ParameterBounds = Field(
        default_factory=lambda: ParameterBounds(low=10.0, high=180.0)
    )
    masking_severity_bounds: ParameterBounds = Field(
        default_factory=lambda: ParameterBounds(low=0.05, high=0.75)
    )
    reserve_depletion_bounds: ParameterBounds = Field(
        default_factory=lambda: ParameterBounds(low=0.45, high=1.20)
    )
    juvenile_gamma_bounds: ParameterBounds = Field(
        default_factory=lambda: ParameterBounds(low=1.0, high=3.5)
    )
    seed: int = Field(default=42)


class SobolParameterIndex(BaseModel):
    """First-order and total-effect Sobol sensitivity index for one parameter."""

    model_config = ConfigDict(extra="forbid")

    parameter: str
    label: str
    first_order_si: float
    total_effect_sti: float
    interaction_strength: float
    rank: int = Field(ge=1)


class PcodSensitivityResult(BaseModel):
    """Ranked Sobol sensitivity analysis output for PCoD population decline."""

    model_config = ConfigDict(extra="forbid")

    taxon: str
    taxon_label: str
    n_base_samples: int
    total_model_evaluations: int
    mean_final_change_pct: float
    std_final_change_pct: float
    indices: list[SobolParameterIndex]


def _deterministic_pcod_final_change_pct(
    base: LifeHistoryParams,
    *,
    years: int,
    disturbance_days: float,
    masking_severity: float,
    reserve_depletion_sens: float,
    juvenile_gamma: float,
) -> float:
    """Evaluate deterministic PCoD 20-year final population % change for one parameter vector."""
    s_a = base.adult_survival
    s_j = base.juvenile_survival
    g = base.maturation_rate
    r_baseline = (1.0 - s_a) * (1.0 - s_j * (1.0 - g)) / max(1e-9, s_j * g)

    adults = base.initial_population * 0.65
    juveniles = base.initial_population * 0.35
    reserve = 1.0
    disturbance_frac = disturbance_days / 365.0

    for _ in range(years):
        foraging_loss = min(
            0.95,
            reserve_depletion_sens * disturbance_frac * (1.0 + 0.6 * masking_severity),
        )
        reserve = reserve + base.reserve_recovery_rate * (1.0 - reserve) - foraging_loss
        reserve = min(max(reserve, 0.05), 1.0)
        deficit = 1.0 - reserve

        juv_mult = math.exp(-juvenile_gamma * deficit)
        fert_mult = math.exp(-base.fertility_sensitivity_gamma * deficit) * (
            1.0 - 0.45 * masking_severity * disturbance_frac
        )
        adult_mult = math.exp(-base.adult_sensitivity_gamma * (deficit**1.5))

        s_j_eff = min(max(s_j * juv_mult, 0.02), 0.99)
        s_a_eff = min(max(s_a * adult_mult, 0.05), 0.995)

        total_pop = adults + juveniles
        dd_factor = max(
            0.0,
            1.0 - 0.15 * max(0.0, (total_pop - base.carrying_capacity) / base.carrying_capacity),
        )
        births = adults * r_baseline * max(0.0, fert_mult) * dd_factor

        next_adults = adults * s_a_eff + juveniles * s_j_eff * g
        next_juveniles = juveniles * s_j_eff * (1.0 - g) + births
        adults = max(0.0, next_adults)
        juveniles = max(0.0, next_juveniles)

    final_pop = adults + juveniles
    return float(100.0 * (final_pop - base.initial_population) / base.initial_population)


def compute_pcod_sobol_sensitivity(
    request: PcodSensitivityRequest | None = None,
) -> PcodSensitivityResult:
    """Compute Sobol first-order ``S_i`` and total-effect ``S_Ti`` indices for PCoD.

    Uses Saltelli (2010) design matrices ``A``, ``B``, and ``AB_i`` sampled from
    a scrambled 2D Sobol quasi-Monte Carlo sequence (rounded to a power of two).

    Parameters
    ----------
    request
        Sensitivity analysis bounds, taxon preset, and base sample count.

    Returns
    -------
    PcodSensitivityResult
        Ranked Sobol ``S_i`` / ``S_Ti`` indices and output distribution statistics.
    """
    req = request or PcodSensitivityRequest()
    params = TAXON_PRESETS[req.taxon]
    param_specs = [
        ("disturbance_days_per_year", "Annual Disturbance Days", req.disturbance_days_bounds),
        (
            "communication_masking_severity",
            "Foraging & Masking Severity",
            req.masking_severity_bounds,
        ),
        (
            "reserve_depletion_sensitivity",
            "Metabolic Reserve Depletion",
            req.reserve_depletion_bounds,
        ),
        (
            "juvenile_sensitivity_gamma",
            "Calf / Juvenile Survival Sensitivity",
            req.juvenile_gamma_bounds,
        ),
    ]
    k = len(param_specs)
    lows = np.array([spec[2].low for spec in param_specs], dtype=np.float64)
    highs = np.array([spec[2].high for spec in param_specs], dtype=np.float64)
    if np.any(highs <= lows):
        msg = "All parameter upper bounds must strictly exceed lower bounds"
        raise ValueError(msg)

    # Round n_base up to nearest power of two for optimal Sobol balance property
    m_pow = max(4, math.ceil(math.log2(req.n_base_samples)))
    n_base = 2**m_pow
    sampler = qmc.Sobol(d=2 * k, scramble=True, seed=req.seed)
    unit_mat = sampler.random_base2(m=m_pow)  # shape (n_base, 2*k)

    a_mat = lows + unit_mat[:, :k] * (highs - lows)
    b_mat = lows + unit_mat[:, k:] * (highs - lows)

    def _eval_matrix(mat: np.ndarray) -> np.ndarray:
        return np.array(
            [
                _deterministic_pcod_final_change_pct(
                    params,
                    years=req.years,
                    disturbance_days=float(row[0]),
                    masking_severity=float(row[1]),
                    reserve_depletion_sens=float(row[2]),
                    juvenile_gamma=float(row[3]),
                )
                for row in mat
            ],
            dtype=np.float64,
        )

    y_a = _eval_matrix(a_mat)
    y_b = _eval_matrix(b_mat)
    y_all = np.concatenate([y_a, y_b])
    total_var = float(np.var(y_all, ddof=1))

    raw_entries: list[tuple[str, str, float, float]] = []
    for i, (key, label, _) in enumerate(param_specs):
        ab_i = a_mat.copy()
        ab_i[:, i] = b_mat[:, i]
        y_ab_i = _eval_matrix(ab_i)

        if total_var <= 1e-12:
            s_i = 0.0
            s_ti = 0.0
        else:
            # Saltelli (2010) Table 2 estimator for S_i and Jansen (1999) for S_Ti
            s_i = float(np.mean(y_b * (y_ab_i - y_a)) / total_var)
            s_ti = float(0.5 * np.mean((y_a - y_ab_i) ** 2) / total_var)
        s_i_clamped = float(min(max(s_i, 0.0), 1.0))
        s_ti_clamped = float(min(max(s_ti, s_i_clamped), 1.0))
        raw_entries.append((key, label, s_i_clamped, s_ti_clamped))

    raw_entries.sort(key=lambda item: item[3], reverse=True)
    ranked = [
        SobolParameterIndex(
            parameter=key,
            label=label,
            first_order_si=round(s_i, 4),
            total_effect_sti=round(s_ti, 4),
            interaction_strength=round(max(0.0, s_ti - s_i), 4),
            rank=idx + 1,
        )
        for idx, (key, label, s_i, s_ti) in enumerate(raw_entries)
    ]

    return PcodSensitivityResult(
        taxon=req.taxon.value,
        taxon_label=params.name,
        n_base_samples=n_base,
        total_model_evaluations=n_base * (k + 2),
        mean_final_change_pct=round(float(np.mean(y_all)), 3),
        std_final_change_pct=round(float(np.std(y_all, ddof=1)), 3),
        indices=ranked,
    )
