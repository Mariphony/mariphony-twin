"""Cumulative multi-stressor risk cube and 4-tier marine food-web cascade solver.

Combines acoustic pressure and particle-motion masking with ocean warming,
acidification, hypoxia, and fishing mortality under additive or synergistic
interaction matrices, and integrates a 4-tier Lotka-Volterra trophic cascade
(``plankton_larvae -> forage_fish -> benthic_invertebrates -> apex_marine_mammals``).
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.integrate import solve_ivp


class InteractionMode(StrEnum):
    """Stressor combination mode."""

    ADDITIVE = "additive"
    SYNERGISTIC = "synergistic"


class MultiStressorRequest(BaseModel):
    """Input stressors and simulation horizon for cumulative trophic risk."""

    model_config = ConfigDict(extra="forbid")

    acoustic_pressure_stress: float = Field(default=0.35, ge=0.0, le=1.0)
    particle_motion_masking: float = Field(default=0.25, ge=0.0, le=1.0)
    thermal_anomaly_c: float = Field(default=1.5, ge=0.0, le=6.0)
    acidification_delta_ph: float = Field(default=-0.2, ge=-0.8, le=0.0)
    hypoxia_do_decline_frac: float = Field(default=0.15, ge=0.0, le=1.0)
    fishing_mortality_rate: float = Field(default=0.10, ge=0.0, le=0.8)
    interaction_mode: InteractionMode = InteractionMode.SYNERGISTIC
    years: int = Field(default=20, ge=1, le=100)


class MultiStressorCascadeResult(BaseModel):
    """Cumulative risk metrics and 4-tier trophic biomass trajectories."""

    model_config = ConfigDict(extra="forbid")

    interaction_mode: str
    normalized_stressors: dict[str, float]
    additive_risk_index: float
    synergistic_interaction_bonus: float
    cumulative_risk_index: float
    years: list[float]
    biomass_trajectories: dict[str, list[float]]
    final_biomass_change_pct: dict[str, float]


# Pairwise synergy matrix over [acoustic, particle_motion, thermal, acidification, hypoxia, fishing]
_SYNERGY_MATRIX: NDArray[np.float64] = np.array(
    [
        [0.00, 0.25, 0.15, 0.10, 0.15, 0.20],  # acoustic_pressure
        [0.25, 0.00, 0.15, 0.30, 0.20, 0.10],  # particle_motion
        [0.15, 0.15, 0.00, 0.25, 0.40, 0.15],  # thermal_anomaly
        [0.10, 0.30, 0.25, 0.00, 0.25, 0.10],  # acidification
        [0.15, 0.20, 0.40, 0.25, 0.00, 0.20],  # hypoxia
        [0.20, 0.10, 0.15, 0.10, 0.20, 0.00],  # fishing
    ],
    dtype=np.float64,
)

_WEIGHTS: NDArray[np.float64] = np.array([0.22, 0.16, 0.18, 0.14, 0.16, 0.14], dtype=np.float64)


def _normalize_stressors(req: MultiStressorRequest) -> NDArray[np.float64]:
    """Map physical stressor inputs into dimensionless [0, 1] stress intensities."""
    s_acoustic = req.acoustic_pressure_stress
    s_particle = req.particle_motion_masking
    s_thermal = min(1.0, req.thermal_anomaly_c / 4.0)
    s_acid = min(1.0, abs(req.acidification_delta_ph) / 0.5)
    s_hypoxia = req.hypoxia_do_decline_frac
    s_fishing = min(1.0, req.fishing_mortality_rate / 0.5)
    return np.array(
        [s_acoustic, s_particle, s_thermal, s_acid, s_hypoxia, s_fishing],
        dtype=np.float64,
    )


def simulate_multi_stressor_cascade(
    request: MultiStressorRequest,
) -> MultiStressorCascadeResult:
    """Compute cumulative multi-stressor risk and solve the 4-tier food-web ODE.

    Parameters
    ----------
    request
        Acoustic, oceanographic, and fishing stressors with simulation horizon.

    Returns
    -------
    MultiStressorCascadeResult
        Cumulative risk index, synergistic bonus, and trophic biomass trajectories.
    """
    s = _normalize_stressors(request)
    additive_risk = float(np.dot(_WEIGHTS, s))

    # Upper-triangular pairwise synergy sum
    synergy_raw = 0.0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            synergy_raw += float(_SYNERGY_MATRIX[i, j] * s[i] * s[j])

    if request.interaction_mode == InteractionMode.SYNERGISTIC:
        synergy_bonus = synergy_raw
        cumulative_risk = additive_risk + synergy_bonus
    else:
        synergy_bonus = 0.0
        cumulative_risk = additive_risk

    # Guild-specific stressor sensitivities (baseline equilibrium at B = [1, 1, 1, 1])
    # Indices: 0=acoustic, 1=particle, 2=thermal, 3=acid, 4=hypoxia, 5=fishing
    syn_scale = 1.0 + (
        synergy_bonus if request.interaction_mode == InteractionMode.SYNERGISTIC else 0.0
    )
    m_plankton = (0.18 * s[1] + 0.28 * s[2] + 0.35 * s[3]) * syn_scale
    m_forage = (0.25 * s[0] + 0.22 * s[1] + 0.24 * s[4] + 0.35 * s[5]) * syn_scale
    m_benthic = (0.32 * s[1] + 0.30 * s[3] + 0.30 * s[4]) * syn_scale
    m_apex = (0.34 * s[0] + 0.18 * s[2] + 0.20 * s[5]) * syn_scale

    # 4-tier Lotka-Volterra / bioenergetic coupled system calibrated so zero stress -> B=[1,1,1,1]
    def rhs(_t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        b1, b2, b3, b4 = np.maximum(0.0, y)
        # B1: plankton_larvae (logistic growth - predation by forage & benthic - stressor loss)
        r1 = 1.6
        db1 = b1 * (r1 * (1.0 - b1) - 0.30 * (b2 - 1.0) - 0.15 * (b3 - 1.0) - m_plankton)

        # B2: forage_fish (requires plankton B1 - mortality - self-limitation - apex predation)
        db2 = b2 * (1.25 * b1 - 0.10 - 0.90 * b2 - 0.25 * b4 - m_forage)

        # B3: benthic_invertebrates (coupled to detritus/B1 - predation by apex B4 - stressors)
        r3 = 0.75
        db3 = b3 * (r3 * (0.5 + 0.5 * b1 - b3) - 0.15 * (b4 - 1.0) - m_benthic)

        # B4: apex_marine_mammals (slow-growing predator coupled to prey B2 & B3 - stressors)
        r4 = 0.35
        prey_index = 0.70 * b2 + 0.30 * b3
        db4 = b4 * (r4 * (prey_index - b4) - m_apex)

        return np.array([db1, db2, db3, db4], dtype=np.float64)

    t_eval = np.linspace(0.0, float(request.years), request.years + 1, dtype=np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, float(request.years)),
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )

    guild_names = (
        "plankton_larvae",
        "forage_fish",
        "benthic_invertebrates",
        "apex_marine_mammals",
    )
    trajectories: dict[str, list[float]] = {}
    pct_changes: dict[str, float] = {}
    for idx, name in enumerate(guild_names):
        series = np.maximum(0.0, sol.y[idx])
        trajectories[name] = [round(float(v), 4) for v in series]
        pct_changes[name] = round(float((series[-1] - series[0]) / series[0] * 100.0), 2)

    return MultiStressorCascadeResult(
        interaction_mode=request.interaction_mode.value,
        normalized_stressors={
            "acoustic_pressure": round(float(s[0]), 4),
            "particle_motion": round(float(s[1]), 4),
            "thermal_anomaly": round(float(s[2]), 4),
            "acidification": round(float(s[3]), 4),
            "hypoxia": round(float(s[4]), 4),
            "fishing": round(float(s[5]), 4),
        },
        additive_risk_index=round(additive_risk, 4),
        synergistic_interaction_bonus=round(synergy_bonus, 4),
        cumulative_risk_index=round(cumulative_risk, 4),
        years=[round(float(t), 2) for t in sol.t],
        biomass_trajectories=trajectories,
        final_biomass_change_pct=pct_changes,
    )
