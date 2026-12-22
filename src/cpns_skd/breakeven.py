"""Deterministic break-even surge multiplier (M*) for 2026 SKD targets.

M* is the smallest applicant multiplier applied on top of the conservative
``Stress/High`` baseline at which the personal pass probability drops to the
safety threshold (default 0.90). The search is a deterministic bisection over
fixed-seed Monte Carlo draws, with explicit floor (already below threshold at
1x Stress) and cap (still at/above threshold at the extreme multiplier)
handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    M_STAR_CAP,
    M_STAR_FLOOR,
    M_STAR_SAFETY_THRESHOLD,
)
from .personal import (
    PersonalScoreDistribution,
    draw_personal_scores,
    personal_pass_probability,
)
from .simulate import simulate_eb_cutoffs

M_STAR_EVAL_SCENARIO = "MStarEval"


def _params_frame(
    target_param: pd.DataFrame | pd.Series | dict[str, Any],
    target_uuid: str | None = None,
) -> pd.DataFrame:
    if isinstance(target_param, pd.DataFrame):
        params = target_param.copy()
    elif isinstance(target_param, pd.Series):
        data = target_param.to_dict()
        if "target_uuid" not in data and target_param.name is not None:
            data["target_uuid"] = str(target_param.name)
        params = pd.DataFrame([data])
    else:
        params = pd.DataFrame([dict(target_param)])
    if "target_uuid" not in params.columns and target_uuid is not None:
        params["target_uuid"] = target_uuid
    if "target_uuid" in params.columns:
        params["target_uuid"] = params["target_uuid"].astype(str)
    return params


def _scenario_frame(
    scenario_row: pd.DataFrame | pd.Series | dict[str, Any],
    multiplier: float,
) -> pd.DataFrame:
    if isinstance(scenario_row, pd.DataFrame):
        base = scenario_row.iloc[0].to_dict()
    elif isinstance(scenario_row, pd.Series):
        base = scenario_row.to_dict()
    else:
        base = dict(scenario_row)
    row = {
        "target_uuid": base["target_uuid"],
        "formation_key": base.get("formation_key", base["target_uuid"]),
        "instansi": base.get("instansi", ""),
        "jabatan": base.get("jabatan", ""),
        "lokasi_formasi": base.get("lokasi_formasi", ""),
        "nama_pendidikan": base.get("nama_pendidikan", ""),
        "kuota": int(base["kuota"]),
        "scenario": M_STAR_EVAL_SCENARIO,
        "evidence_tier": base.get("evidence_tier", "Tier A"),
        "n_point": float(base["n_point"]) * multiplier,
        "n_low": float(base["n_low"]) * multiplier,
        "n_high": float(base["n_high"]) * multiplier,
        "pi_reuse": 0.0,
    }
    return pd.DataFrame([row])


def compute_breakeven_surge_multiplier(
    scenario_row: pd.DataFrame | pd.Series | dict[str, Any],
    target_param: pd.DataFrame | pd.Series | dict[str, Any],
    *,
    personal_distribution: PersonalScoreDistribution | None = None,
    personal_draws: dict[str, np.ndarray] | None = None,
    fixed_score: float = 440.0,
    baseline_pass_probability: float | None = None,
    tau_year: float = 15.0,
    delta_year: float = 0.0,
    n_iterations: int = 4000,
    seed: int = 20261213,
    threshold: float = M_STAR_SAFETY_THRESHOLD,
    min_multiplier: float = M_STAR_FLOOR,
    max_multiplier: float = M_STAR_CAP,
    tolerance: float = 0.01,
    max_bisection_steps: int = 40,
) -> dict[str, Any]:
    """Find the deterministic applicant surge multiplier where P(Lolos) hits threshold.

    ``scenario_row`` is the Stress/High baseline row (or FinalBKN fallback);
    ``target_param`` is the corresponding EB parameter row. The returned dict
    always contains numeric ``m_star`` within ``[min_multiplier, max_multiplier]``
    plus ``m_star_status`` (``found``, ``floor_below_threshold``,
    ``floor_at_threshold``, or ``capped_above_threshold``).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be within (0, 1]")
    if min_multiplier >= max_multiplier:
        raise ValueError("min_multiplier must be < max_multiplier")
    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    if personal_draws is None and personal_distribution is not None:
        personal_draws = draw_personal_scores(
            personal_distribution,
            np.random.default_rng(seed + 999983),
            n_iterations,
        )
    if personal_draws is not None:
        draw_length = len(next(iter(personal_draws.values())))
        if draw_length != n_iterations:
            raise ValueError("personal_draws length must match n_iterations")

    params = _params_frame(target_param, target_uuid=str(_scenario_frame(scenario_row, 1.0).loc[0, "target_uuid"]))

    def pass_probability(multiplier: float) -> float:
        scenario = _scenario_frame(scenario_row, multiplier)
        samples: dict[str, np.ndarray] = {}
        simulate_eb_cutoffs(
            scenario,
            params,
            tau_year=tau_year,
            delta_year=delta_year,
            n_iterations=n_iterations,
            seed=seed,
            cutoff_samples=samples,
        )
        prefix = f"{scenario.loc[0, 'target_uuid']}|{M_STAR_EVAL_SCENARIO}"
        cutoffs = samples[prefix]
        if personal_draws is not None:
            return float(personal_pass_probability(cutoffs, personal_draws))
        return float(np.mean(cutoffs <= float(fixed_score)))

    probability_min = (
        float(baseline_pass_probability)
        if baseline_pass_probability is not None
        else pass_probability(min_multiplier)
    )
    if probability_min < threshold:
        return {
            "m_star": float(min_multiplier),
            "m_star_status": "floor_below_threshold",
            "m_star_pass_probability": probability_min,
            "m_star_threshold": float(threshold),
        }
    if probability_min == threshold:
        return {
            "m_star": float(min_multiplier),
            "m_star_status": "floor_at_threshold",
            "m_star_pass_probability": probability_min,
            "m_star_threshold": float(threshold),
        }
    probability_max = pass_probability(max_multiplier)
    if probability_max >= threshold:
        return {
            "m_star": float(max_multiplier),
            "m_star_status": "capped_above_threshold",
            "m_star_pass_probability": probability_max,
            "m_star_threshold": float(threshold),
        }

    low = float(min_multiplier)
    high = float(max_multiplier)
    probability_high = probability_max
    for _ in range(max_bisection_steps):
        if high - low <= tolerance:
            break
        mid = 0.5 * (low + high)
        probability_mid = pass_probability(mid)
        if probability_mid <= threshold:
            high = mid
            probability_high = probability_mid
        else:
            low = mid
    return {
        "m_star": float(high),
        "m_star_status": "found",
        "m_star_pass_probability": probability_high,
        "m_star_threshold": float(threshold),
    }
