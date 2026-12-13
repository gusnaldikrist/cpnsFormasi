"""Personal score mode: $S_{me}$ distribution, subtest PG risk, score gap (ticket 05).

Config (YAML or JSON) accepts, per subtest (TWK/TIU/TKP):
- explicit overrides: ``subtest_overrides: {tiu: {mean: 95, std: 12}}``
- entries from ``skd_history`` / ``tryouts`` (each ``{twk, tiu, tkp, date?, weight?}``),
  combined with optional recency weighting (``recency_half_life_days``).

Resolution order per subtest: override > weighted entry mean/std > defaults.
Scores are validated strictly against subtest bounds (TWK<=150, TIU<=175,
TKP<=225). In Monte Carlo, personal subtest draws are independent normals
clipped to those bounds; a draw passes only if every subtest clears its
passing grade AND the total beats the simulated cutoff. The 80% score gap
adds points to the total only (subtest PG risk unchanged), so a weak
subtest can make the gap unreachable -- that bottleneck is reported via
the marginal PG risks instead of being hidden.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from .constants import DEFAULT_PERSONAL_STD, PG_FLOOR, SCORE_CEILING, SUBTEST_MAX, SUBTEST_PG

SUBTESTS = ("twk", "tiu", "tkp")


def _allocate_fixed_total(total: float) -> dict[str, float]:
    """Deterministic subtest split within [PG, MAX] summing exactly to ``total``."""
    excess = total - float(PG_FLOOR)
    headrooms = {name: float(SUBTEST_MAX[name] - SUBTEST_PG[name]) for name in SUBTESTS}
    total_headroom = sum(headrooms.values())
    return {
        name: float(SUBTEST_PG[name]) + excess * (headrooms[name] / total_headroom)
        for name in SUBTESTS
    }


@dataclass
class PersonalScoreDistribution:
    mean: dict[str, float]
    std: dict[str, float]
    sources: dict[str, str] = field(default_factory=dict)
    mode: str = "stochastic"
    fixed_total: float | None = None

    @property
    def expected_total(self) -> float:
        if self.fixed_total is not None:
            return float(self.fixed_total)
        return float(sum(self.mean[name] for name in SUBTESTS))

    def pg_risk(self) -> dict[str, float]:
        """Marginal P(subtest < passing grade) per subtest (analytic normal or fixed)."""
        if self.mode == "fixed_skd_2024":
            return {name: 0.0 for name in SUBTESTS}
        risks: dict[str, float] = {}
        for name in SUBTESTS:
            if self.std[name] == 0.0:
                risks[name] = 0.0 if self.mean[name] >= SUBTEST_PG[name] else 1.0
            else:
                risks[name] = float(stats.norm.cdf((SUBTEST_PG[name] - self.mean[name]) / self.std[name]))
        return risks

    def pg_pass_all_probability(self) -> float:
        return float(np.prod([1.0 - risk for risk in self.pg_risk().values()]))

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "fixed_total": self.fixed_total,
            "mean": self.mean,
            "std": self.std,
            "sources": self.sources,
            "expected_total": self.expected_total,
            "pg_risk": self.pg_risk(),
            "pg_pass_all_probability": self.pg_pass_all_probability(),
        }


def _validate_score(name: str, value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} score must be numeric, got {value!r}") from error
    if not 0 <= numeric <= SUBTEST_MAX[name]:
        raise ValueError(f"{name} score {numeric} outside [0, {SUBTEST_MAX[name]}]")
    return numeric


def _parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError as error:
        raise ValueError(f"invalid entry date: {value!r}") from error


def _entry_weights(entries: list[dict[str, Any]], recency_half_life_days: float | None) -> np.ndarray:
    weights: list[float] = []
    dates = [_parse_date(entry.get("date")) for entry in entries]
    reference = max([d for d in dates if d is not None], default=None)
    for entry, entry_date in zip(entries, dates):
        base = float(entry.get("weight", 1.0))
        if base <= 0:
            raise ValueError("entry weight must be > 0")
        if recency_half_life_days is not None and entry_date is not None and reference is not None:
            age_days = (reference - entry_date).days
            base *= 0.5 ** (age_days / recency_half_life_days)
        weights.append(base)
    return np.asarray(weights, dtype=float)


def _weighted_mean_std(values: np.ndarray, weights: np.ndarray, default_std: float) -> tuple[float, float]:
    total_weight = float(weights.sum())
    mean = float(np.sum(values * weights) / total_weight)
    if len(values) < 2 or total_weight <= 0:
        return mean, default_std
    variance = float(np.sum(weights * (values - mean) ** 2) / total_weight)
    std = float(np.sqrt(variance))
    return mean, std if std > 0 else default_std


def load_personal_config(path: Path) -> PersonalScoreDistribution:
    """Load and validate a personal score config (YAML or JSON)."""
    if not path.exists():
        raise ValueError(f"personal config not found: {path}")
    if path.suffix.casefold() == ".json":
        config = json.loads(path.read_text(encoding="utf-8"))
    else:
        import yaml

        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("personal config must be a mapping at top level")

    fixed_raw = config.get("fixed_skd_2024", config.get("fixed_total"))
    if fixed_raw is not None:
        try:
            fixed_total = float(fixed_raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"fixed_skd_2024 must be numeric, got {fixed_raw!r}") from error
        if not PG_FLOOR <= fixed_total <= SCORE_CEILING:
            raise ValueError(
                f"fixed_skd_2024 score {fixed_total} outside valid carry-over range [{PG_FLOOR}, {SCORE_CEILING}]"
            )
        subtests_raw = config.get("fixed_subtests")
        if subtests_raw is not None:
            if not isinstance(subtests_raw, dict):
                raise ValueError("fixed_subtests must be a mapping with twk/tiu/tkp")
            mean_fixed = {name: _validate_score(name, subtests_raw.get(name)) for name in SUBTESTS}
            for name in SUBTESTS:
                if mean_fixed[name] < SUBTEST_PG[name]:
                    raise ValueError(
                        f"fixed_subtests.{name} ({mean_fixed[name]}) below passing grade {SUBTEST_PG[name]}"
                    )
            if abs(sum(mean_fixed.values()) - fixed_total) > 1e-6:
                raise ValueError("fixed_subtests must sum to fixed_skd_2024")
        else:
            mean_fixed = _allocate_fixed_total(fixed_total)
        return PersonalScoreDistribution(
            mean=mean_fixed,
            std={name: 0.0 for name in SUBTESTS},
            sources={name: "fixed_skd_2024" for name in SUBTESTS},
            mode="fixed_skd_2024",
            fixed_total=fixed_total,
        )

    recency = config.get("recency_half_life_days")
    recency_half_life = float(recency) if recency is not None else None
    if recency_half_life is not None and recency_half_life <= 0:
        raise ValueError("recency_half_life_days must be > 0")

    entries: list[dict[str, Any]] = []
    for section in ("skd_history", "tryouts"):
        section_entries = config.get(section) or []
        if not isinstance(section_entries, list):
            raise ValueError(f"{section} must be a list of score entries")
        for entry in section_entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{section} entries must be mappings with twk/tiu/tkp")
            entries.append(entry)
    weights = _entry_weights(entries, recency_half_life) if entries else np.array([], dtype=float)

    overrides = config.get("subtest_overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("subtest_overrides must be a mapping per subtest")

    configured_default = config.get("default_std") or {}
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    sources: dict[str, str] = {}
    for name in SUBTESTS:
        default_std = float(configured_default.get(name, DEFAULT_PERSONAL_STD[name]))
        if default_std <= 0:
            raise ValueError(f"default_std for {name} must be > 0")
        override = overrides.get(name)
        if override is not None:
            if not isinstance(override, dict) or "mean" not in override:
                raise ValueError(f"subtest_overrides.{name} requires a mean")
            mean[name] = _validate_score(name, override["mean"])
            override_std = float(override.get("std", default_std))
            if override_std < 0:
                raise ValueError(f"subtest_overrides.{name}.std must be >= 0")
            std[name] = override_std
            sources[name] = "override"
            continue
        present = [
            (index, entry) for index, entry in enumerate(entries) if entry.get(name) is not None
        ]
        if not present:
            raise ValueError(
                f"no personal data for subtest {name}: add skd_history/tryouts entries or a subtest override"
            )
        values = np.array([_validate_score(name, entry[name]) for _, entry in present], dtype=float)
        present_weights = weights[[index for index, _ in present]]
        mean[name], std[name] = _weighted_mean_std(values, present_weights, default_std)
        sources[name] = "entries"
    return PersonalScoreDistribution(mean=mean, std=std, sources=sources)


def draw_personal_scores(
    distribution: PersonalScoreDistribution, rng: np.random.Generator, n_draws: int
) -> dict[str, np.ndarray]:
    """Independent clipped normal draws (or exact constants when std == 0)."""
    draws: dict[str, np.ndarray] = {}
    for name in SUBTESTS:
        if distribution.std[name] == 0.0:
            draws[name] = np.full(n_draws, float(distribution.mean[name]), dtype=float)
        else:
            draws[name] = np.clip(
                rng.normal(distribution.mean[name], distribution.std[name], size=n_draws),
                0,
                SUBTEST_MAX[name],
            )
    return draws


def personal_pass_mask(personal_draws: dict[str, np.ndarray]) -> np.ndarray:
    """True where every subtest clears its passing grade."""
    mask = np.ones(len(personal_draws["twk"]), dtype=bool)
    for name in SUBTESTS:
        mask &= personal_draws[name] >= SUBTEST_PG[name]
    return mask


def personal_pass_probability(
    cutoff_samples: np.ndarray, personal_draws: dict[str, np.ndarray]
) -> float:
    """P(all subtest PG pass AND personal total >= cutoff) over paired draws."""
    total = sum(personal_draws[name] for name in SUBTESTS)
    return float(np.mean(personal_pass_mask(personal_draws) & (total >= cutoff_samples)))


def score_gap_for_target_probability(
    cutoff_samples: np.ndarray,
    personal_draws: dict[str, np.ndarray],
    *,
    target_probability: float = 0.80,
    max_gap: int = 250,
) -> tuple[int | None, float]:
    """Smallest integer total-score gap reaching ``target_probability`` (or None).

    The gap shifts the personal total only; subtest PG outcomes are held
    fixed, so a weak subtest can cap the attainable probability below the
    target and the gap is then unreachable (``None``).
    """
    total = sum(personal_draws[name] for name in SUBTESTS)
    pg_ok = personal_pass_mask(personal_draws)

    def probability(gap: int) -> float:
        return float(np.mean(pg_ok & (total + gap >= cutoff_samples)))

    prob_at_zero = probability(0)
    if prob_at_zero >= target_probability:
        return 0, prob_at_zero
    if probability(max_gap) < target_probability:
        return None, prob_at_zero
    low, high = 1, max_gap
    while low < high:
        mid = (low + high) // 2
        if probability(mid) >= target_probability:
            high = mid
        else:
            low = mid + 1
    return int(low), prob_at_zero
