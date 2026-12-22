"""Fast exact sufficient-statistic model refits and simulation for backtests.

The fold fits used by the ex-ante LOFO/LOIO backtest differ from the full
fit only by removing a handful of formations (one formation for LOFO, one
agency for LOIO). Pre-aggregating sufficient statistics lets each fold fit
reproduce ``fit_from_aggregates`` without re-concatenating individual PG
scores or re-running the residual loops on all formations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cpns_measure.location import classify_location_region

from .model_eb import (
    EbModel,
    canonical_instansi,
    estimate_region_pg_logodds_shifts,
    fit_joint_score_from_sufficient,
    target_parameter_row,
)
from .simulate import _simulate_cutoff_draws


class FastPooledScores:
    """Exact linear-interpolated quantiles of pooled scores after key removal."""

    def __init__(self, pg_scores: dict[str, np.ndarray]) -> None:
        self.by_key = {
            str(key): np.sort(np.asarray(values, dtype=float))
            for key, values in pg_scores.items()
            if len(values) > 0
        }
        self.global_sorted = (
            np.sort(np.concatenate(list(self.by_key.values()))) if self.by_key else np.array([], dtype=float)
        )
        self.total_n = int(len(self.global_sorted))

    def _removed_sorted(self, exclude_keys: set[str]) -> np.ndarray:
        arrays = [self.by_key[key] for key in exclude_keys if key in self.by_key]
        if not arrays:
            return np.array([], dtype=float)
        return np.sort(np.concatenate(arrays)) if len(arrays) > 1 else arrays[0]

    def quantile(self, probability: float, exclude_keys: set[str]) -> float | None:
        return self.quantile_with_removed(probability, self._removed_sorted(exclude_keys))

    def quantile_with_removed(self, probability: float, removed: np.ndarray) -> float | None:
        remaining_n = self.total_n - len(removed)
        if remaining_n <= 0:
            return None
        probability = float(np.clip(probability, 0.0, 1.0))
        position = probability * (remaining_n - 1)
        low_rank = int(np.floor(position))
        high_rank = int(np.ceil(position))
        global_sorted = self.global_sorted

        def kth(rank: int) -> float:
            left, right = 0, len(global_sorted) - 1
            while left < right:
                mid = (left + right) // 2
                value = global_sorted[mid]
                count = int(np.searchsorted(global_sorted, value, side="right"))
                if len(removed):
                    count -= int(np.searchsorted(removed, value, side="right"))
                if count > rank:
                    right = mid
                else:
                    left = mid + 1
            return float(global_sorted[left])

        low_value = kth(low_rank)
        high_value = low_value if high_rank == low_rank else kth(high_rank)
        fraction = position - low_rank
        return float(low_value + fraction * (high_value - low_value))


target_parameter_row_fast = target_parameter_row


def _beta_prior_from_sums(
    count_valid: float,
    sum_success: float,
    sum_total: float,
    sum_success_sq_over_total: float,
    sum_total_sq: float,
) -> tuple[float, float]:
    """Sufficient-statistic replica of ``beta_prior_moments``."""
    if count_valid <= 0 or sum_total <= 0:
        return 1.0, 1.0
    mean_rate = float(np.clip(sum_success / sum_total, 1e-4, 1.0 - 1e-4))
    if count_valid >= 2:
        q_stat = (
            sum_success_sq_over_total
            - 2.0 * mean_rate * sum_success
            + mean_rate * mean_rate * sum_total
        )
        denom = sum_total - count_valid - sum_total_sq / sum_total + 1.0
        if denom > 0:
            rho = (q_stat / (mean_rate * (1.0 - mean_rate)) - (count_valid - 1.0)) / denom
        else:
            rho = 0.0
    else:
        rho = 0.0
    if rho <= 0:
        concentration = 1_000.0
    else:
        rho = min(rho, 1.0 - 1e-4)
        concentration = (1.0 - rho) / rho
    concentration = float(np.clip(concentration, 0.5, 10_000.0))
    return mean_rate * concentration, (1.0 - mean_rate) * concentration


class SufficientFoldFitter:
    """Reusable sufficient statistics for leave-one-out / leave-agency-out fits."""

    def __init__(
        self,
        per_formation: pd.DataFrame,
        pg_scores: dict[str, np.ndarray],
        audit: dict[str, Any],
    ) -> None:
        self.audit = dict(audit)
        frame = per_formation.reset_index(drop=True)
        self.frame = frame
        self.n_rows = int(len(frame))
        self.keys = frame["formation_key"].astype(str).to_numpy()
        self.key_to_idx = {str(key): idx for idx, key in enumerate(self.keys)}

        self._peserta = pd.to_numeric(frame["n_peserta_2024"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self._hadir = pd.to_numeric(frame["n_hadir_2024"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self._pg = pd.to_numeric(frame["n_pg_2024"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self._non2024 = pd.to_numeric(frame["n_non2024"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self._censored = frame["censored_hist"].astype(bool).to_numpy()
        self._job_labels = frame["job_family"].astype(str).to_numpy()
        self._agency_labels = frame["instansi"].map(canonical_instansi).astype(str).to_numpy()
        self._breadth_labels = frame["breadth"].astype(str).to_numpy()
        if "location_region" in frame.columns:
            self._region_labels = frame["location_region"].astype(str).to_numpy()
        else:
            loc_col = frame.get("lokasi_formasi", pd.Series("", index=frame.index))
            kota_col = frame.get("kota_kab_formasi", pd.Series(None, index=frame.index))
            self._region_labels = np.asarray(
                [
                    classify_location_region(loc, kota, instansi=inst)
                    for loc, kota, inst in zip(loc_col, kota_col, frame["instansi"])
                ],
                dtype=str,
            )
        self._raw_instansi = frame["instansi"].astype(str).to_numpy()

        self._job_categories = sorted(set(self._job_labels))
        self._agency_categories = sorted(set(self._agency_labels))
        self._breadth_categories = sorted(set(self._breadth_labels))
        self._region_categories = sorted(set(self._region_labels))
        self._job_code = self._codes(self._job_labels, self._job_categories)
        self._agency_code = self._codes(self._agency_labels, self._agency_categories)
        self._breadth_code = self._codes(self._breadth_labels, self._breadth_categories)
        self._region_code = self._codes(self._region_labels, self._region_categories)
        self._agency_family_keys = sorted(
            set(zip(self._agency_labels.tolist(), self._job_labels.tolist()))
        )
        self._agency_family_code = self._codes(
            list(zip(self._agency_labels.tolist(), self._job_labels.tolist())),
            self._agency_family_keys,
        )
        self._agency_region_keys = sorted(
            set(zip(self._agency_labels.tolist(), self._region_labels.tolist()))
        )
        self._agency_region_code = self._codes(
            list(zip(self._agency_labels.tolist(), self._region_labels.tolist())),
            self._agency_region_keys,
        )

        # Row-level PG score sufficient statistics per formation.
        self._score_n = np.zeros(self.n_rows, dtype=float)
        self._score_sum = np.zeros(self.n_rows, dtype=float)
        self._score_sumsq = np.zeros(self.n_rows, dtype=float)
        self._pg_scores = pg_scores
        for key, idx in self.key_to_idx.items():
            values = pg_scores.get(key)
            if values is None or len(values) == 0:
                continue
            arr = np.asarray(values, dtype=float)
            self._score_n[idx] = float(len(arr))
            self._score_sum[idx] = float(arr.sum())
            self._score_sumsq[idx] = float(np.dot(arr, arr))

        # Centered joint ridge design sufficient statistics (only formations
        # with at least one PG score contribute).
        positive = self._score_n > 0
        idx_positive = np.where(positive)[0]
        self._design_agency_categories = sorted(set(self._agency_labels[idx_positive].tolist()))
        self._design_job_categories = sorted(set(self._job_labels[idx_positive].tolist()))
        self._design_breadth_categories = sorted(set(self._breadth_labels[idx_positive].tolist()))
        self._design_region_categories = sorted(set(self._region_labels[idx_positive].tolist()))
        design_lookup_agency = {v: i for i, v in enumerate(self._design_agency_categories)}
        design_lookup_job = {v: i for i, v in enumerate(self._design_job_categories)}
        design_lookup_breadth = {v: i for i, v in enumerate(self._design_breadth_categories)}
        design_lookup_region = {v: i for i, v in enumerate(self._design_region_categories)}
        self._design_agency_code = np.asarray(
            [design_lookup_agency.get(v, -1) for v in self._agency_labels], dtype=int
        )
        self._design_job_code = np.asarray(
            [design_lookup_job.get(v, -1) for v in self._job_labels], dtype=int
        )
        self._design_breadth_code = np.asarray(
            [design_lookup_breadth.get(v, -1) for v in self._breadth_labels], dtype=int
        )
        self._design_region_code = np.asarray(
            [design_lookup_region.get(v, -1) for v in self._region_labels], dtype=int
        )
        self._design_n_agency = len(self._design_agency_categories)
        self._design_n_job = len(self._design_job_categories)
        self._design_n_breadth = len(self._design_breadth_categories)
        self._design_n_region = len(self._design_region_categories)
        self._design_columns = (
            self._design_n_agency
            + self._design_n_job
            + self._design_n_breadth
            + self._design_n_region
        )
        offset_job = self._design_n_agency
        offset_breadth = offset_job + self._design_n_job
        offset_region = offset_breadth + self._design_n_breadth
        self._design_codes = np.column_stack(
            [
                self._design_agency_code,
                np.where(self._design_job_code >= 0, offset_job + self._design_job_code, -1),
                np.where(self._design_breadth_code >= 0, offset_breadth + self._design_breadth_code, -1),
                np.where(self._design_region_code >= 0, offset_region + self._design_region_code, -1),
            ]
        )
        self._design_matrix_all_totals = self._build_design_totals(idx_positive)
        self._within_row_ss = np.where(
            positive,
            self._score_sumsq
            - np.divide(
                self._score_sum**2,
                self._score_n,
                out=np.zeros_like(self._score_n),
                where=positive,
            ),
            0.0,
        )
        self._within_row_dof = np.where(positive, self._score_n - 1.0, 0.0)
        self._design_total_ss_within = float(self._within_row_ss.sum())
        self._design_total_dof_within = float(self._within_row_dof.sum())

        # Rate/prior aggregates remain row-based sufficient statistics.
        self._rate_totals = self._build_rate_totals()
        self._residual_rows = np.where(self._score_n >= 3)[0]
        self._residual_job_code = self._design_job_code[self._residual_rows]
        self._residual_breadth_code = self._design_breadth_code[self._residual_rows]
        self._residual_agency_code = self._design_agency_code[self._residual_rows]
        self._residual_region_code = self._design_region_code[self._residual_rows]
        self._residual_mean = (
            self._score_sum[self._residual_rows] / self._score_n[self._residual_rows]
        )
        self._residual_n = self._score_n[self._residual_rows]
        self._all_score_keys = [
            self.keys[idx] for idx in range(self.n_rows) if self._score_n[idx] > 0
        ]

    @staticmethod
    def _codes(values: list[Any] | np.ndarray, categories: list[Any]) -> np.ndarray:
        lookup = {value: idx for idx, value in enumerate(categories)}
        return np.asarray([lookup[value] for value in values], dtype=int)

    def _build_design_matrix(
        self, row_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = row_indices[self._score_n[row_indices] > 0]
        if len(indices) == 0:
            return (
                np.zeros((0, self._design_columns), dtype=float),
                np.zeros(0, dtype=float),
                np.zeros(0, dtype=float),
                np.zeros(0, dtype=float),
            )
        design = np.zeros((len(indices), self._design_columns), dtype=float)
        selector = np.arange(len(indices))
        codes = self._design_codes[indices]
        for col in range(codes.shape[1]):
            valid = codes[:, col] >= 0
            if valid.any():
                design[selector[valid], codes[valid, col]] = 1.0
        return (
            design,
            self._score_n[indices],
            self._score_sum[indices],
            self._score_sumsq[indices],
        )

    def _build_design_totals(self, row_indices: np.ndarray) -> dict[str, Any]:
        design, n_sel, s_sel, sq_sel = self._build_design_matrix(row_indices)
        total_n = float(n_sel.sum())
        total_sum = float(s_sel.sum())
        total_sq = float(sq_sel.sum())
        return {
            "gram_raw": design.T @ (design * n_sel[:, None]) if len(n_sel) else np.zeros((self._design_columns, self._design_columns)),
            "category_weights": design.T @ n_sel if len(n_sel) else np.zeros(self._design_columns),
            "category_score_sums": design.T @ s_sel if len(n_sel) else np.zeros(self._design_columns),
            "total_n": total_n,
            "total_sum": total_sum,
            "total_sq": total_sq,
        }

    def _build_rate_totals(self) -> dict[str, Any]:
        valid_hadir = self._peserta > 0
        valid_pg = self._hadir > 0
        hadir_contrib = {
            "count": valid_hadir.astype(float),
            "sum_s": np.where(valid_hadir, self._hadir, 0.0),
            "sum_n": np.where(valid_hadir, self._peserta, 0.0),
            "sum_s2_over_n": np.where(
                valid_hadir, np.divide(self._hadir**2, self._peserta, out=np.zeros_like(self._peserta), where=valid_hadir), 0.0
            ),
            "sum_n2": np.where(valid_hadir, self._peserta**2, 0.0),
        }
        pg_contrib = {
            "count": valid_pg.astype(float),
            "sum_s": np.where(valid_pg, self._pg, 0.0),
            "sum_n": np.where(valid_pg, self._hadir, 0.0),
            "sum_s2_over_n": np.where(
                valid_pg, np.divide(self._pg**2, self._hadir, out=np.zeros_like(self._hadir), where=valid_pg), 0.0
            ),
            "sum_n2": np.where(valid_pg, self._hadir**2, 0.0),
        }

        return {
            "valid_hadir": valid_hadir,
            "valid_pg": valid_pg,
            "hadir_prior_contrib": hadir_contrib,
            "pg_prior_contrib": pg_contrib,
            "row_count": np.ones(self.n_rows, dtype=float),
        }

    def _fold_columns(self, excluded_idx: np.ndarray) -> dict[str, Any]:
        keep = np.ones(self.n_rows, dtype=bool)
        keep[excluded_idx] = False
        n_keep = int(keep.sum())

        # Row/rate/prior group totals after removing excluded rows.
        job_codes = self._job_code[excluded_idx]
        agency_codes = self._agency_code[excluded_idx]
        breadth_codes = self._breadth_code[excluded_idx]
        agency_family_codes = self._agency_family_code[excluded_idx]
        agency_region_codes = self._agency_region_code[excluded_idx]
        n_groups = {
            "job": len(self._job_categories),
            "agency": len(self._agency_categories),
            "breadth": len(self._breadth_categories),
            "agency_family": len(self._agency_family_keys),
            "agency_region": len(self._agency_region_keys),
        }
        rem_count = {
            "job": np.bincount(self._job_code, minlength=n_groups["job"]) - np.bincount(job_codes, minlength=n_groups["job"]),
            "agency": np.bincount(self._agency_code, minlength=n_groups["agency"]) - np.bincount(agency_codes, minlength=n_groups["agency"]),
            "breadth": np.bincount(self._breadth_code, minlength=n_groups["breadth"]) - np.bincount(breadth_codes, minlength=n_groups["breadth"]),
            "agency_family": np.bincount(self._agency_family_code, minlength=n_groups["agency_family"]) - np.bincount(agency_family_codes, minlength=n_groups["agency_family"]),
            "agency_region": np.bincount(self._agency_region_code, minlength=n_groups["agency_region"]) - np.bincount(agency_region_codes, minlength=n_groups["agency_region"]),
        }
        return {
            "keep": keep,
            "n_keep": n_keep,
            "excluded_idx": excluded_idx,
            "excluded_codes": {
                "job": job_codes,
                "agency": agency_codes,
                "breadth": breadth_codes,
                "agency_family": agency_family_codes,
                "agency_region": agency_region_codes,
            },
            "remaining_count": rem_count,
            "n_groups": n_groups,
        }

    def _family_priors(
        self,
        fold: dict[str, Any],
        contrib: dict[str, np.ndarray],
        *,
        min_formations: int = 3,
    ) -> dict[str, tuple[float, float]]:
        excluded = fold["excluded_idx"]
        job_codes = fold["excluded_codes"]["job"]
        n_jobs = fold["n_groups"]["job"]
        base = {name: np.bincount(self._job_code, weights=values, minlength=n_jobs) for name, values in contrib.items()}
        removed = {name: np.bincount(job_codes, weights=values[excluded], minlength=n_jobs) for name, values in contrib.items()}
        result: dict[str, tuple[float, float]] = {}
        for idx, family in enumerate(self._job_categories):
            if fold["remaining_count"]["job"][idx] < min_formations:
                continue
            sums = {name: base[name][idx] - removed[name][idx] for name in contrib}
            if sums["count"] <= 0 or sums["sum_n"] <= 0:
                continue
            result[str(family)] = _beta_prior_from_sums(
                sums["count"], sums["sum_s"], sums["sum_n"], sums["sum_s2_over_n"], sums["sum_n2"]
            )
        return result

    def _agency_within_kappas(
        self,
        fold: dict[str, Any],
        contrib: dict[str, np.ndarray],
    ) -> dict[str, float]:
        excluded = fold["excluded_idx"]
        agency_codes = fold["excluded_codes"]["agency"]
        n_agencies = fold["n_groups"]["agency"]
        base = {name: np.bincount(self._agency_code, weights=values, minlength=n_agencies) for name, values in contrib.items()}
        removed = {name: np.bincount(agency_codes, weights=values[excluded], minlength=n_agencies) for name, values in contrib.items()}
        result: dict[str, float] = {}
        for idx, agency in enumerate(self._agency_categories):
            if fold["remaining_count"]["agency"][idx] < 2:
                continue
            sums = {name: base[name][idx] - removed[name][idx] for name in contrib}
            alpha_w, beta_w = _beta_prior_from_sums(
                sums["count"], sums["sum_s"], sums["sum_n"], sums["sum_s2_over_n"], sums["sum_n2"]
            )
            result[str(agency)] = float(alpha_w + beta_w)
        return result

    def _global_prior(self, fold: dict[str, Any], contrib: dict[str, np.ndarray]) -> tuple[float, float]:
        excluded = fold["excluded_idx"]
        sums = {name: float(np.sum(values)) - float(np.sum(values[excluded])) for name, values in contrib.items()}
        return _beta_prior_from_sums(
            sums["count"], sums["sum_s"], sums["sum_n"], sums["sum_s2_over_n"], sums["sum_n2"]
        )

    def _build_agg_dicts(self, fold: dict[str, Any]) -> dict[str, dict[Any, tuple[float, float]]]:
        excluded = fold["excluded_idx"]
        excluded_hadir = self._hadir[excluded]
        excluded_peserta = self._peserta[excluded]
        excluded_pg = self._pg[excluded]

        def aggregate_pair(
            key_codes_all: np.ndarray,
            key_codes_excluded: np.ndarray,
            key_values: list[Any],
            n_groups: int,
            count_key: str,
            numerator_all: np.ndarray,
            denominator_all: np.ndarray,
            numerator_excluded: np.ndarray,
            denominator_excluded: np.ndarray,
        ) -> dict[Any, tuple[float, float]]:
            base_numerator = np.bincount(key_codes_all, weights=numerator_all, minlength=n_groups)
            base_denominator = np.bincount(key_codes_all, weights=denominator_all, minlength=n_groups)
            removed_numerator = np.bincount(key_codes_excluded, weights=numerator_excluded, minlength=n_groups)
            removed_denominator = np.bincount(key_codes_excluded, weights=denominator_excluded, minlength=n_groups)
            remaining_counts = fold["remaining_count"][count_key]
            return {
                key: (
                    float(base_numerator[idx] - removed_numerator[idx]),
                    float(base_denominator[idx] - removed_denominator[idx]),
                )
                for idx, key in enumerate(key_values)
                if remaining_counts[idx] > 0
            }

        job_codes = fold["excluded_codes"]["job"]
        agency_codes = fold["excluded_codes"]["agency"]
        agency_family_codes = fold["excluded_codes"]["agency_family"]
        agency_region_codes = fold["excluded_codes"]["agency_region"]
        job_keys = [str(name) for name in self._job_categories]
        agency_keys = [str(name) for name in self._agency_categories]
        agency_family_keys = [(str(agency), str(family)) for agency, family in self._agency_family_keys]
        agency_region_keys = [(str(agency), str(region)) for agency, region in self._agency_region_keys]
        return {
            "hadir_by_family": aggregate_pair(
                self._job_code, job_codes, job_keys, fold["n_groups"]["job"],
                "job", self._hadir, self._peserta, excluded_hadir, excluded_peserta,
            ),
            "pg_by_family": aggregate_pair(
                self._job_code, job_codes, job_keys, fold["n_groups"]["job"],
                "job", self._pg, self._hadir, excluded_pg, excluded_hadir,
            ),
            "hadir_by_agency": aggregate_pair(
                self._agency_code, agency_codes, agency_keys, fold["n_groups"]["agency"],
                "agency", self._hadir, self._peserta, excluded_hadir, excluded_peserta,
            ),
            "pg_by_agency": aggregate_pair(
                self._agency_code, agency_codes, agency_keys, fold["n_groups"]["agency"],
                "agency", self._pg, self._hadir, excluded_pg, excluded_hadir,
            ),
            "hadir_by_agency_family": aggregate_pair(
                self._agency_family_code, agency_family_codes, agency_family_keys,
                fold["n_groups"]["agency_family"], "agency_family",
                self._hadir, self._peserta, excluded_hadir, excluded_peserta,
            ),
            "pg_by_agency_family": aggregate_pair(
                self._agency_family_code, agency_family_codes, agency_family_keys,
                fold["n_groups"]["agency_family"], "agency_family",
                self._pg, self._hadir, excluded_pg, excluded_hadir,
            ),
            "pg_by_agency_region": aggregate_pair(
                self._agency_region_code, agency_region_codes, agency_region_keys,
                fold["n_groups"]["agency_region"], "agency_region",
                self._pg, self._hadir, excluded_pg, excluded_hadir,
            ),
        }

    def fit(
        self,
        exclude_keys: set[str] | list[str] | None = None,
        *,
        tau_year: float = 0.0,
        estimate_skew: bool = False,
    ) -> EbModel:
        excluded_idx = np.asarray(
            sorted(self.key_to_idx[str(key)] for key in (exclude_keys or []) if str(key) in self.key_to_idx),
            dtype=int,
        )
        fold = self._fold_columns(excluded_idx)
        keep = fold["keep"]

        model = EbModel(tau_year=float(tau_year))
        model.corpus_instansi = {
            self._agency_categories[idx]
            for idx in range(len(self._agency_categories))
            if fold["remaining_count"]["agency"][idx] > 0
        }

        model.hadir_prior_global = self._global_prior(fold, self._rate_totals["hadir_prior_contrib"])
        model.pg_prior_global = self._global_prior(fold, self._rate_totals["pg_prior_contrib"])
        model.hadir_prior_by_family = self._family_priors(fold, self._rate_totals["hadir_prior_contrib"])
        model.pg_prior_by_family = self._family_priors(fold, self._rate_totals["pg_prior_contrib"])
        model.hadir_prior_unseen_by_family = self._family_priors(
            fold, self._rate_totals["hadir_prior_contrib"], min_formations=1
        )
        model.pg_prior_unseen_by_family = self._family_priors(
            fold, self._rate_totals["pg_prior_contrib"], min_formations=1
        )
        model.hadir_prior_unseen_global = model.hadir_prior_global
        model.pg_prior_unseen_global = model.pg_prior_global
        model.hadir_within_kappa_by_agency = self._agency_within_kappas(
            fold, self._rate_totals["hadir_prior_contrib"]
        )
        model.pg_within_kappa_by_agency = self._agency_within_kappas(
            fold, self._rate_totals["pg_prior_contrib"]
        )
        aggs = self._build_agg_dicts(fold)
        model.hadir_agg_by_family = aggs["hadir_by_family"]
        model.pg_agg_by_family = aggs["pg_by_family"]
        model.hadir_agg_by_agency = aggs["hadir_by_agency"]
        model.pg_agg_by_agency = aggs["pg_by_agency"]
        model.hadir_agg_by_agency_family = aggs["hadir_by_agency_family"]
        model.pg_agg_by_agency_family = aggs["pg_by_agency_family"]
        model.pg_region_logodds_shifts = estimate_region_pg_logodds_shifts(
            aggs["pg_by_agency_region"]
        )

        design_excluded, excluded_n, excluded_sum, excluded_sumsq = self._build_design_matrix(fold["excluded_idx"])
        totals = self._design_matrix_all_totals
        gram_raw = totals["gram_raw"].copy()
        category_weights = totals["category_weights"].copy()
        category_score_sums = totals["category_score_sums"].copy()
        if len(excluded_n):
            gram_raw -= design_excluded.T @ (design_excluded * excluded_n[:, None])
            category_weights -= design_excluded.T @ excluded_n
            category_score_sums -= design_excluded.T @ excluded_sum
        total_n = float(totals["total_n"] - float(excluded_n.sum()))
        total_sum = float(totals["total_sum"] - float(excluded_sum.sum()))
        total_sq = float(totals["total_sq"] - float(excluded_sumsq.sum()))
        excluded = fold["excluded_idx"]
        ss_within = self._design_total_ss_within - float(self._within_row_ss[excluded].sum())
        dof_within = self._design_total_dof_within - float(self._within_row_dof[excluded].sum())
        if dof_within > 0:
            sigma_within = float(math.sqrt(max(ss_within / dof_within, 0.0)))
        elif total_n > 1:
            sigma_within = float(
                math.sqrt(max((total_sq - total_sum * total_sum / total_n) / (total_n - 1.0), 0.0))
            )
        else:
            sigma_within = 0.0
        if sigma_within <= 0.0 and total_n > 1:
            sigma_within = float(
                math.sqrt(max((total_sq - total_sum * total_sum / total_n) / (total_n - 1.0), 0.0))
            )
        global_mean = total_sum / total_n if total_n > 0 else 0.0
        if total_n > 0:
            mean_indicator = category_weights / total_n
            gram = gram_raw - total_n * np.outer(mean_indicator, mean_indicator)
            xty = category_score_sums - mean_indicator * total_sum
            yty_centered = max(total_sq - total_sum * total_sum / total_n, 0.0)
            joint = fit_joint_score_from_sufficient(
                gram=gram,
                xty=xty,
                yty_centered=yty_centered,
                global_mean=global_mean,
                weight_by_category=category_weights,
                category_blocks={
                    "instansi": self._design_agency_categories,
                    "job_family": self._design_job_categories,
                    "breadth": self._design_breadth_categories,
                    "location_region": self._design_region_categories,
                },
                sigma_within=sigma_within,
            )
            effects = joint["effects"]
            model.mu0 = float(joint["mu0"])
            model.instansi_effects = effects["instansi"]
            model.job_effects = effects["job_family"]
            model.breadth_effects = effects["breadth"]
            model.region_effects = effects["location_region"]
            model.sigma_inst = float(joint["sigma_inst"])
            model.score_ridge_lambda = float(joint["ridge_lambda"])
            model.sigma_within = sigma_within
            model.global_sigma = sigma_within
            model.sigma_by_family = {
                family: sigma_within for family in effects["job_family"]
            }
        else:
            model.mu0 = 0.0
            model.instansi_effects = {}
            model.job_effects = {}
            model.breadth_effects = {}
            model.region_effects = {}
            model.sigma_inst = 0.0
            model.score_ridge_lambda = 0.0
            model.sigma_within = 0.0
            model.global_sigma = 0.0
            model.sigma_by_family = {}

        # Residual between-formation variance around the joint additive fit.
        residual_keep = keep[self._residual_rows]
        if residual_keep.any():
            inst_eff_array = np.asarray(
                [model.instansi_effects.get(name, 0.0) for name in self._design_agency_categories]
            )
            job_eff_array = np.asarray(
                [model.job_effects.get(name, 0.0) for name in self._design_job_categories]
            )
            breadth_eff_array = np.asarray(
                [model.breadth_effects.get(name, 0.0) for name in self._design_breadth_categories]
            )
            region_eff_array = np.asarray(
                [model.region_effects.get(name, 0.0) for name in self._design_region_categories]
            )
            predicted = (
                model.mu0
                + inst_eff_array[self._residual_agency_code]
                + job_eff_array[self._residual_job_code]
                + breadth_eff_array[self._residual_breadth_code]
                + region_eff_array[self._residual_region_code]
            )
            residuals = (self._residual_mean - predicted)[residual_keep]
            n_scores = self._residual_n[residual_keep]
            sampling_vars = sigma_within**2 / n_scores
            if len(residuals) >= 3:
                between = float(np.var(residuals, ddof=1) - np.mean(sampling_vars))
                model.tau_formation = float(math.sqrt(between)) if between > 0 else 0.0

        if estimate_skew and total_n > 100:
            remaining_keys = [key for key in self._all_score_keys if key not in set(exclude_keys or [])]
            if remaining_keys:
                all_scores = np.concatenate([np.asarray(self._pg_scores[key], dtype=float) for key in remaining_keys])
                model.skew_alpha = float(stats.skewnorm.fit(all_scores)[0])

        # Training audit counts mirror ``_audit_for(train_per)``.
        excluded_set = set(exclude_keys or [])
        if not excluded_set:
            model.training_counts = dict(self.audit)
        else:
            keep_key_mask = np.asarray([key not in excluded_set for key in self.keys], dtype=bool)
            model.training_counts = {
                "n_formasi_train": int(keep_key_mask.sum()),
                "n_participants_in_scope": int(
                    round(float((self._peserta + self._non2024)[keep_key_mask].sum()))
                ),
                "n_excluded_tahun_non2024": int(round(float(self._non2024[keep_key_mask].sum()))),
                "n_pg_scores_2024": int(round(float(self._pg[keep_key_mask].sum()))),
                "n_formasi_censored_hist": int(self._censored[keep_key_mask].sum()),
            }
        return model


@dataclass(frozen=True)
class FastBacktestContext:
    """Shared fold/simulation context for fast held-out backtest evaluation."""

    protocol: str
    score_family: str
    skew_alpha: float
    tau_year: float
    n_iterations: int
    global_median: float
    p_hadir: float
    p_pg: float
    pooled_scores: FastPooledScores


def simulate_backtest_row_fast(
    *,
    kuota: int,
    n_input: int,
    params: dict[str, Any],
    tau_year: float,
    delta_year: float,
    score_family: str,
    skew_alpha: float,
    n_iterations: int,
    seed: int,
    thresholds: tuple[int, ...],
) -> dict[str, Any]:
    """Exact no-carry-over per-formation simulation matching simulate_eb_cutoffs."""
    rng = np.random.default_rng(seed)
    n_draws = int(n_iterations)
    p_hadir_draws = rng.beta(float(params["hadir_alpha"]), float(params["hadir_beta"]), size=n_draws)
    p_pg_draws = rng.beta(float(params["pg_alpha"]), float(params["pg_beta"]), size=n_draws)
    # Degenerate applicant interval (n_low == n_point == n_high): fixed integer count.
    applicant_draws = np.full(n_draws, int(round(float(n_input))), dtype=int)
    hadir_draws = rng.binomial(applicant_draws, p_hadir_draws)
    pg_fresh_draws = rng.binomial(hadir_draws, p_pg_draws)
    mu_draws = np.full(n_draws, float(params["mu"]), dtype=float)
    sigma_inst_extra = float(params["sigma_inst_extra"])
    if sigma_inst_extra > 0:
        mu_draws = mu_draws + rng.normal(0.0, sigma_inst_extra, size=n_draws)
    tau_formation = float(params.get("tau_formation", 0.0))
    if tau_formation > 0:
        mu_draws = mu_draws + rng.normal(0.0, tau_formation, size=n_draws)
    if tau_year > 0 or delta_year != 0.0:
        mu_draws = mu_draws + rng.normal(delta_year, tau_year, size=n_draws)
    cutoffs = _simulate_cutoff_draws(
        rng,
        kuota=int(kuota),
        n_reuse_draws=np.zeros(n_draws, dtype=int),
        pg_fresh_draws=pg_fresh_draws,
        fresh_mu=mu_draws,
        fresh_sigma=float(params["sigma"]),
        carryover_pool=None,
        score_family=score_family,
        skew_alpha=skew_alpha,
    )
    quantiles = np.quantile(cutoffs, [0.05, 0.10, 0.50, 0.75, 0.80, 0.90, 0.95], method="linear")
    return {
        "cutoff_samples": cutoffs,
        "quantiles": quantiles,
        "pass_probs": {int(score): float(np.mean(cutoffs <= int(score))) for score in thresholds},
    }
