"""Exact exceedance convolution, finite carry-over, and Sobol analysis for ITB.

Models the locked target ``5374 | ITB | UPT Perpustakaan`` (Pustakawan Ahli
Pertama, UMUM, quota ``k = 2`` -> Top 6 advance to SKB) with fixed carry-over
score ``S_0 = 440`` (``TWK=110, TIU=145, TKP=185``).

Core event:
    Pass SKB  <=>  K_fresh(>S_0) + K_CO(>S_0) + K_tie_loss(=S_0) <= 3k - 1

Guardrails:
- Zero PII: operates exclusively on numeric scores and aggregate counts.
- Does not modify ``data/raw/`` or the official ``allocation/4.0.0`` pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy import stats

from .constants import DEFAULT_SKD_DB, PII_COLUMN_NAMES, SKD_DATA_DIR, SUBTEST_MAX
from .itb_corpus import (
    DEFAULT_TAIL_BANDWIDTH,
    REKAP_NASIONAL_FILE,
    PustakawanCorpus,
    TailCurve,
    load_pustakawan_corpus,
)

# Locked target & verified national constants (2026-12-24 snapshot).
ITB_TARGET_LABEL = "5374 | Institut Teknologi Bandung | UPT Perpustakaan"
DEFAULT_KUOTA = 2
DEFAULT_SCORE = 440.0
DEFAULT_SUBTESTS = (110, 145, 185)  # (TWK, TIU, TKP)
DEFAULT_N_SUBMIT_FLOOR = 207
DEFAULT_N_SUBMIT_GRID = (207, 228, 260, 300)
DEFAULT_DELTA_TAIL_GRID = (-15.5, 0.0, 10.0, 15.5)

OBSERVED_ACTIVE_AGENCIES = 50   # 45 in skd_hist.duckdb + 5 verified in Priority #3 (Sumedang, BKKBN, LAN, Kulon Progo, Pamekasan)
TOTAL_ACTIVE_AGENCIES = 56
NATIONAL_COVERAGE = OBSERVED_ACTIVE_AGENCIES / TOTAL_ACTIVE_AGENCIES  # 50/56 = 0.89286
OBSERVED_UMUM_GT_440 = 17       # 16 in skd_hist.duckdb + 1 verified Priority #3 (BKKBN 446 P/L)
OBSERVED_EXTRA_UMUM_GT_440 = 1  # Priority #3 verified outside skd_hist.duckdb (BKKBN 446 P/L)
OBSERVED_CUMLAUDE_GT_440 = 1    # UNJ Kemdikbud 454 (P/L)
DEFAULT_CROSS_JABATAN_UPLIFT = 0.25  # Empirically anchored: 5 S-1 Perpus >=440 in PUPR+DKI Arsiparis (5/18 = 27.8%)
DEFAULT_TIE_CO_UPLIFT = 1.0 + 0.08820486290739783 * 0.9149560117302052  # ~1.0807 (Total==440 tie-loss)
PERPUSNAS_SKB_FAIL_ALPHA = 6.0  # Beta(1,1) + 5 verified TL >=440 (3 Perpusnas + Bojonegoro 449 + DKI Arsiparis 440)
PERPUSNAS_SKB_FAIL_BETA = 18.0  # Beta(1,1) + 17 verified P/L >=440 (3 Perpusnas + 14 non-Perpusnas incl. BKKBN 446)
HARD_FLOOR_CO_GT_440 = 5        # 5 verified TL veterans >=440 beating (110,145,185): 3 Perpusnas + Bojonegoro 449 + DKI 440 (TKP=190)
DEFAULT_P_EXACT_IP = 1.0        # Full nomenclature parity at ITB
DEFAULT_P_MS = 0.89             # No special admin requirements (~0.85-0.92)
DEFAULT_P_HADIR = 0.94          # Grounded in Tier A ITB (0.939) & Pustakawan 2024 (0.959)
DEFAULT_P_REAPPLY = 0.75
DEFAULT_Q_ITB = 0.12
DEFAULT_ALPHA_ITB = 5.0         # Prestige prior point estimate
DEFAULT_ALPHA_ITB_MAX = 15.0    # Sobol upper bound allowing 2026 Kemenkeu/DKI quality upgrade
DEFAULT_OUT_MD = SKD_DATA_DIR / "itb_forecast.md"
DEFAULT_OUT_JSON = SKD_DATA_DIR / "itb_forecast.json"
DEFAULT_DELTA_TAIL_STD = 14.0   # Grounded in 2021->2024 Kemdikbud P98-P99 tail shift (-15.5 pts)
DEFAULT_DELTA_TAIL_CLIP = 30.0
STAGE2_QUALITY_REGIMES = (0.10, 0.17, 0.25)
STAGE2_LOOKUP_N_CO_GRID = (1, 2, 3, 5, 8, 10, 12, 15, 20)
_EXTRA_PII_HEADERS = {
    "nik",
    "nama_lengkap",
    "participant_name",
    "peserta",
    "no_registrasi",
    "nomor_registrasi",
    "tgl_lahir",
    "tanggal_lahir",
    "tempat_lahir",
}
_ALL_PII_HEADERS = PII_COLUMN_NAMES | _EXTRA_PII_HEADERS
_STAGE3_REQUIRED_COLS = ("instansi", "twk", "tiu", "tkp")

DEFAULT_SOBOL_SEED = 20261224
DEFAULT_SOBOL_SAMPLES = 1024    # Power of 2 for QMC Sobol


@dataclass(frozen=True)
class CarryOverParams:
    """Finite-population carry-over parameters: K_CO = known_atoms + Bin(M - known, q)."""

    label: str
    m_co_elig: int
    q_itb: float
    known_atoms: int = 0
    national_gt_440_est: float = 0.0
    p_skb_fail: float = 0.5
    p_exact_ip: float = DEFAULT_P_EXACT_IP
    p_reapply: float = DEFAULT_P_REAPPLY
    coverage_ratio: float = NATIONAL_COVERAGE

    def __post_init__(self) -> None:
        if self.m_co_elig < 0:
            raise ValueError(f"m_co_elig must be >= 0, got {self.m_co_elig}")
        if self.known_atoms < 0:
            raise ValueError(f"known_atoms must be >= 0, got {self.known_atoms}")
        if self.known_atoms > self.m_co_elig:
            raise ValueError(
                f"known_atoms ({self.known_atoms}) cannot exceed m_co_elig ({self.m_co_elig})"
            )
        if not 0.0 <= self.q_itb <= 1.0:
            raise ValueError(f"q_itb must be in [0, 1], got {self.q_itb}")

    @property
    def expected_k_co(self) -> float:
        return float(self.known_atoms + (self.m_co_elig - self.known_atoms) * self.q_itb)

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "m_co_elig": self.m_co_elig,
            "q_itb": self.q_itb,
            "known_atoms": self.known_atoms,
            "expected_k_co": self.expected_k_co,
            "national_gt_440_est": self.national_gt_440_est,
            "p_skb_fail": self.p_skb_fail,
            "p_exact_ip": self.p_exact_ip,
            "p_reapply": self.p_reapply,
            "coverage_ratio": self.coverage_ratio,
        }


def derive_carryover_params(
    *,
    label: str = "central",
    observed_umum_gt_440: int = OBSERVED_UMUM_GT_440,
    observed_cumlaude_gt_440: int = OBSERVED_CUMLAUDE_GT_440,
    observed_agencies: int = OBSERVED_ACTIVE_AGENCIES,
    total_agencies: int = TOTAL_ACTIVE_AGENCIES,
    cross_jabatan_uplift: float = DEFAULT_CROSS_JABATAN_UPLIFT,
    tie_uplift_factor: float = DEFAULT_TIE_CO_UPLIFT,
    p_skb_fail: float | None = None,
    p_exact_ip: float = DEFAULT_P_EXACT_IP,
    p_reapply: float = DEFAULT_P_REAPPLY,
    q_itb: float = DEFAULT_Q_ITB,
    known_atoms: int = 0,
    hard_floor: int = HARD_FLOOR_CO_GT_440,
    m_co_elig_override: int | None = None,
) -> CarryOverParams:
    """Derive finite carry-over parameters from 50/56 coverage, cross-jabatan shadow supply, and Beta(6,18)."""
    coverage = float(observed_agencies) / float(total_agencies)
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage ratio must be in (0, 1], got {coverage}")
    fail_rate = (
        PERPUSNAS_SKB_FAIL_ALPHA / (PERPUSNAS_SKB_FAIL_ALPHA + PERPUSNAS_SKB_FAIL_BETA)
        if p_skb_fail is None
        else float(p_skb_fail)
    )
    if not 0.0 <= fail_rate <= 1.0:
        raise ValueError(f"p_skb_fail must be in [0, 1], got {fail_rate}")

    pustakawan_national = float(observed_umum_gt_440 + observed_cumlaude_gt_440) / coverage
    national_gt_440 = pustakawan_national * (1.0 + max(0.0, float(cross_jabatan_uplift))) * max(1.0, float(tie_uplift_factor))
    if m_co_elig_override is not None:
        m_elig = int(m_co_elig_override)
    else:
        raw_m = round(national_gt_440 * fail_rate * p_exact_ip * p_reapply)
        m_elig = max(int(hard_floor), int(raw_m))
    m_elig = max(m_elig, int(known_atoms))

    return CarryOverParams(
        label=label,
        m_co_elig=m_elig,
        q_itb=float(q_itb),
        known_atoms=int(known_atoms),
        national_gt_440_est=national_gt_440,
        p_skb_fail=fail_rate,
        p_exact_ip=float(p_exact_ip),
        p_reapply=float(p_reapply),
        coverage_ratio=coverage,
    )


def default_carryover_scenarios(corpus: PustakawanCorpus | None = None) -> dict[str, CarryOverParams]:
    """Return the three Stage 0 carry-over scenarios (Central, 3 Perpusnas atoms, Stress)."""
    obs_umum = (
        corpus.full_tail.n_gt_threshold + OBSERVED_EXTRA_UMUM_GT_440
        if corpus is not None
        else OBSERVED_UMUM_GT_440
    )
    central = derive_carryover_params(
        label="central",
        observed_umum_gt_440=obs_umum,
        p_reapply=DEFAULT_P_REAPPLY,
        q_itb=DEFAULT_Q_ITB,
        known_atoms=0,
    )
    return {
        "central": central,
        "perpusnas_3_atoms": derive_carryover_params(
            label="perpusnas_3_atoms",
            observed_umum_gt_440=obs_umum,
            p_reapply=DEFAULT_P_REAPPLY,
            q_itb=DEFAULT_Q_ITB,
            known_atoms=3,
            m_co_elig_override=max(6, central.m_co_elig),
        ),
        "stress": derive_carryover_params(
            label="stress",
            observed_umum_gt_440=obs_umum,
            p_reapply=0.90,
            q_itb=0.20,
            known_atoms=1,
            m_co_elig_override=12,
        ),
    }


@dataclass(frozen=True)
class ExceedanceResult:
    """Exact rank distribution and pass probability for ``K_above <= 3k - 1``."""

    kuota: int
    top_n: int
    p_pass: float
    p_rank_1_2: float
    p_rank_3_4: float
    p_rank_5_6: float
    p_gugur: float
    pmf_truncated: tuple[float, ...]  # indices 0..top_n-1 exact, index top_n = P(>= top_n)
    expected_k_fresh_gt: float
    expected_k_tie_loss: float
    expected_k_co_gt: float
    n_fresh_effective: float
    p_gt_effective: float
    p_eq_effective: float
    p_tie_loss: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def expected_k_total(self) -> float:
        return self.expected_k_fresh_gt + self.expected_k_tie_loss + self.expected_k_co_gt

    def summary(self) -> dict[str, Any]:
        return {
            "kuota": self.kuota,
            "top_n": self.top_n,
            "p_pass": self.p_pass,
            "p_rank_1_2": self.p_rank_1_2,
            "p_rank_3_4": self.p_rank_3_4,
            "p_rank_5_6": self.p_rank_5_6,
            "p_gugur": self.p_gugur,
            "expected_k_fresh_gt": self.expected_k_fresh_gt,
            "expected_k_tie_loss": self.expected_k_tie_loss,
            "expected_k_co_gt": self.expected_k_co_gt,
            "expected_k_total": self.expected_k_total,
            "n_fresh_effective": self.n_fresh_effective,
            "p_gt_effective": self.p_gt_effective,
            "p_eq_effective": self.p_eq_effective,
            "p_tie_loss": self.p_tie_loss,
            **self.metadata,
        }


def _truncated_binom_pmf(n: int, p: float, max_k: int) -> np.ndarray:
    """Exact PMF of Binomial(n, p) on {0, ..., max_k-1} with tail mass at index max_k."""
    pmf = np.zeros(max_k + 1, dtype=float)
    n = max(0, int(n))
    p = float(np.clip(p, 0.0, 1.0))
    if n == 0 or p == 0.0:
        pmf[0] = 1.0
        return pmf
    if p == 1.0:
        pmf[min(n, max_k)] = 1.0
        return pmf
    ks = np.arange(0, min(n, max_k - 1) + 1)
    probs = stats.binom.pmf(ks, n, p)
    pmf[ks] = probs
    pmf[max_k] = max(0.0, 1.0 - float(np.sum(probs)))
    return pmf


def _convolve_truncated(a: np.ndarray, b: np.ndarray, max_k: int) -> np.ndarray:
    full = np.convolve(a, b)
    out = np.zeros(max_k + 1, dtype=float)
    out[:max_k] = full[:max_k]
    out[max_k] = max(0.0, 1.0 - float(np.sum(out[:max_k])))
    return out


def shifted_tail_probs(
    tail_curve: TailCurve,
    *,
    score: float = DEFAULT_SCORE,
    alpha_itb: float = 0.0,
    delta_tail: float = 0.0,
    tie_to_gt_ratio: float = 0.08820486290739783,
    bandwidth: float = DEFAULT_TAIL_BANDWIDTH,
    floor_curve: TailCurve | None = None,
) -> tuple[float, float]:
    """Compute smoothed unconditional ``(p_gt, p_eq)`` after prestige & difficulty shifts.

    Convention:
    - ``alpha_itb > 0``: ITB attracts stronger applicants (harder for user).
    - ``delta_tail > 0``: 2026 exam is easier, scores shift UP (harder for user).
    - Uses Gaussian-kernel smoothed survival (``h=4`` pts) on ``P98-P99`` scale to
      eliminate small-sample step-function jumps.
    - When ``floor_curve`` is passed (for ``magnet``), enforces the conservative
      dominance envelope ``p_gt = max(p_gt, p_floor)`` so small-sample noise in
      Magnet never makes Magnet appear safer than Full.
    """
    s_eff = float(score) - float(alpha_itb) - float(delta_tail)
    p_gt = tail_curve.smoothed_exceedance_prob(s_eff, bandwidth=bandwidth)
    if floor_curve is not None:
        p_floor = floor_curve.smoothed_exceedance_prob(s_eff, bandwidth=bandwidth)
        p_gt = max(p_gt, p_floor)
    p_eq = p_gt * max(0.0, float(tie_to_gt_ratio))
    if p_gt + p_eq > 1.0:
        p_eq = max(0.0, 1.0 - p_gt)
    return float(p_gt), float(p_eq)


def exact_exceedance_convolution(
    *,
    n_pool: int,
    p_fresh_attendance: float,
    p_gt: float,
    p_eq: float,
    p_tie_loss: float,
    carryover: CarryOverParams,
    n_co_other: float = 0.0,
    kuota: int = DEFAULT_KUOTA,
    self_exclude: int = 1,
    metadata: dict[str, Any] | None = None,
) -> ExceedanceResult:
    """Compute exact PMF & rank probabilities via Binomial thinning + convolution.

    ``n_pool`` is either ``N_submit`` (with ``p_fresh_attendance = p_ms * p_hadir``)
    or ``N_MS`` (with ``p_fresh_attendance = p_hadir``). Subtracting ``self_exclude``
    (default 1) and ``n_co_other`` prevents double-counting the user or carry-over
    veterans as fresh SKD examinees.
    """
    top_n = 3 * int(kuota)
    n_fresh_trials = max(0, int(round(n_pool - self_exclude - n_co_other)))
    p_attend = float(np.clip(p_fresh_attendance, 0.0, 1.0))
    p_gt_c = float(np.clip(p_gt, 0.0, 1.0))
    p_eq_c = float(np.clip(p_eq, 0.0, max(0.0, 1.0 - p_gt_c)))
    p_tl_c = float(np.clip(p_tie_loss, 0.0, 1.0))

    # A single fresh examinee beats the user iff (> S_0) OR (== S_0 AND wins tie-break).
    p_beat_given_attend = float(np.clip(p_gt_c + p_eq_c * p_tl_c, 0.0, 1.0))
    fresh_pmf = _truncated_binom_pmf(n_fresh_trials, p_attend * p_beat_given_attend, top_n)

    # Carry-over: deterministic known_atoms + Binomial(m_co_elig - known_atoms, q_itb).
    co_free_pmf = _truncated_binom_pmf(
        carryover.m_co_elig - carryover.known_atoms, carryover.q_itb, top_n
    )
    co_pmf = np.zeros(top_n + 1, dtype=float)
    if carryover.known_atoms >= top_n:
        co_pmf[top_n] = 1.0
    else:
        shift = carryover.known_atoms
        co_pmf[shift:top_n] = co_free_pmf[: top_n - shift]
        co_pmf[top_n] = max(0.0, 1.0 - float(np.sum(co_pmf[:top_n])))

    total_pmf = _convolve_truncated(fresh_pmf, co_pmf, top_n)

    p_r12 = float(np.sum(total_pmf[0:2])) if top_n >= 2 else float(np.sum(total_pmf[:top_n]))
    p_r34 = float(np.sum(total_pmf[2:4])) if top_n >= 4 else 0.0
    p_r56 = float(np.sum(total_pmf[4:6])) if top_n >= 6 else 0.0
    p_pass = float(np.sum(total_pmf[:top_n]))
    p_gugur = max(0.0, 1.0 - p_pass)

    n_fresh_eff = n_fresh_trials * p_attend
    return ExceedanceResult(
        kuota=int(kuota),
        top_n=top_n,
        p_pass=p_pass,
        p_rank_1_2=p_r12,
        p_rank_3_4=p_r34,
        p_rank_5_6=p_r56,
        p_gugur=p_gugur,
        pmf_truncated=tuple(float(x) for x in total_pmf),
        expected_k_fresh_gt=float(n_fresh_eff * p_gt_c),
        expected_k_tie_loss=float(n_fresh_eff * p_eq_c * p_tl_c),
        expected_k_co_gt=carryover.expected_k_co,
        n_fresh_effective=float(n_fresh_eff),
        p_gt_effective=p_gt_c,
        p_eq_effective=p_eq_c,
        p_tie_loss=p_tl_c,
        metadata=dict(metadata or {}),
    )


def evaluate_stage0_scenario(
    corpus: PustakawanCorpus,
    *,
    n_submit: int = DEFAULT_N_SUBMIT_FLOOR,
    n_ms: int | None = None,
    tail_anchor: str = "full",
    alpha_itb: float = DEFAULT_ALPHA_ITB,
    delta_tail: float = 0.0,
    p_ms: float = DEFAULT_P_MS,
    p_hadir: float = DEFAULT_P_HADIR,
    carryover: CarryOverParams | None = None,
    p_tie_loss: float | None = None,
    n_co_other: float | None = None,
    score: float = DEFAULT_SCORE,
    kuota: int = DEFAULT_KUOTA,
) -> ExceedanceResult:
    """Evaluate one exact scenario using the deduplicated Pustakawan corpus."""
    if tail_anchor == "full":
        curve = corpus.full_tail
        floor_curve = None
    elif tail_anchor == "magnet":
        curve = corpus.magnet_tail
        floor_curve = corpus.full_tail
    else:
        raise ValueError(f"Unknown tail_anchor: {tail_anchor!r} (expected 'full' or 'magnet')")

    co = carryover or default_carryover_scenarios(corpus)["central"]
    tie_ratio = corpus.tie_breaker_440.pool_tie_to_gt_ratio or 0.0
    p_gt, p_eq = shifted_tail_probs(
        curve,
        score=score,
        alpha_itb=alpha_itb,
        delta_tail=delta_tail,
        tie_to_gt_ratio=tie_ratio,
        floor_curve=floor_curve,
    )
    tl = corpus.tie_breaker_440.p_tie_loss if p_tie_loss is None else float(p_tie_loss)
    co_other = co.expected_k_co if n_co_other is None else float(n_co_other)

    if n_ms is not None:
        pool_n = int(n_ms)
        p_att = float(p_hadir)
        funnel_mode = "stage1_n_ms"
    else:
        pool_n = int(n_submit)
        p_att = float(p_ms) * float(p_hadir)
        funnel_mode = "stage0_n_submit"

    return exact_exceedance_convolution(
        n_pool=pool_n,
        p_fresh_attendance=p_att,
        p_gt=p_gt,
        p_eq=p_eq,
        p_tie_loss=tl,
        carryover=co,
        n_co_other=co_other,
        kuota=kuota,
        self_exclude=1,
        metadata={
            "funnel_mode": funnel_mode,
            "n_submit": int(n_submit),
            "n_ms": int(n_ms) if n_ms is not None else None,
            "tail_anchor": tail_anchor,
            "alpha_itb": float(alpha_itb),
            "delta_tail": float(delta_tail),
            "p_ms": float(p_ms),
            "p_hadir": float(p_hadir),
            "carryover_label": co.label,
            "carryover_m_elig": co.m_co_elig,
            "carryover_q_itb": co.q_itb,
            "carryover_known_atoms": co.known_atoms,
        },
    )


def build_stage0_matrix(
    corpus: PustakawanCorpus,
    *,
    n_submit_grid: tuple[int, ...] = DEFAULT_N_SUBMIT_GRID,
    delta_tail_grid: tuple[float, ...] = DEFAULT_DELTA_TAIL_GRID,
    alpha_itb: float = DEFAULT_ALPHA_ITB,
    p_ms: float = DEFAULT_P_MS,
    p_hadir: float = DEFAULT_P_HADIR,
) -> dict[str, list[dict[str, Any]]]:
    """Build Stage 0 sensitivity matrices across N_submit, carry-over, and delta_tail."""
    co_scenarios = default_carryover_scenarios(corpus)
    by_n_submit: list[dict[str, Any]] = []
    for n_sub in n_submit_grid:
        for anchor in ("full", "magnet"):
            res = evaluate_stage0_scenario(
                corpus,
                n_submit=n_sub,
                tail_anchor=anchor,
                alpha_itb=alpha_itb,
                delta_tail=0.0,
                p_ms=p_ms,
                p_hadir=p_hadir,
                carryover=co_scenarios["central"],
            )
            by_n_submit.append(res.summary())

    by_carryover: list[dict[str, Any]] = []
    for co_name, co_params in co_scenarios.items():
        for anchor in ("full", "magnet"):
            res = evaluate_stage0_scenario(
                corpus,
                n_submit=228,
                tail_anchor=anchor,
                alpha_itb=alpha_itb,
                delta_tail=0.0,
                p_ms=p_ms,
                p_hadir=p_hadir,
                carryover=co_params,
            )
            row = res.summary()
            row["carryover_scenario"] = co_name
            by_carryover.append(row)

    by_delta_tail: list[dict[str, Any]] = []
    for delta in delta_tail_grid:
        for anchor in ("full", "magnet"):
            res = evaluate_stage0_scenario(
                corpus,
                n_submit=228,
                tail_anchor=anchor,
                alpha_itb=alpha_itb,
                delta_tail=delta,
                p_ms=p_ms,
                p_hadir=p_hadir,
                carryover=co_scenarios["central"],
            )
            by_delta_tail.append(res.summary())

    return {
        "by_n_submit": by_n_submit,
        "by_carryover": by_carryover,
        "by_delta_tail": by_delta_tail,
    }


def _eval_sobol_batch(
    u: np.ndarray,
    corpus: PustakawanCorpus,
    *,
    n_submit_bounds: tuple[float, float],
    kuota: int = DEFAULT_KUOTA,
    score: float = DEFAULT_SCORE,
    delta_tail_mean: float = 0.0,
    delta_tail_std: float = DEFAULT_DELTA_TAIL_STD,
    n_ms_fixed: int | None = None,
    n_co_itb_fixed: int | None = None,
    p_hadir: float = DEFAULT_P_HADIR,
    p_tie_loss_override: float | None = None,
) -> np.ndarray:
    """Evaluate P(Lolos Top 3k) for a batch of unit-cube draws ``u`` (shape ``(N, 9)``).

    Columns of ``u``:
      0: delta_tail    ~ Normal(delta_tail_mean, delta_tail_std) clipped to [mean-30, mean+30]
      1: alpha_itb     ~ Uniform(0, 15) (allows 2026 quality upgrade up to Kemenkeu/DKI tier)
      2: anchor_mix    ~ Uniform(0, 1)  (blends Full and Magnet envelope)
      3: p_skb_fail    ~ Beta(6, 18)    (5/22 verified S-1 Perpustakaan >=440 posterior)
      4: q_itb         ~ Uniform(0.05, 0.25) (Stage 2: Uniform(0.10, 0.25))
      5: p_reapply     ~ Uniform(0.45, 0.90)
      6: n_submit      ~ Uniform(*n_submit_bounds)
      7: p_ms          ~ Uniform(0.85, 0.92)
      8: tail_sampling ~ Jeffreys Beta(k_eff + 0.5, n_eff - k_eff + 0.5) on empirical tail
    """
    n = u.shape[0]
    eps = 1e-6
    u_safe = np.clip(u, eps, 1.0 - eps)

    if delta_tail_std <= 0.0:
        delta_tail = np.full(n, float(delta_tail_mean), dtype=float)
    else:
        delta_tail = np.clip(
            stats.norm.ppf(u_safe[:, 0], loc=float(delta_tail_mean), scale=float(delta_tail_std)),
            float(delta_tail_mean) - DEFAULT_DELTA_TAIL_CLIP,
            float(delta_tail_mean) + DEFAULT_DELTA_TAIL_CLIP,
        )
    alpha_itb = DEFAULT_ALPHA_ITB_MAX * u_safe[:, 1]
    anchor_mix = u_safe[:, 2]
    p_skb_fail = stats.beta.ppf(u_safe[:, 3], PERPUSNAS_SKB_FAIL_ALPHA, PERPUSNAS_SKB_FAIL_BETA)
    p_reapply = 0.45 + 0.45 * u_safe[:, 5]
    n_submit = n_submit_bounds[0] + (n_submit_bounds[1] - n_submit_bounds[0]) * u_safe[:, 6]
    p_ms = 0.85 + 0.07 * u_safe[:, 7]

    tie_ratio = corpus.tie_breaker_440.pool_tie_to_gt_ratio or 0.0
    p_tl = corpus.tie_breaker_440.p_tie_loss if p_tie_loss_override is None else float(p_tie_loss_override)
    tie_co_uplift = 1.0 + tie_ratio * p_tl
    national_gt = (
        ((corpus.full_tail.n_gt_threshold + OBSERVED_EXTRA_UMUM_GT_440 + OBSERVED_CUMLAUDE_GT_440) / NATIONAL_COVERAGE)
        * (1.0 + DEFAULT_CROSS_JABATAN_UPLIFT)
        * tie_co_uplift
    )

    s_eff = score - alpha_itb - delta_tail
    p_gt_full = corpus.full_tail.smoothed_exceedance_batch(s_eff, bandwidth=DEFAULT_TAIL_BANDWIDTH)
    p_gt_mag_raw = corpus.magnet_tail.smoothed_exceedance_batch(s_eff, bandwidth=DEFAULT_TAIL_BANDWIDTH)
    p_gt_mag = np.maximum(p_gt_full, p_gt_mag_raw)
    p_gt_base = (1.0 - anchor_mix) * p_gt_full + anchor_mix * p_gt_mag

    # Propagate Jeffreys Beta sampling uncertainty on the small-sample empirical tail.
    n_eff = (1.0 - anchor_mix) * float(corpus.full_tail.n_scored) + anchor_mix * float(corpus.magnet_tail.n_scored)
    k_eff = np.clip(p_gt_base * n_eff, 0.0, n_eff)
    p_gt = stats.beta.ppf(u_safe[:, 8], k_eff + 0.5, np.maximum(n_eff - k_eff, 0.0) + 0.5)
    p_eq = np.minimum(p_gt * tie_ratio, np.maximum(0.0, 1.0 - p_gt))
    p_beat = np.clip(p_gt + p_eq * p_tl, 0.0, 1.0)

    if n_co_itb_fixed is not None:
        n_co_other = max(0, int(n_co_itb_fixed) - 1)
        m_elig = np.full(n, n_co_other, dtype=int)
        q_itb = 0.10 + 0.15 * u_safe[:, 4]
        n_co_sub = np.full(n, float(n_co_other), dtype=float)
    else:
        q_itb = 0.05 + 0.20 * u_safe[:, 4]
        m_elig = np.maximum(
            HARD_FLOOR_CO_GT_440,
            np.rint(national_gt * p_skb_fail * DEFAULT_P_EXACT_IP * p_reapply),
        ).astype(int)
        n_co_sub = m_elig * q_itb

    if n_ms_fixed is not None:
        p_fresh_att = np.full(n, float(p_hadir), dtype=float)
        n_fresh_trials = np.maximum(0, np.rint(float(n_ms_fixed) - 1.0 - n_co_sub)).astype(int)
    else:
        p_fresh_att = np.clip(p_ms * float(p_hadir), 0.0, 1.0)
        n_fresh_trials = np.maximum(0, np.rint(n_submit - 1.0 - n_co_sub)).astype(int)

    top_n = 3 * int(kuota)
    out = np.empty(n, dtype=float)
    for i in range(n):
        f_pmf = _truncated_binom_pmf(int(n_fresh_trials[i]), float(p_fresh_att[i] * p_beat[i]), top_n)
        c_pmf = _truncated_binom_pmf(int(m_elig[i]), float(q_itb[i]), top_n)
        tot = _convolve_truncated(f_pmf, c_pmf, top_n)
        out[i] = float(np.sum(tot[:top_n]))
    return out


SOBOL_FACTOR_NAMES = (
    "delta_tail",
    "alpha_itb",
    "anchor_mix",
    "p_skb_fail",
    "q_itb",
    "p_reapply",
    "n_submit",
    "p_ms",
    "tail_sampling",
)


def sobol_variance_decomposition(
    corpus: PustakawanCorpus,
    *,
    n_samples: int = DEFAULT_SOBOL_SAMPLES,
    seed: int = DEFAULT_SOBOL_SEED,
    n_submit_bounds: tuple[float, float] = (207.0, 300.0),
    kuota: int = DEFAULT_KUOTA,
    score: float = DEFAULT_SCORE,
    delta_tail_mean: float = 0.0,
    delta_tail_std: float = DEFAULT_DELTA_TAIL_STD,
    n_ms_fixed: int | None = None,
    n_co_itb_fixed: int | None = None,
    p_hadir: float = DEFAULT_P_HADIR,
    p_tie_loss_override: float | None = None,
) -> dict[str, Any]:
    """Deterministic Saltelli-Jansen Sobol global variance decomposition of P(Lolos)."""
    d = len(SOBOL_FACTOR_NAMES)
    n = int(n_samples)
    if n < 16 or (n & (n - 1)) != 0:
        raise ValueError(f"n_samples must be a power of 2 >= 16, got {n}")

    batch_kwargs = {
        "n_submit_bounds": n_submit_bounds,
        "kuota": kuota,
        "score": score,
        "delta_tail_mean": delta_tail_mean,
        "delta_tail_std": delta_tail_std,
        "n_ms_fixed": n_ms_fixed,
        "n_co_itb_fixed": n_co_itb_fixed,
        "p_hadir": p_hadir,
        "p_tie_loss_override": p_tie_loss_override,
    }

    # Sample A and B jointly in 2*d dimensions so every column pair is orthogonal.
    joint = stats.qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(n)
    a = joint[:, :d]
    b = joint[:, d:]

    ya = _eval_sobol_batch(a, corpus, **batch_kwargs)
    yb = _eval_sobol_batch(b, corpus, **batch_kwargs)

    y_all = np.concatenate([ya, yb])
    var_y = float(np.var(y_all, ddof=1))

    first_order: dict[str, float] = {}
    total_order: dict[str, float] = {}
    for j, name in enumerate(SOBOL_FACTOR_NAMES):
        ab_j = a.copy()
        ab_j[:, j] = b[:, j]
        y_ab = _eval_sobol_batch(ab_j, corpus, **batch_kwargs)
        if var_y <= 1e-12:
            s_i = 0.0
            s_ti = 0.0
        else:
            # Saltelli (2010) first-order & Jansen (1999) total-order estimators.
            s_i = float(np.mean(yb * (y_ab - ya)) / var_y)
            s_ti = float(0.5 * np.mean((ya - y_ab) ** 2) / var_y)
        first_order[name] = float(np.clip(s_i, 0.0, 1.0))
        total_order[name] = float(np.clip(s_ti, 0.0, 1.0))

    raw_tot_sum = sum(total_order.values())
    total_share = {
        name: (val / raw_tot_sum if raw_tot_sum > 0 else 0.0)
        for name, val in total_order.items()
    }
    return {
        "n_samples": n,
        "seed": int(seed),
        "n_submit_bounds": [float(n_submit_bounds[0]), float(n_submit_bounds[1])],
        "delta_tail_mean": float(delta_tail_mean),
        "delta_tail_std": float(delta_tail_std),
        "n_ms_fixed": int(n_ms_fixed) if n_ms_fixed is not None else None,
        "n_co_itb_fixed": int(n_co_itb_fixed) if n_co_itb_fixed is not None else None,
        "mean_p_pass": float(np.mean(y_all)),
        "std_p_pass": float(np.std(y_all, ddof=1)),
        "p05_p_pass": float(np.quantile(y_all, 0.05)),
        "p50_p_pass": float(np.quantile(y_all, 0.50)),
        "p95_p_pass": float(np.quantile(y_all, 0.95)),
        "var_p_pass": var_y,
        "first_order_si": first_order,
        "total_order_sti": total_order,
        "normalized_share": total_share,
    }


def _check_monotonicity(values: list[float]) -> bool:
    return all(values[i] >= values[i + 1] - 1e-12 for i in range(len(values) - 1))


def quick_diagnostics(corpus: PustakawanCorpus) -> dict[str, Any]:
    """Compact Stage 0 diagnostic summary for interactive checks and Ticket 03."""
    matrix = build_stage0_matrix(corpus)
    sobol = sobol_variance_decomposition(corpus, n_samples=512)
    return {
        "target": ITB_TARGET_LABEL,
        "matrix": matrix,
        "sobol": sobol,
        "checks": {
            "n_submit_monotone_full": _check_monotonicity(
                [r["p_pass"] for r in matrix["by_n_submit"] if r["tail_anchor"] == "full"]
            ),
            "delta_tail_monotone_full": _check_monotonicity(
                [r["p_pass"] for r in matrix["by_delta_tail"] if r["tail_anchor"] == "full"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# Stage 1: Admin Selection MS PDF table parser helper (zero-PII in memory)
# ---------------------------------------------------------------------------


def _normalize_header(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")


def _is_ms_status(value: Any) -> bool:
    norm = re.sub(r"\s+", " ", str(value or "").strip().upper())
    if not norm:
        return False
    if "TIDAK" in norm or norm == "TMS":
        return False
    return norm == "MS" or "MEMENUHI SYARAT" in norm


def aggregate_admin_ms_rows(rows: Sequence[Sequence[Any]]) -> dict[str, int]:
    """Aggregate MS participant counts per formation while discarding PII columns.

    Accepts extracted multi-column PDF table rows where row 0 is the header.
    Any column matching ``_ALL_PII_HEADERS`` (nama, no_peserta, nik, etc.) is
    dropped immediately in memory and never retained or returned.
    """
    if not rows:
        return {}
    raw_headers = [_normalize_header(cell) for cell in rows[0]]
    keep_indices: list[int] = []
    kept_headers: list[str] = []
    for idx, hdr in enumerate(raw_headers):
        if hdr in _ALL_PII_HEADERS or any(tok in hdr for tok in ("nama", "no_peserta", "nomor_peserta", "nik")):
            continue
        keep_indices.append(idx)
        kept_headers.append(hdr)

    formasi_pos = next(
        (pos for pos, h in enumerate(kept_headers) if any(k in h for k in ("formasi", "jabatan", "lokasi", "unit_kerja"))),
        None,
    )
    status_pos = next(
        (pos for pos, h in enumerate(kept_headers) if "status" in h or "hasil" in h or "keterangan" in h),
        None,
    )
    if formasi_pos is None or status_pos is None:
        raise ValueError(
            f"Admin MS table missing required formasi/status columns after PII drop; kept={kept_headers}"
        )

    counts: dict[str, int] = {}
    for row in rows[1:]:
        safe_row = [row[idx] if idx < len(row) else None for idx in keep_indices]
        if not _is_ms_status(safe_row[status_pos]):
            continue
        formasi_label = re.sub(r"\s+", " ", str(safe_row[formasi_pos] or "").strip())
        if not formasi_label:
            formasi_label = "UNKNOWN_FORMASI"
        counts[formasi_label] = counts.get(formasi_label, 0) + 1
    return dict(sorted(counts.items()))


def parse_admin_ms_pdf(pdf_path: Path) -> dict[str, int]:
    """Parse a multi-column Kemdiktisaintek admin PDF into aggregate ``N_MS`` counts.

    Separate helper (does not modify ``cpns_measure/parse_result_pdf.py``).
    Drops PII columns in memory and returns only ``{formation_label: count_ms}``.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Admin MS PDF not found: {path}")
    import pdfplumber

    totals: dict[str, int] = {}
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                if not table or len(table) < 2:
                    continue
                try:
                    page_counts = aggregate_admin_ms_rows(table)
                except ValueError:
                    continue
                for key, val in page_counts.items():
                    totals[key] = totals.get(key, 0) + val
    return dict(sorted(totals.items()))


# ---------------------------------------------------------------------------
# Stage 2: Exact conditioning on observed N_CO,ITB
# ---------------------------------------------------------------------------


def evaluate_stage2_conditioned(
    corpus: PustakawanCorpus,
    *,
    n_co_itb: int,
    n_submit: int = 228,
    n_ms: int | None = None,
    alpha_itb: float = DEFAULT_ALPHA_ITB,
    delta_tail: float = 0.0,
    p_ms: float = DEFAULT_P_MS,
    p_hadir: float = DEFAULT_P_HADIR,
    p_tie_loss: float | None = None,
    quality_regimes: tuple[float, ...] = STAGE2_QUALITY_REGIMES,
    score: float = DEFAULT_SCORE,
    kuota: int = DEFAULT_KUOTA,
) -> list[dict[str, Any]]:
    """Condition ``K_CO`` strictly on ``max(0, n_co_itb - 1)`` other veterans."""
    if n_co_itb < 0:
        raise ValueError(f"n_co_itb must be >= 0, got {n_co_itb}")
    n_co_other = max(0, int(n_co_itb) - 1)
    rows: list[dict[str, Any]] = []
    for q_gt440 in quality_regimes:
        co = CarryOverParams(
            label=f"stage2_q{int(round(q_gt440 * 100))}",
            m_co_elig=n_co_other,
            q_itb=float(q_gt440),
            known_atoms=0,
        )
        for anchor in ("full", "magnet"):
            res = evaluate_stage0_scenario(
                corpus,
                n_submit=n_submit,
                n_ms=n_ms,
                tail_anchor=anchor,
                alpha_itb=alpha_itb,
                delta_tail=delta_tail,
                p_ms=p_ms,
                p_hadir=p_hadir,
                carryover=co,
                p_tie_loss=p_tie_loss,
                n_co_other=float(n_co_other),
                score=score,
                kuota=kuota,
            )
            entry = res.summary()
            entry["n_co_itb"] = int(n_co_itb)
            entry["n_co_other"] = n_co_other
            entry["veteran_q_gt440"] = float(q_gt440)
            rows.append(entry)
    return rows


def build_stage2_lookup_table(
    corpus: PustakawanCorpus,
    *,
    n_co_grid: tuple[int, ...] = STAGE2_LOOKUP_N_CO_GRID,
    n_submit: int = 228,
    n_ms: int | None = None,
    alpha_itb: float = DEFAULT_ALPHA_ITB,
    delta_tail: float = 0.0,
    p_ms: float = DEFAULT_P_MS,
    p_hadir: float = DEFAULT_P_HADIR,
    p_tie_loss: float | None = None,
    quality_regimes: tuple[float, ...] = STAGE2_QUALITY_REGIMES,
) -> list[dict[str, Any]]:
    """Build ready-to-use Stage 2 lookup table across ``N_CO_ITB`` and veteran quality."""
    table: list[dict[str, Any]] = []
    for n_co in n_co_grid:
        rows = evaluate_stage2_conditioned(
            corpus,
            n_co_itb=n_co,
            n_submit=n_submit,
            n_ms=n_ms,
            alpha_itb=alpha_itb,
            delta_tail=delta_tail,
            p_ms=p_ms,
            p_hadir=p_hadir,
            p_tie_loss=p_tie_loss,
            quality_regimes=quality_regimes,
        )
        entry: dict[str, Any] = {"n_co_itb": int(n_co), "n_co_other": max(0, int(n_co) - 1)}
        for r in rows:
            pct_label = int(round(r["veteran_q_gt440"] * 100))
            key = f"p_pass_{r['tail_anchor']}_q{pct_label}"
            entry[key] = float(r["p_pass"])
        table.append(entry)
    return table


# ---------------------------------------------------------------------------
# Stage 3: Live score YouTube CAT BKN 2026 per-subtest shift estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage3ShiftEstimate:
    """Agency-fixed-effect subtest & tail quantile shift estimate from live scores."""

    n_rows: int
    n_agencies_csv: int
    n_agencies_matched: int
    matched_mode: str  # 'agency_fixed_effect' | 'pooled_fallback'
    unmatched_agencies: tuple[str, ...]
    delta_twk: float
    delta_tiu: float
    delta_tkp: float
    delta_mean_total: float
    quantile_shifts: dict[str, float]  # P90, P95, P98
    delta_tail_est: float
    delta_tail_se: float
    p_tie_loss_adjusted: float | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_agencies_csv": self.n_agencies_csv,
            "n_agencies_matched": self.n_agencies_matched,
            "matched_mode": self.matched_mode,
            "unmatched_agencies": list(self.unmatched_agencies),
            "delta_twk": self.delta_twk,
            "delta_tiu": self.delta_tiu,
            "delta_tkp": self.delta_tkp,
            "delta_mean_total": self.delta_mean_total,
            "quantile_shifts": dict(self.quantile_shifts),
            "delta_tail_est": self.delta_tail_est,
            "delta_tail_se": self.delta_tail_se,
            "p_tie_loss_adjusted": self.p_tie_loss_adjusted,
        }


def load_live_scores_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Load and strictly validate anonymized live-score CSV ``(instansi, twk, tiu, tkp)``."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Live scores CSV not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Live scores CSV is empty or missing header row")
        norm_map = {_normalize_header(col): col for col in reader.fieldnames}
        pii_found = sorted(col for col in norm_map if col in _ALL_PII_HEADERS)
        if pii_found:
            raise ValueError(f"Zero-PII violation: forbidden columns in live scores CSV: {pii_found}")
        missing = [col for col in _STAGE3_REQUIRED_COLS if col not in norm_map]
        if missing:
            raise ValueError(
                f"Live scores CSV missing required columns {missing}; found {sorted(norm_map)}"
            )

        records: list[dict[str, Any]] = []
        for line_no, raw_row in enumerate(reader, start=2):
            inst = str(raw_row[norm_map["instansi"]] or "").strip()
            if not inst:
                raise ValueError(f"Row {line_no}: empty instansi")
            rec: dict[str, Any] = {"instansi": inst}
            total = 0.0
            for sub in ("twk", "tiu", "tkp"):
                raw_val = raw_row[norm_map[sub]]
                try:
                    val = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Row {line_no}: non-numeric {sub}={raw_val!r}") from exc
                if not 0.0 <= val <= float(SUBTEST_MAX[sub]):
                    raise ValueError(
                        f"Row {line_no}: {sub}={val} outside valid bounds [0, {SUBTEST_MAX[sub]}]"
                    )
                rec[sub] = val
                total += val
            rec["total"] = total
            records.append(rec)

    if not records:
        raise ValueError("Live scores CSV contains zero data rows")
    return records


def _norm_agency_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", name.lower())).strip()


def _compute_subtest_shifted_tie_loss(
    baseline_subtests: np.ndarray,
    *,
    d_twk: float,
    d_tiu: float,
    d_tkp: float,
    target_subtests: tuple[int, int, int] = DEFAULT_SUBTESTS,
    score: float = DEFAULT_SCORE,
) -> float | None:
    """Recompute tie-loss at ``score`` after shifting 2024 S-1 subtests by ``(d_twk, d_tiu, d_tkp)``."""
    if baseline_subtests.size == 0:
        return None
    twk_s = np.clip(baseline_subtests[:, 0] + float(d_twk), 0.0, float(SUBTEST_MAX["twk"]))
    tiu_s = np.clip(baseline_subtests[:, 1] + float(d_tiu), 0.0, float(SUBTEST_MAX["tiu"]))
    tkp_s = np.clip(baseline_subtests[:, 2] + float(d_tkp), 0.0, float(SUBTEST_MAX["tkp"]))
    tot_s = twk_s + tiu_s + tkp_s

    band = np.abs(tot_s - float(score)) <= 2.0
    if int(np.sum(band)) < 20:
        band = np.abs(tot_s - float(score)) <= 5.0
    if int(np.sum(band)) == 0:
        return None

    u_twk, u_tiu, u_tkp = (float(x) for x in target_subtests)
    bt, bi, bk = twk_s[band], tiu_s[band], tkp_s[band]
    beats = (bk > u_tkp) | ((bk == u_tkp) & (bi > u_tiu)) | ((bk == u_tkp) & (bi == u_tiu) & (bt > u_twk))
    exact = (bk == u_tkp) & (bi == u_tiu) & (bt == u_twk)
    return float((np.sum(beats) + 0.5 * np.sum(exact)) / float(bt.size))


def estimate_live_score_shift(
    csv_path: Path,
    *,
    db_path: Path = DEFAULT_SKD_DB,
    min_hist_n: int = 30,
    seed: int = DEFAULT_SOBOL_SEED,
    target_subtests: tuple[int, int, int] = DEFAULT_SUBTESTS,
    score: float = DEFAULT_SCORE,
) -> Stage3ShiftEstimate:
    """Estimate agency-fixed-effect S-1 subtest and P90-P98 tail shifts from 2026 live scores."""
    records = load_live_scores_csv(csv_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = _norm_agency_name(rec["instansi"])
        grouped.setdefault(key, []).append(rec)

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # Strictly S-1 UMUM baseline (exclude SLTA/D-III/S-2 and RekapNasional duplicates).
        hist_rows = con.execute(
            """
            SELECT f.instansi, p.twk, p.tiu, p.tkp, p.total
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f USING (file_sha256, formasi_id)
            JOIN skd_source_file s USING (file_sha256)
            WHERE s.periode_seleksi = 2024
              AND s.file_name <> ?
              AND p.tahun_skd = 2024
              AND UPPER(f.jenis_formasi) = 'UMUM'
              AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND p.twk IS NOT NULL
              AND p.tiu IS NOT NULL
              AND p.tkp IS NOT NULL
              AND p.total IS NOT NULL
            """,
            [REKAP_NASIONAL_FILE],
        ).fetchall()
    finally:
        con.close()

    by_agency: dict[str, list[tuple[float, float, float, float]]] = {}
    all_hist: list[tuple[float, float, float, float]] = []
    for inst_raw, twk, tiu, tkp, total in hist_rows:
        tup = (float(twk), float(tiu), float(tkp), float(total))
        all_hist.append(tup)
        by_agency.setdefault(_norm_agency_name(str(inst_raw)), []).append(tup)

    pooled_arr = np.asarray(all_hist, dtype=float)
    matched_weights: list[float] = []
    matched_deltas: list[tuple[float, float, float]] = []
    matched_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    unmatched: list[str] = []

    for norm_key, recs in sorted(grouped.items()):
        hist_match = by_agency.get(norm_key)
        if hist_match is None or len(hist_match) < min_hist_n:
            candidates = [k for k in by_agency if norm_key and (norm_key in k or k in norm_key)]
            if len(candidates) == 1 and len(by_agency[candidates[0]]) >= min_hist_n:
                hist_match = by_agency[candidates[0]]
        if hist_match is None or len(hist_match) < min_hist_n:
            unmatched.append(recs[0]["instansi"])
            continue

        arr_26 = np.asarray([[r["twk"], r["tiu"], r["tkp"], r["total"]] for r in recs], dtype=float)
        arr_24 = np.asarray(hist_match, dtype=float)
        matched_weights.append(float(len(recs)))
        matched_deltas.append(
            (
                float(np.mean(arr_26[:, 0]) - np.mean(arr_24[:, 0])),
                float(np.mean(arr_26[:, 1]) - np.mean(arr_24[:, 1])),
                float(np.mean(arr_26[:, 2]) - np.mean(arr_24[:, 2])),
            )
        )
        matched_pairs.append((arr_26[:, 3], arr_24[:, 3]))

    q_probs = np.array([0.90, 0.95, 0.98], dtype=float)
    q_labels = ("P90", "P95", "P98")
    rng = np.random.default_rng(seed)
    n_boot = 200
    boot_vals = np.empty(n_boot, dtype=float)

    if matched_weights:
        mode = "agency_fixed_effect"
        w = np.asarray(matched_weights, dtype=float)
        w = w / np.sum(w)
        deltas_arr = np.asarray(matched_deltas, dtype=float)
        d_twk, d_tiu, d_tkp = (float(np.sum(w * deltas_arr[:, idx])) for idx in range(3))

        # Per-agency weighted quantile shifts (eliminates 2024 agency-size composition bias).
        per_agency_q24 = [np.quantile(t24_a, q_probs) for _, t24_a in matched_pairs]
        per_agency_qshift = np.asarray(
            [np.quantile(t26_a, q_probs) - q24_a for (t26_a, _), q24_a in zip(matched_pairs, per_agency_q24)],
            dtype=float,
        )
        weighted_qshift = np.sum(w[:, None] * per_agency_qshift, axis=0)
        q_shifts = {lbl: float(val) for lbl, val in zip(q_labels, weighted_qshift)}

        # Agency-stratified bootstrap for SE.
        for b in range(n_boot):
            b_shifts = np.empty((len(matched_pairs), 3), dtype=float)
            for idx_a, ((t26_a, _), q24_a) in enumerate(zip(matched_pairs, per_agency_q24)):
                samp = rng.choice(t26_a, size=t26_a.size, replace=True)
                b_shifts[idx_a] = np.quantile(samp, q_probs) - q24_a
            boot_vals[b] = float(np.mean(np.sum(w[:, None] * b_shifts, axis=0)))
    else:
        mode = "pooled_fallback"
        arr_26 = np.asarray([[r["twk"], r["tiu"], r["tkp"], r["total"]] for r in records], dtype=float)
        d_twk = float(np.mean(arr_26[:, 0]) - np.mean(pooled_arr[:, 0]))
        d_tiu = float(np.mean(arr_26[:, 1]) - np.mean(pooled_arr[:, 1]))
        d_tkp = float(np.mean(arr_26[:, 2]) - np.mean(pooled_arr[:, 2]))
        t26 = arr_26[:, 3]
        q24_ref = np.quantile(pooled_arr[:, 3], q_probs)
        q_shifts = {lbl: float(val) for lbl, val in zip(q_labels, np.quantile(t26, q_probs) - q24_ref)}
        for b in range(n_boot):
            sample = rng.choice(t26, size=t26.size, replace=True)
            boot_vals[b] = float(np.mean(np.quantile(sample, q_probs) - q24_ref))

    delta_tail_est = float(np.clip(np.mean(list(q_shifts.values())), -40.0, 40.0))
    se_boot = float(np.std(boot_vals, ddof=1)) if n_boot > 1 else 4.0
    delta_tail_se = float(np.clip(max(se_boot, 1.5), 1.5, DEFAULT_DELTA_TAIL_STD))

    p_tie_adj = _compute_subtest_shifted_tie_loss(
        pooled_arr[:, :3],
        d_twk=d_twk,
        d_tiu=d_tiu,
        d_tkp=d_tkp,
        target_subtests=target_subtests,
        score=score,
    )

    return Stage3ShiftEstimate(
        n_rows=len(records),
        n_agencies_csv=len(grouped),
        n_agencies_matched=len(matched_weights),
        matched_mode=mode,
        unmatched_agencies=tuple(sorted(unmatched)),
        delta_twk=d_twk,
        delta_tiu=d_tiu,
        delta_tkp=d_tkp,
        delta_mean_total=float(d_twk + d_tiu + d_tkp),
        quantile_shifts=q_shifts,
        delta_tail_est=delta_tail_est,
        delta_tail_se=delta_tail_se,
        p_tie_loss_adjusted=p_tie_adj,
    )


# ---------------------------------------------------------------------------
# Unified forecast runner, Markdown/JSON report writer, and CLI
# ---------------------------------------------------------------------------


def _assert_no_pii_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _normalize_header(k) in _ALL_PII_HEADERS:
                raise ValueError(f"Zero-PII guard blocked output key: {k!r}")
            _assert_no_pii_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_pii_keys(item)


def run_itb_forecast(
    *,
    db_path: Path = DEFAULT_SKD_DB,
    n_submit: int = 228,
    n_ms: int | None = None,
    n_co_itb: int | None = None,
    live_scores_csv: Path | None = None,
    alpha_itb: float = DEFAULT_ALPHA_ITB,
    p_ms: float = DEFAULT_P_MS,
    p_hadir: float = DEFAULT_P_HADIR,
    sobol_samples: int = DEFAULT_SOBOL_SAMPLES,
    seed: int = DEFAULT_SOBOL_SEED,
    score: float = DEFAULT_SCORE,
    kuota: int = DEFAULT_KUOTA,
) -> dict[str, Any]:
    """Run deterministic Stage 0 -> 1 -> 2 -> 3 ITB exceedance forecast."""
    corpus = load_pustakawan_corpus(db_path=db_path, score_threshold=score, target_subtests=DEFAULT_SUBTESTS)

    stage3: Stage3ShiftEstimate | None = None
    active_p_tie_loss: float | None = None
    if live_scores_csv is not None:
        stage3 = estimate_live_score_shift(
            live_scores_csv,
            db_path=db_path,
            seed=seed,
            target_subtests=DEFAULT_SUBTESTS,
            score=score,
        )
        active_stage = 3
        active_delta_tail = stage3.delta_tail_est
        active_delta_std = stage3.delta_tail_se
        active_p_tie_loss = stage3.p_tie_loss_adjusted
    elif n_co_itb is not None:
        active_stage = 2
        active_delta_tail = 0.0
        active_delta_std = DEFAULT_DELTA_TAIL_STD
    elif n_ms is not None:
        active_stage = 1
        active_delta_tail = 0.0
        active_delta_std = DEFAULT_DELTA_TAIL_STD
    else:
        active_stage = 0
        active_delta_tail = 0.0
        active_delta_std = DEFAULT_DELTA_TAIL_STD

    co_scenarios = default_carryover_scenarios(corpus)
    stage0_sobol = sobol_variance_decomposition(
        corpus,
        n_samples=sobol_samples,
        seed=seed,
        n_submit_bounds=(207.0, 300.0),
        kuota=kuota,
        score=score,
        delta_tail_mean=0.0,
        delta_tail_std=DEFAULT_DELTA_TAIL_STD,
        p_hadir=p_hadir,
    )

    # Active headline results.
    if n_co_itb is not None:
        stage2_active = evaluate_stage2_conditioned(
            corpus,
            n_co_itb=n_co_itb,
            n_submit=n_submit,
            n_ms=n_ms,
            alpha_itb=alpha_itb,
            delta_tail=active_delta_tail,
            p_ms=p_ms,
            p_hadir=p_hadir,
            p_tie_loss=active_p_tie_loss,
            score=score,
            kuota=kuota,
        )
        headline = [r for r in stage2_active if abs(r["veteran_q_gt440"] - 0.17) < 1e-9]
    else:
        stage2_active = None
        headline = [
            evaluate_stage0_scenario(
                corpus,
                n_submit=n_submit,
                n_ms=n_ms,
                tail_anchor=anchor,
                alpha_itb=alpha_itb,
                delta_tail=active_delta_tail,
                p_ms=p_ms,
                p_hadir=p_hadir,
                carryover=co_scenarios["central"],
                p_tie_loss=active_p_tie_loss,
                score=score,
                kuota=kuota,
            ).summary()
            for anchor in ("full", "magnet")
        ]

    # Active posterior uncertainty (shrinks across Stage 1/2/3).
    n_sub_bounds = (float(n_submit), float(n_submit)) if active_stage >= 1 else (207.0, 300.0)
    if active_stage == 0:
        active_sobol = stage0_sobol
    else:
        active_sobol = sobol_variance_decomposition(
            corpus,
            n_samples=sobol_samples,
            seed=seed,
            n_submit_bounds=n_sub_bounds,
            kuota=kuota,
            score=score,
            delta_tail_mean=active_delta_tail,
            delta_tail_std=active_delta_std,
            n_ms_fixed=n_ms,
            n_co_itb_fixed=n_co_itb,
            p_hadir=p_hadir,
            p_tie_loss_override=active_p_tie_loss,
        )

    var_stage0 = float(stage0_sobol["var_p_pass"])
    var_active = float(active_sobol["var_p_pass"])
    variance_reduction = (1.0 - var_active / var_stage0) if var_stage0 > 0 else 0.0

    stage0_matrix = build_stage0_matrix(
        corpus,
        alpha_itb=alpha_itb,
        p_ms=p_ms,
        p_hadir=p_hadir,
    )
    stage2_lookup = build_stage2_lookup_table(
        corpus,
        n_submit=n_submit,
        n_ms=n_ms,
        alpha_itb=alpha_itb,
        delta_tail=active_delta_tail,
        p_ms=p_ms,
        p_hadir=p_hadir,
        p_tie_loss=active_p_tie_loss,
    )

    report = {
        "target": ITB_TARGET_LABEL,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "active_stage": active_stage,
        "inputs": {
            "n_submit": int(n_submit),
            "n_ms": int(n_ms) if n_ms is not None else None,
            "n_co_itb": int(n_co_itb) if n_co_itb is not None else None,
            "live_scores_csv": str(live_scores_csv) if live_scores_csv is not None else None,
            "score_fixed": float(score),
            "subtests_fixed": {"twk": DEFAULT_SUBTESTS[0], "tiu": DEFAULT_SUBTESTS[1], "tkp": DEFAULT_SUBTESTS[2]},
            "kuota": int(kuota),
            "alpha_itb": float(alpha_itb),
            "p_ms": float(p_ms),
            "p_hadir": float(p_hadir),
            "active_delta_tail": float(active_delta_tail),
            "active_delta_tail_std": float(active_delta_std),
            "sobol_samples": int(sobol_samples),
            "seed": int(seed),
        },
        "assumptions": {
            "coverage_agencies": f"{OBSERVED_ACTIVE_AGENCIES}/{TOTAL_ACTIVE_AGENCIES} ({NATIONAL_COVERAGE:.1%})",
            "skb_fail_posterior": f"Beta({int(PERPUSNAS_SKB_FAIL_ALPHA)}, {int(PERPUSNAS_SKB_FAIL_BETA)}) (5/22 S-1 Perpustakaan >=440)",
            "hard_floor_co_gt_440": HARD_FLOOR_CO_GT_440,
            "p_exact_ip": DEFAULT_P_EXACT_IP,
            "self_exclusion": 1,
            "tie_order": "TKP -> TIU -> TWK",
            "zero_pii": True,
        },
        "corpus_summary": corpus.summary(),
        "carryover_scenarios": {k: v.summary() for k, v in co_scenarios.items()},
        "headline": headline,
        "stage2_active": stage2_active,
        "stage2_lookup": stage2_lookup,
        "stage3_shift": stage3.summary() if stage3 is not None else None,
        "stage0_matrix": stage0_matrix,
        "sobol_stage0": stage0_sobol,
        "sobol_active": active_sobol,
        "variance_reduction_vs_stage0": float(variance_reduction),
    }
    _assert_no_pii_keys(report)
    return report


def render_forecast_markdown(report: dict[str, Any]) -> str:
    """Render structured, zero-PII Markdown forecast report."""
    inp = report["inputs"]
    cs = report["corpus_summary"]
    tb = cs["tie_breaker_440"]
    sob = report["sobol_active"]
    stage = report["active_stage"]

    lines: list[str] = [
        f"# ITB SKD Fixed-Score Forecast — Stage {stage}",
        "",
        f"> **Target:** `{report['target']}` | **Skor tetap 2024:** `{int(inp['score_fixed'])}` (`TWK={inp['subtests_fixed']['twk']}`, `TIU={inp['subtests_fixed']['tiu']}`, `TKP={inp['subtests_fixed']['tkp']}`) | **Kuota:** `k={inp['kuota']}` (Top `{3 * inp['kuota']}` lolos SKB)",
        f"> **Generated (UTC):** `{report['generated_at_utc']}` | **Zero PII:** `True` | **Seed:** `{inp['seed']}`",
        "",
        "## 1. Headline & Distribusi Peringkat",
        "",
        "| Anchor | P(Lolos Top 6) | Rank 1–2 | Rank 3–4 | Rank 5–6 | Gugur | E[K_fresh] | E[K_tie] | E[K_CO] | E[K_total] |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for h in report["headline"]:
        lines.append(
            f"| `{h['tail_anchor']}` | **{h['p_pass']:.2%}** | {h['p_rank_1_2']:.2%} | {h['p_rank_3_4']:.2%} | {h['p_rank_5_6']:.2%} | {h['p_gugur']:.2%} | {h['expected_k_fresh_gt']:.2f} | {h['expected_k_tie_loss']:.2f} | {h['expected_k_co_gt']:.2f} | {h['expected_k_total']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"- **Interval Ketidakpastian (Sobol Stage {stage}):** mean `{sob['mean_p_pass']:.2%}`, std `{sob['std_p_pass']:.2%}`, P05 / P50 / P95 = `{sob['p05_p_pass']:.2%}` / `{sob['p50_p_pass']:.2%}` / `{sob['p95_p_pass']:.2%}`",
            f"- **Penyusutan varians vs Stage 0:** `{report['variance_reduction_vs_stage0']:.1%}`",
            "",
            "## 2. Asumsi & Jangkar Korpus 2024",
            "",
            f"- **Korpus terdeduplikasi:** `{cs['n_formasi']}` formasi / `{cs['n_instansi']}` instansi (`{cs['n_overlap_kode_lokasi']}` overlap `kode_lokasi` dihapus dari `Hasil_SKD_RekapNasional_2024.xlsx`).",
            f"- **Ekor tak bersyarat (`>440`):** Full `{cs['full_tail']['n_gt_threshold']}/{cs['full_tail']['n_scored']} = {cs['full_tail']['rate_gt_threshold']:.3%}`, Magnet (`N/k>=25`) `{cs['magnet_tail']['n_gt_threshold']}/{cs['magnet_tail']['n_scored']} = {cs['magnet_tail']['rate_gt_threshold']:.3%}`.",
            f"- **Verifikasi PG (`S-1 UMUM >440`):** `{cs['pg_check_s1_umum_2024']['n_pg_pass']}/{cs['pg_check_s1_umum_2024']['n_total_gt_threshold']} = {cs['pg_check_s1_umum_2024']['pass_rate']:.1%}`.",
            f"- **Tie-breaker `(110,145,185)` (`n={tb['n_tied']}`):** `p_tie_loss = {tb['p_tie_loss']:.2%}` (kalah langsung `{tb['n_beats_target']}`, seri identik `{tb['n_exact_tie']}`, menang `{tb['n_loses_to_target']}`; median TKP `{tb['tkp_median']:.0f}`).",
            f"- **Carry-over finite population:** cakupan `{report['assumptions']['coverage_agencies']}`, posterior gagal SKB `{report['assumptions']['skb_fail_posterior']}`, `p_exact_IP = {report['assumptions']['p_exact_ip']}`, hard floor `>= {report['assumptions']['hard_floor_co_gt_440']}`.",
            f"- **Funnel aktif:** `N_submit={inp['n_submit']}`, `N_MS={inp['n_ms']}`, `N_CO_ITB={inp['n_co_itb']}`, `alpha_itb={inp['alpha_itb']}`, `delta_tail={inp['active_delta_tail']:+.2f}` (std `{inp['active_delta_tail_std']:.2f}`), `p_MS={inp['p_ms']}`, `p_hadir={inp['p_hadir']}`.",
            "",
        ]
    )

    sec = 3
    if report["stage3_shift"] is not None:
        s3 = report["stage3_shift"]
        lines.extend(
            [
                f"## {sec}. Stage 3 — Estimasi Shift Live Score 2026",
                "",
                f"- **Mode:** `{s3['matched_mode']}` | **Baris CSV:** `{s3['n_rows']}` | **Instansi cocok:** `{s3['n_agencies_matched']}/{s3['n_agencies_csv']}`",
                f"- **Shift rata-rata subtes:** `TWK={s3['delta_twk']:+.2f}`, `TIU={s3['delta_tiu']:+.2f}`, `TKP={s3['delta_tkp']:+.2f}`, `Total={s3['delta_mean_total']:+.2f}`",
                f"- **Shift kuantil ekor (berbobot per instansi S-1):** `P90={s3['quantile_shifts']['P90']:+.2f}`, `P95={s3['quantile_shifts']['P95']:+.2f}`, `P98={s3['quantile_shifts']['P98']:+.2f}` → **`delta_tail_est={s3['delta_tail_est']:+.2f}`** (SE `{s3['delta_tail_se']:.2f}`)"
                + (
                    f" | `p_tie_loss_adj={s3['p_tie_loss_adjusted']:.2%}`"
                    if s3.get("p_tie_loss_adjusted") is not None
                    else ""
                ),
                "",
            ]
        )
        sec += 1

    lines.extend(
        [
            f"## {sec}. Matriks Sensitivitas Stage 0",
            "",
            "### Pertumbuhan `N_submit` (`alpha_itb` aktif, `delta_tail=0`, CO=central)",
            "",
            "| N_submit | Full P(Lolos) | Magnet P(Lolos) | Full Gugur | Magnet Gugur |",
            "|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    by_n: dict[int, dict[str, dict[str, Any]]] = {}
    for r in report["stage0_matrix"]["by_n_submit"]:
        by_n.setdefault(r["n_submit"], {})[r["tail_anchor"]] = r
    for n_sub, pair in by_n.items():
        lines.append(
            f"| {n_sub} | {pair['full']['p_pass']:.2%} | {pair['magnet']['p_pass']:.2%} | {pair['full']['p_gugur']:.2%} | {pair['magnet']['p_gugur']:.2%} |"
        )

    lines.extend(
        [
            "",
            "### Skenario Carry-Over (`N_submit=228`, `delta_tail=0`)",
            "",
            "| Skenario | M_elig | known_atoms | E[K_CO] | Full P(Lolos) | Magnet P(Lolos) |",
            "|:---|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    by_co: dict[str, dict[str, dict[str, Any]]] = {}
    for r in report["stage0_matrix"]["by_carryover"]:
        by_co.setdefault(r["carryover_scenario"], {})[r["tail_anchor"]] = r
    for name, pair in by_co.items():
        f = pair["full"]
        lines.append(
            f"| `{name}` | {f['carryover_m_elig']} | {f['carryover_known_atoms']} | {f['expected_k_co_gt']:.2f} | {f['p_pass']:.2%} | {pair['magnet']['p_pass']:.2%} |"
        )

    lines.extend(
        [
            "",
            "### Skenario `delta_tail` (`N_submit=228`, CO=central)",
            "",
            "| delta_tail | Full P(Lolos) | Magnet P(Lolos) | E[K_fresh Full] | E[K_fresh Magnet] |",
            "|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    by_d: dict[float, dict[str, dict[str, Any]]] = {}
    for r in report["stage0_matrix"]["by_delta_tail"]:
        by_d.setdefault(r["delta_tail"], {})[r["tail_anchor"]] = r
    for dval, pair in by_d.items():
        lines.append(
            f"| `{dval:+.1f}` | {pair['full']['p_pass']:.2%} | {pair['magnet']['p_pass']:.2%} | {pair['full']['expected_k_fresh_gt']:.2f} | {pair['magnet']['expected_k_fresh_gt']:.2f} |"
        )

    sec += 1
    lines.extend(
        [
            "",
            f"## {sec}. Tabel Lookup Stage 2 (Kondisi Eksak `N_CO,ITB`)",
            "",
            "| N_CO,ITB | N_CO_lain | Full q=10% | Full q=17% | Full q=25% | Mag q=10% | Mag q=17% | Mag q=25% |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )
    for row in report["stage2_lookup"]:
        lines.append(
            f"| {row['n_co_itb']} | {row['n_co_other']} | {row['p_pass_full_q10']:.2%} | {row['p_pass_full_q17']:.2%} | {row['p_pass_full_q25']:.2%} | {row['p_pass_magnet_q10']:.2%} | {row['p_pass_magnet_q17']:.2%} | {row['p_pass_magnet_q25']:.2%} |"
        )

    sec += 1
    lines.extend(
        [
            "",
            f"## {sec}. Dekomposisi Varians Sobol (Stage {stage}, `n={sob['n_samples']}`)",
            "",
            "| Faktor | S_i (First-Order) | S_Ti (Total-Order) | Pangsa |",
            "|:---|:---:|:---:|:---:|",
        ]
    )
    for name, share in sorted(sob["normalized_share"].items(), key=lambda x: -x[1]):
        lines.append(
            f"| `{name}` | {sob['first_order_si'][name]:.4f} | {sob['total_order_sti'][name]:.4f} | {share:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_forecast_reports(
    report: dict[str, Any],
    *,
    out_md: Path = DEFAULT_OUT_MD,
    out_json: Path = DEFAULT_OUT_JSON,
) -> tuple[Path, Path]:
    """Persist zero-PII JSON and Markdown reports."""
    _assert_no_pii_keys(report)
    out_json_path = Path(out_json)
    out_md_path = Path(out_md)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)

    out_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md_path.write_text(render_forecast_markdown(report), encoding="utf-8")
    return out_md_path, out_json_path


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cpns_skd.itb_forecast",
        description="Sequential Bayesian SKD exceedance forecast for ITB 5374 (S_0=440, k=2).",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_SKD_DB, help="Path to skd_hist.duckdb")
    parser.add_argument("--n-submit", type=int, default=228, help="Total applicants submitting at ITB")
    parser.add_argument("--n-ms", type=int, default=None, help="Stage 1: observed MS count at ITB")
    parser.add_argument("--n-co-itb", type=int, default=None, help="Stage 2: observed carry-over count at ITB (incl. self)")
    parser.add_argument("--live-scores-csv", type=Path, default=None, help="Stage 3: anonymized CSV (instansi, twk, tiu, tkp)")
    parser.add_argument("--alpha-itb", type=float, default=DEFAULT_ALPHA_ITB, help="ITB prestige shift prior in points")
    parser.add_argument("--p-ms", type=float, default=DEFAULT_P_MS, help="Stage 0 admin pass rate")
    parser.add_argument("--p-hadir", type=float, default=DEFAULT_P_HADIR, help="Exam attendance rate")
    parser.add_argument("--sobol-samples", type=int, default=DEFAULT_SOBOL_SAMPLES, help="Power-of-2 QMC Sobol sample count")
    parser.add_argument("--seed", type=int, default=DEFAULT_SOBOL_SEED, help="Deterministic RNG seed")
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD, help="Output Markdown report path")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON report path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    report = run_itb_forecast(
        db_path=args.db,
        n_submit=args.n_submit,
        n_ms=args.n_ms,
        n_co_itb=args.n_co_itb,
        live_scores_csv=args.live_scores_csv,
        alpha_itb=args.alpha_itb,
        p_ms=args.p_ms,
        p_hadir=args.p_hadir,
        sobol_samples=args.sobol_samples,
        seed=args.seed,
    )
    out_md, out_json = write_forecast_reports(report, out_md=args.out_md, out_json=args.out_json)
    print(f"Stage {report['active_stage']} forecast written to {out_md} and {out_json}")
    for h in report["headline"]:
        print(
            f"  [{h['tail_anchor']:6s}] P(Lolos Top 6)={h['p_pass']:.2%} "
            f"(R1-2={h['p_rank_1_2']:.2%}, R3-4={h['p_rank_3_4']:.2%}, R5-6={h['p_rank_5_6']:.2%}, Gugur={h['p_gugur']:.2%})"
        )
    print(f"  Sobol variance reduction vs Stage 0: {report['variance_reduction_vs_stage0']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
