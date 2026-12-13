"""Supply-concentration & carry-over mixture stress test for 2026 Pustakawan CPNS.

Models two macro structural shifts between 2024 (broad Pemda + Perpusnas + K/L
supply) and 2026 (concentrated 58-seat central-agency Pustakawan supply):

1. Bottom-up gravity allocation of a national Pustakawan applicant pool
   (N_pool) across all 47 exact S-1 Ilmu Perpustakaan Pustakawan formations,
   accounting for quota elasticity, location/agency magnet attraction,
   qualification breadth, and heavy barriers (IELTS + boarding school).
2. Two-component competitor mixture:
   - Carry-over 2024 veterans (fraction pi_reuse): 100% present, 100% PG pass,
     scores drawn directly from empirical carry-over/P/L right-tail (no delta_t).
   - Fresh 2026 test-takers (1 - pi_reuse): Binomial attendance & PG pass,
     scores drawn from F_fresh + cross-year shift delta_t ~ N(0, tau_year^2).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_SKD_DB,
    DEFAULT_TARGET_CSV,
    PG_FLOOR,
    PG_TKP,
    PG_TIU,
    PG_TWK,
    SCORE_CEILING,
)
from .model_eb import (
    DEFAULT_TAU,
    classify_breadth,
    fit_eb_model,
    load_training_frames,
    target_parameters,
)
from .shortlist import detect_allocation_risk
from .targets import load_target_csv

DEFAULT_STRESS_MD = DEFAULT_SKD_DB.with_name("stress_test_itb.md")
DEFAULT_STRESS_JSON = DEFAULT_SKD_DB.with_name("stress_test_itb.json")

_REGIONAL_HUB_KEYWORDS = (
    "UNIVERSITAS HASANUDDIN",
    "UNIVERSITAS SUMATERA UTARA",
    "UNIVERSITAS NEGERI MEDAN",
    "POLITEKNIK NEGERI BATAM",
    "POLITEKNIK NEGERI SUBANG",
    "INSTITUT SENI BUDAYA INDONESIA BANDUNG",
)


def attraction_tier(instansi: Any, lokasi_formasi: Any) -> tuple[str, float]:
    """Classify a Pustakawan formation into a documented gravity attraction tier."""
    inst_u = str(instansi or "").upper()
    loc_u = str(lokasi_formasi or "").upper()
    if "SMA UNGGUL GARUDA" in loc_u:
        return "garuda_ielts_asrama", 0.35
    if detect_allocation_risk(instansi, lokasi_formasi) == "magnet_ptn_jawa":
        return "magnet_ptn_jawa", 3.5
    if any(kw in inst_u for kw in ("KELAUTAN", "PERTANIAN", "GIZI", "KEUANGAN")):
        return "kl_pusat_tukin", 2.5
    if "DASAR DAN MENENGAH" in inst_u or any(kw in loc_u for kw in _REGIONAL_HUB_KEYWORDS):
        return "regional_hub", 1.5
    return "non_magnet_daerah", 1.0


_BREADTH_WEIGHT = {
    "eksklusif_perpus": 1.0,
    "serumpun_terbatas": 1.6,
    "lintas_jurusan_lebar": 2.5,
}


def gravity_allocate_pool(
    pustakawan_targets: pd.DataFrame,
    n_pool: int,
    *,
    quota_exponent: float = 0.75,
    java_magnet_weight: float | None = None,
) -> pd.DataFrame:
    """Allocate a national Pustakawan applicant pool across formations via gravity weights."""
    if n_pool < 0:
        raise ValueError("n_pool must be >= 0")
    frame = pustakawan_targets.copy()
    tiers: list[str] = []
    weights: list[float] = []
    for row in frame.itertuples(index=False):
        rec = row._asdict()
        tier_name, loc_w = attraction_tier(rec["instansi"], rec["lokasi_formasi"])
        if tier_name == "magnet_ptn_jawa" and java_magnet_weight is not None:
            loc_w = float(java_magnet_weight)
        breadth = classify_breadth(rec["nama_pendidikan"])
        bw = _BREADTH_WEIGHT.get(breadth, 1.0)
        kuota = max(int(rec["kuota"]), 1)
        tiers.append(tier_name)
        weights.append((kuota**quota_exponent) * loc_w * bw)
    w_arr = np.asarray(weights, dtype=float)
    shares = w_arr / np.sum(w_arr) if np.sum(w_arr) > 0 else np.zeros_like(w_arr)
    frame["attraction_tier"] = tiers
    frame["breadth"] = [classify_breadth(x) for x in frame["nama_pendidikan"]]
    frame["gravity_weight"] = w_arr
    frame["gravity_share"] = shares
    frame["n_allocated"] = shares * float(n_pool)
    return frame


@dataclass
class MixtureResult:
    n_total: int
    kuota: int
    pi_reuse: float
    cutoff_p50: float
    cutoff_p80: float
    cutoff_p90: float
    p_lolos_fixed: float
    expected_m_reuse: float
    expected_m_fresh: float


def simulate_mixture_cutoff(
    *,
    n_total: int,
    kuota: int,
    mu_fresh: float,
    sigma_fresh: float,
    p_hadir: float,
    p_pg_fresh: float,
    pi_reuse: float,
    carryover_scores: np.ndarray,
    fixed_score: float = 440.0,
    tau_year: float = DEFAULT_TAU,
    delta_year: float = 0.0,
    n_iterations: int = 5_000,
    seed: int = 20261213,
) -> MixtureResult:
    """Exact two-component Monte Carlo simulation (fresh 2026 + carry-over 2024).

    Carry-over veterans clear attendance (1.0) and PG (1.0) deterministically
    and are unaffected by 2026 exam difficulty shift ``delta_t``. Fresh 2026
    test-takers pass attendance/PG binomially and shift by ``delta_t ~ N(0, tau_year^2)``.
    Exact cutoff quantiles are obtained via order-statistic partitioning on
    the combined competitor draw per iteration; pass probability at ``fixed_score``
    is P(cutoff <= fixed_score).
    """
    if kuota < 1:
        raise ValueError("kuota must be >= 1")
    if n_total < 0:
        raise ValueError("n_total must be >= 0")
    if not 0.0 <= pi_reuse <= 1.0:
        raise ValueError("pi_reuse must be within [0, 1]")
    co_pool = np.asarray(carryover_scores, dtype=float)
    co_pool = co_pool[np.isfinite(co_pool)]
    if len(co_pool) == 0:
        raise ValueError("carryover_scores cannot be empty")

    rng = np.random.default_rng(seed)
    n_reuse_draws = rng.binomial(n_total, pi_reuse, size=n_iterations)
    n_fresh_draws = n_total - n_reuse_draws
    h_fresh = rng.binomial(n_fresh_draws, np.clip(p_hadir, 0.0, 1.0))
    m_fresh = rng.binomial(h_fresh, np.clip(p_pg_fresh, 0.0, 1.0))
    m_total = n_reuse_draws + m_fresh
    delta_t = (
        rng.normal(delta_year, tau_year, size=n_iterations)
        if tau_year > 0
        else np.full(n_iterations, delta_year, dtype=float)
    )

    slots = 3 * kuota
    cutoffs = np.full(n_iterations, float(PG_FLOOR), dtype=float)
    for i in range(n_iterations):
        m_i = int(m_total[i])
        if m_i <= slots:
            continue
        nr = int(n_reuse_draws[i])
        mf = int(m_fresh[i])
        parts: list[np.ndarray] = []
        if nr > 0:
            parts.append(co_pool[rng.integers(0, len(co_pool), size=nr)])
        if mf > 0:
            fresh_scores = rng.normal(mu_fresh + delta_t[i], sigma_fresh, size=mf)
            parts.append(np.clip(fresh_scores, PG_FLOOR, SCORE_CEILING))
        combined = parts[0] if len(parts) == 1 else np.concatenate(parts)
        kth_idx = m_i - slots
        cutoffs[i] = float(np.partition(combined, kth_idx)[kth_idx])

    q50, q80, q90 = np.quantile(cutoffs, [0.50, 0.80, 0.90], method="linear")
    return MixtureResult(
        n_total=int(n_total),
        kuota=int(kuota),
        pi_reuse=float(pi_reuse),
        cutoff_p50=float(q50),
        cutoff_p80=float(q80),
        cutoff_p90=float(q90),
        p_lolos_fixed=float(np.mean(cutoffs <= fixed_score)),
        expected_m_reuse=float(np.mean(n_reuse_draws)),
        expected_m_fresh=float(np.mean(m_fresh)),
    )


def load_carryover_pools(skd_db: Path) -> dict[str, np.ndarray]:
    """Load empirical 2023 carry-over (in 2024 cycle) and 2024 high-tail (>=400 P/L) pools."""
    con = duckdb.connect(str(skd_db), read_only=True)
    try:
        df = con.execute(
            """
            SELECT p.tahun_skd, p.total, p.keterangan
            FROM skd_hist_peserta_anon p
            JOIN skd_hist_formasi f ON f.file_sha256 = p.file_sha256 AND f.formasi_id = p.formasi_id
            JOIN skd_source_file s ON s.file_sha256 = p.file_sha256
            WHERE s.periode_seleksi = 2024
              AND UPPER(f.jenis_formasi) = 'UMUM'
              AND UPPER(f.jenjang_pendidikan) LIKE '%S-1%'
              AND p.twk >= ? AND p.tiu >= ? AND p.tkp >= ? AND p.total >= ?
            """,
            [PG_TWK, PG_TIU, PG_TKP, PG_FLOOR],
        ).df()
    finally:
        con.close()
    co_empirical = df.loc[df["tahun_skd"] == 2023, "total"].to_numpy(dtype=float)
    elite_tail = df.loc[
        (df["tahun_skd"] == 2024)
        & df["keterangan"].astype(str).str.contains("P/L", na=False)
        & (df["total"] >= 400),
        "total",
    ].to_numpy(dtype=float)
    return {
        "empirical_2023": co_empirical,
        "elite_veteran_400plus": elite_tail,
    }


def find_breakeven_n(
    *,
    kuota: int,
    mu_fresh: float,
    sigma_fresh: float,
    p_hadir: float,
    p_pg_fresh: float,
    pi_reuse: float,
    carryover_scores: np.ndarray,
    fixed_score: float = 440.0,
    target_prob: float = 0.80,
    tau_year: float = DEFAULT_TAU,
    delta_year: float = 0.0,
    n_max: int = 800,
    n_iterations: int = 3_000,
    seed: int = 20261213,
) -> int | None:
    """Largest applicant count N where P(Lolos at fixed_score) stays >= target_prob."""
    low, high = 3 * kuota, n_max
    r_high = simulate_mixture_cutoff(
        n_total=high, kuota=kuota, mu_fresh=mu_fresh, sigma_fresh=sigma_fresh,
        p_hadir=p_hadir, p_pg_fresh=p_pg_fresh, pi_reuse=pi_reuse,
        carryover_scores=carryover_scores, fixed_score=fixed_score,
        tau_year=tau_year, delta_year=delta_year, n_iterations=n_iterations, seed=seed,
    )
    if r_high.p_lolos_fixed >= target_prob:
        return None  # Still above target_prob even at n_max.
    best = low
    while low <= high:
        mid = (low + high) // 2
        res = simulate_mixture_cutoff(
            n_total=mid, kuota=kuota, mu_fresh=mu_fresh, sigma_fresh=sigma_fresh,
            p_hadir=p_hadir, p_pg_fresh=p_pg_fresh, pi_reuse=pi_reuse,
            carryover_scores=carryover_scores, fixed_score=fixed_score,
            tau_year=tau_year, delta_year=delta_year, n_iterations=n_iterations, seed=seed,
        )
        if res.p_lolos_fixed >= target_prob:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return int(best)


def main() -> None:
    parser = argparse.ArgumentParser(description="Supply-concentration & carry-over mixture stress test (ITB vs alternatives)")
    parser.add_argument("--skd-db", type=Path, default=DEFAULT_SKD_DB)
    parser.add_argument("--target-csv", type=Path, default=DEFAULT_TARGET_CSV)
    parser.add_argument("--fixed-score", type=float, default=440.0)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--delta-year", type=float, default=0.0)
    parser.add_argument("--n-iterations", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_STRESS_MD)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_STRESS_JSON)
    args = parser.parse_args()

    train_f, train_p = load_training_frames(args.skd_db)
    model = fit_eb_model(train_f, train_p, tau_year=args.tau)
    targets, _, _ = load_target_csv(args.target_csv)
    pust = targets[targets["jabatan"].str.upper().str.contains("PUSTAKAWAN")].copy().reset_index(drop=True)
    params = target_parameters(model, pust).set_index("target_uuid")
    co_pools = load_carryover_pools(args.skd_db)

    # Identify key benchmark formations (ITB + 6 realistic alternatives).
    candidates_spec = [
        ("ITB (Bandung, k=2, 1 prodi)", lambda r: "INSTITUT TEKNOLOGI BANDUNG" in r["lokasi_formasi"].upper()),
        ("ITS (Surabaya, k=2, 3 prodi)", lambda r: "SEPULUH NOPEMBER" in r["lokasi_formasi"].upper()),
        ("Unpad (Bandung, k=1, 1 prodi)", lambda r: "PADJADJARAN" in r["lokasi_formasi"].upper()),
        ("ITERA (Lampung, k=2, 3 prodi)", lambda r: "TEKNOLOGI SUMATERA" in r["lokasi_formasi"].upper()),
        ("USU (Medan, k=2, 2 prodi)", lambda r: "UNIVERSITAS SUMATERA UTARA" in r["lokasi_formasi"].upper()),
        ("Unhas (Makassar, k=4, 9 prodi)", lambda r: "HASANUDDIN" in r["lokasi_formasi"].upper()),
        ("KKP Pustakawan (Pusdatin, k=1)", lambda r: "KELAUTAN" in r["instansi"].upper() and "PUSAT DATA" in r["lokasi_formasi"].upper()),
        ("Kementan Pustakawan (PKH, k=1)", lambda r: "PERTANIAN" in r["instansi"].upper()),
    ]
    selected_rows: list[tuple[str, pd.Series]] = []
    for label, pred in candidates_spec:
        matches = [r for _, r in pust.iterrows() if pred(r)]
        if matches:
            selected_rows.append((label, matches[0]))

    # 1. Gravity allocation across 3 national demand pool scenarios x 2 carry-over regimes
    pool_scenarios = [2000, 4000, 6000]
    pi_levels = [0.15, 0.25]
    head_to_head: list[dict[str, Any]] = []
    for n_pool in pool_scenarios:
        alloc = gravity_allocate_pool(pust, n_pool).set_index("target_uuid")
        for label, row in selected_rows:
            uid = str(row["target_uuid"])
            par = params.loc[uid]
            n_alloc = int(round(float(alloc.loc[uid, "n_allocated"])))
            p_h = float(par["hadir_alpha"] / (par["hadir_alpha"] + par["hadir_beta"]))
            p_pg = float(par["pg_alpha"] / (par["pg_alpha"] + par["pg_beta"]))
            for pool_name in ("empirical_2023", "elite_veteran_400plus"):
                for pi in pi_levels:
                    res = simulate_mixture_cutoff(
                        n_total=n_alloc, kuota=int(row["kuota"]),
                        mu_fresh=float(par["mu"]), sigma_fresh=float(par["sigma"]),
                        p_hadir=p_h, p_pg_fresh=p_pg, pi_reuse=pi,
                        carryover_scores=co_pools[pool_name], fixed_score=args.fixed_score,
                        tau_year=args.tau, delta_year=args.delta_year, n_iterations=args.n_iterations, seed=args.seed,
                    )
                    head_to_head.append(
                        {
                            "label": label,
                            "kuota": int(row["kuota"]),
                            "attraction_tier": str(alloc.loc[uid, "attraction_tier"]),
                            "n_pool": n_pool,
                            "n_alloc": n_alloc,
                            "carryover_regime": pool_name,
                            "pi_reuse": pi,
                            "cutoff_p50": res.cutoff_p50,
                            "cutoff_p80": res.cutoff_p80,
                            "cutoff_p90": res.cutoff_p90,
                            "p_lolos": res.p_lolos_fixed,
                            "expected_m_reuse": res.expected_m_reuse,
                            "expected_m_fresh": res.expected_m_fresh,
                        }
                    )

    # 2. Break-even analysis specifically for ITB (k=2) across pi_reuse & carryover regimes
    itb_row = [r for lbl, r in selected_rows if lbl.startswith("ITB")][0]
    itb_par = params.loc[str(itb_row["target_uuid"])]
    itb_ph = float(itb_par["hadir_alpha"] / (itb_par["hadir_alpha"] + itb_par["hadir_beta"]))
    itb_ppg = float(itb_par["pg_alpha"] / (itb_par["pg_alpha"] + itb_par["pg_beta"]))
    breakeven: list[dict[str, Any]] = []
    for pool_name in ("empirical_2023", "elite_veteran_400plus"):
        for pi in (0.05, 0.15, 0.25, 0.35):
            n_90 = find_breakeven_n(
                kuota=2, mu_fresh=float(itb_par["mu"]), sigma_fresh=float(itb_par["sigma"]),
                p_hadir=itb_ph, p_pg_fresh=itb_ppg, pi_reuse=pi,
                carryover_scores=co_pools[pool_name], fixed_score=args.fixed_score,
                target_prob=0.90, tau_year=args.tau, delta_year=args.delta_year, n_max=600, n_iterations=2500, seed=args.seed,
            )
            n_80 = find_breakeven_n(
                kuota=2, mu_fresh=float(itb_par["mu"]), sigma_fresh=float(itb_par["sigma"]),
                p_hadir=itb_ph, p_pg_fresh=itb_ppg, pi_reuse=pi,
                carryover_scores=co_pools[pool_name], fixed_score=args.fixed_score,
                target_prob=0.80, tau_year=args.tau, delta_year=args.delta_year, n_max=600, n_iterations=2500, seed=args.seed,
            )
            n_70 = find_breakeven_n(
                kuota=2, mu_fresh=float(itb_par["mu"]), sigma_fresh=float(itb_par["sigma"]),
                p_hadir=itb_ph, p_pg_fresh=itb_ppg, pi_reuse=pi,
                carryover_scores=co_pools[pool_name], fixed_score=args.fixed_score,
                target_prob=0.70, tau_year=args.tau, delta_year=args.delta_year, n_max=600, n_iterations=2500, seed=args.seed,
            )
            breakeven.append(
                {
                    "carryover_regime": pool_name,
                    "pi_reuse": pi,
                    "n_max_for_90pct": n_90,
                    "n_max_for_80pct": n_80,
                    "n_max_for_70pct": n_70,
                }
            )

    payload = {
        "fixed_score": args.fixed_score,
        "tau_year": args.tau,
        "n_pustakawan_formations_2026": int(len(pust)),
        "total_pustakawan_kuota_2026": int(pust["kuota"].sum()),
        "carryover_pool_stats": {
            name: {
                "n": int(len(arr)),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "p90": float(np.percentile(arr, 90)),
                "frac_ge_fixed": float(np.mean(arr >= args.fixed_score)),
            }
            for name, arr in co_pools.items()
        },
        "itb_breakeven": breakeven,
        "head_to_head": head_to_head,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise decision markdown
    def _fmt_n(val: int | None) -> str:
        return ">600" if val is None else str(val)

    lines = [
        "# Stress Test — Supply Concentration & Carry-Over 2024 Mixture (ITB vs Alternatif)",
        "",
        f"- Skor tetap (carry-over 2024): **{args.fixed_score:.0f}** | `tau_year = {args.tau:.1f}`",
        f"- Supply nasional Pustakawan Exact S-1 Ilmu Perpustakaan 2026: **{len(pust)} formasi / {int(pust['kuota'].sum())} kursi**",
        "",
        "## 1. Break-Even ITB (k=2, Top 6 Lolos SKB): Batas Maksimum Pelamar (N)",
        "",
        "| Rezim Veteran Carry-Over | Proporsi Carry-Over (`pi_reuse`) | Max N untuk P ≥ 90% | Max N untuk P ≥ 80% | Max N untuk P ≥ 70% |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in breakeven:
        lines.append(
            f"| {row['carryover_regime']} | {row['pi_reuse']*100:.0f}% "
            f"| {_fmt_n(row['n_max_for_90pct'])} | {_fmt_n(row['n_max_for_80pct'])} | {_fmt_n(row['n_max_for_70pct'])} |"
        )
    lines += [
        "",
        "## 2. Head-to-Head Gravity Concentration (`pi_reuse = 25%`, High & Extreme Pool)",
        "",
        "| Kandidat | Pool Nasional | Estimasi N (Gravity) | Rezim Carry-Over | Cutoff P80 | Cutoff P90 | P(Lolos @440) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    h2h_df = pd.DataFrame(head_to_head)
    subset = h2h_df[(h2h_df["pi_reuse"] == 0.25) & (h2h_df["n_pool"].isin([4000, 6000]))]
    for row in subset.itertuples(index=False):
        lines.append(
            f"| {row.label} | {row.n_pool:,} | {row.n_alloc} | {row.carryover_regime} "
            f"| {row.cutoff_p80:.0f} | {row.cutoff_p90:.0f} | {row.p_lolos*100:.1f}% |"
        )
    lines.append("")
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"out_md": str(args.out_md), "out_json": str(args.out_json), "itb_breakeven": breakeven}, indent=2))


if __name__ == "__main__":
    main()
