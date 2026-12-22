from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cpns_skd.external_posterior import (
    SNIPER_CARRYOVER_RATE,
    SNIPER_WAVE_JAVA_PUSAT,
    SNIPER_WAVE_LUAR_JAWA,
    fit_gamma_poisson_prior_strength,
    gamma_poisson_final_interval,
    load_external_submit_sheet,
    sniper_wave_for_unit,
)


def test_gamma_poisson_posterior_preserves_hard_floor_and_total_conservation() -> None:
    observed = np.array([0.0, 3.0, 12.0, 73.0, 164.0, 179.0])
    prior = np.array([7.0, 15.0, 17.0, 33.0, 30.0, 74.0])
    prior = prior * (observed.sum() / prior.sum())

    remaining_ratio = 1.35
    point, low, high = gamma_poisson_final_interval(
        observed, prior, a0=0.45, remaining_ratio=remaining_ratio
    )
    assert np.all(low >= observed)
    assert np.all(low <= point)
    assert np.all(point <= high)
    assert float(point.sum()) == pytest.approx(float(observed.sum()) * (1.0 + remaining_ratio), rel=1e-9)
    # Zero-submit row still retains non-zero upper tail (not collapsed to 0).
    assert high[0] > 0.0
    # Busy row has much narrower relative uncertainty than sparse row.
    busy_rel_width = (high[-1] - low[-1]) / point[-1]
    sparse_rel_width = (high[1] - low[1]) / point[1]
    assert busy_rel_width < sparse_rel_width


def test_fit_gamma_poisson_prior_strength_recovers_positive_dispersion() -> None:
    rng = np.random.default_rng(42)
    mu0 = rng.uniform(5.0, 40.0, size=400)
    true_a0 = 1.2
    lam = rng.gamma(shape=true_a0, scale=mu0 / true_a0)
    y = rng.poisson(lam).astype(float)
    fitted = fit_gamma_poisson_prior_strength(y, mu0)
    assert 0.5 < fitted < 2.5


def test_sniper_wave_exempts_garuda_and_targets_low_submit_units() -> None:
    assert sniper_wave_for_unit(0, "185 | SMA Unggul Garuda Manokwari", "nt_maluku_papua") == (0.0, 0.15)
    assert sniper_wave_for_unit(3, "6409 | Politeknik Negeri Malang", "jawa_bali") == (
        SNIPER_WAVE_JAVA_PUSAT,
        SNIPER_CARRYOVER_RATE,
    )
    assert sniper_wave_for_unit(2, "2040 | Universitas Pattimura", "nt_maluku_papua") == (
        SNIPER_WAVE_LUAR_JAWA,
        SNIPER_CARRYOVER_RATE,
    )
    # Busy Java flagship gets elevated carry-over without artificial extra herding.
    assert sniper_wave_for_unit(73, "5374 | Institut Teknologi Bandung", "jawa_bali") == (
        0.0,
        SNIPER_CARRYOVER_RATE,
    )
    assert sniper_wave_for_unit(164, "4848 | Universitas Hasanuddin", "kalimantan_sulawesi") == (0.0, 0.15)


def test_load_external_submit_sheet_rejects_pii_columns(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.xlsx"
    frame = pd.DataFrame(
        {
            "jabatan": ["Pustakawan"],
            "lokasi_formasi": ["Unit A"],
            "jalur": ["UMUM"],
            "pelamar": [10],
            "kebutuhan": [1],
            "nama_peserta": ["Budi"],
        }
    )
    frame.to_excel(bad_path, sheet_name="data", index=False)
    with pytest.raises(ValueError, match="PII"):
        load_external_submit_sheet(bad_path)
