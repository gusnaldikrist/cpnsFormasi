from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.stress_test import gravity_allocate_pool, simulate_mixture_cutoff


def test_gravity_allocation_sums_to_pool_and_weights_java_magnet_higher() -> None:
    targets = pd.DataFrame(
        [
            {
                "target_uuid": "itb",
                "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
                "jabatan": "Pustakawan Ahli Pertama",
                "lokasi_formasi": "5374 | Institut Teknologi Bandung | UPT Perpustakaan",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "kuota": 2,
            },
            {
                "target_uuid": "timor",
                "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
                "jabatan": "Pustakawan Ahli Pertama",
                "lokasi_formasi": "2453 | Universitas Timor | UPA Perpustakaan",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "kuota": 2,
            },
            {
                "target_uuid": "garuda",
                "instansi": "Kementerian Pendidikan Tinggi, Sains, dan Teknologi",
                "jabatan": "Pustakawan Ahli Pertama",
                "lokasi_formasi": "185 | SMA Unggul Garuda Manokwari",
                "nama_pendidikan": "S-1 ILMU PERPUSTAKAAN",
                "kuota": 2,
            },
        ]
    )
    allocated = gravity_allocate_pool(targets, n_pool=1000).set_index("target_uuid")
    assert allocated["n_allocated"].sum() == pytest.approx(1000.0)
    assert allocated.loc["itb", "n_allocated"] > allocated.loc["timor", "n_allocated"] > allocated.loc["garuda", "n_allocated"]


def test_higher_carryover_fraction_raises_cutoff_and_reduces_pass_probability() -> None:
    carryover_elite = np.linspace(410.0, 465.0, 200)
    low_pi = simulate_mixture_cutoff(
        n_total=120, kuota=2, mu_fresh=365.0, sigma_fresh=28.0,
        p_hadir=0.91, p_pg_fresh=0.44, pi_reuse=0.05,
        carryover_scores=carryover_elite, fixed_score=440.0,
        tau_year=15.0, n_iterations=2000, seed=7,
    )
    high_pi = simulate_mixture_cutoff(
        n_total=120, kuota=2, mu_fresh=365.0, sigma_fresh=28.0,
        p_hadir=0.91, p_pg_fresh=0.44, pi_reuse=0.35,
        carryover_scores=carryover_elite, fixed_score=440.0,
        tau_year=15.0, n_iterations=2000, seed=7,
    )
    assert high_pi.cutoff_p80 > low_pi.cutoff_p80
    assert high_pi.p_lolos_fixed < low_pi.p_lolos_fixed
    assert high_pi.expected_m_reuse > low_pi.expected_m_reuse
