from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cpns_skd.model_eb import PREDECESSOR_AGENCY, canonical_instansi
from cpns_skd.temporal import compute_paired_shifts


def test_historical_kemendikbud_alias_maps_to_predecessor() -> None:
    assert canonical_instansi("Kementerian Pendidikan dan Kebudayaan") == PREDECESSOR_AGENCY
    assert (
        canonical_instansi("Kementerian Pendidikan, Kebudayaan, Riset dan Teknologi")
        == PREDECESSOR_AGENCY
    )


def test_compute_paired_shifts_detects_exact_score_drift() -> None:
    rng = np.random.default_rng(10)
    rows = []
    for agency, shift in [("inst_a", 12.0), ("inst_b", 8.0)]:
        for periode, base in [(2021, 370.0), (2024, 370.0 + shift)]:
            scores = rng.normal(base, 20.0, size=200)
            for s in scores:
                rows.append(
                    {
                        "periode_seleksi": periode,
                        "agency": agency,
                        "jenjang_group": "S-1/D-IV",
                        "job_family": "pustakawan",
                        "hadir": True,
                        "is_pg": True,
                        "total": float(np.clip(s, 311, 550)),
                    }
                )
    panel = pd.DataFrame(rows)
    res = compute_paired_shifts(panel)
    assert len(res["agency_jenjang_pairs"]) == 2
    assert res["recommended"]["delta_year"] == pytest.approx(10.0, abs=3.0)
    assert res["recommended"]["tau_year"] >= 6.0
