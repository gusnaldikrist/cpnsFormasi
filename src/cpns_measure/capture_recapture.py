"""Chapman capture-recapture for two independent partial lists."""

from __future__ import annotations

import math


def chapman(n1: int, n2: int, overlap: int) -> dict[str, float]:
    """Chapman estimator with log-normal 95% interval.

    Assumes a closed population, equal catchability, and independent lists.
    `overlap` counts individuals present in both lists.
    """
    if min(n1, n2) < 0 or overlap < 0:
        raise ValueError("jumlah tidak boleh negatif")
    if overlap > min(n1, n2):
        raise ValueError("overlap melebihi salah satu daftar")

    estimate = ((n1 + 1) * (n2 + 1) / (overlap + 1)) - 1
    variance = ((n1 + 1) * (n2 + 1) * (n1 - overlap) * (n2 - overlap)) / (
        (overlap + 1) ** 2 * (overlap + 2)
    )
    if estimate <= 0:
        low = high = float(max(n1, n2))
    else:
        se = math.sqrt(math.log(1 + variance / estimate**2))
        low = max(float(max(n1, n2)), estimate * math.exp(-1.96 * se))
        high = estimate * math.exp(1.96 * se)
    return {"estimate": estimate, "variance": variance, "ci_low": low, "ci_high": high}
