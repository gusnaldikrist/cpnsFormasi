# 04: Calibration Backtest Suite (LOFO & LOIO) & Cross-Year Shift Sensitivity

**What to build:** Deliver an executable backtesting and calibration verification command over the historical 2024 SKD corpus that rigorously tests both in-agency generalization (Leave-One-Formasi-Out, LOFO) and unseen-agency generalization (Leave-One-Instansi-Out, LOIO across the 6 agencies—directly mirroring `Tier B/C` 2026 targets). Evaluate empirical 80% and 90% prediction-interval coverage, CRPS, and Brier scores against naive baselines (global median and simple applicant-ratio baseline), compare truncated-normal vs truncated-skew-normal score families, run a cross-year shift sensitivity sweep ($\tau \in \{10, 15, 20\}$), and emit explicit invalidation flags whenever calibration drifts outside acceptable bounds.

**Blocked by:** 03: Hierarchical Empirical Bayes Shrinkage, Domain Features & Donor-Tier Uncertainty

**Status:** done (2026-12-13) — hasil: family normal terpilih; status kalibrasi **invalid** untuk LOIO (lihat report)

- [x] Running the backtest command executes strict out-of-sample LOFO (across competitive S-1 Umum formations with $M > 3k$) and LOIO (holding out each of the 6 agencies in turn) without data leakage from the held-out fold into shrinkage parameters or priors.
- [x] Output calibration report records empirical 80% PI coverage, 90% PI coverage, CRPS, and Brier scores (at thresholds 380, 400, 420, 440) for both LOFO and LOIO alongside naive baseline comparisons.
- [x] Distribution-family check compares candidate conditional score distributions (e.g., truncated normal vs truncated skew-normal) on out-of-sample CRPS and documents the selected default.
- [x] Sensitivity analysis evaluates how top-shortlist rankings and cutoff quantiles shift across $\tau \in \{10, 15, 20\}$ points and flags formations whose shortlist stability is sensitive to cross-year difficulty shifts.
- [x] Explicit invalidation status is computed automatically (flagging warning/invalid when LOIO 80% coverage falls outside tolerance bounds, e.g., `< 65%` or `> 95%`), verified by automated tests including a synthetic miscalibration test case.
