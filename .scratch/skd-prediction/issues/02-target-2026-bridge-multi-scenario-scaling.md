# 02: 2026 Exact S-1 Ilmu Perpustakaan Target Bridge & Multi-Scenario Applicant Scaling

**What to build:** Connect the 2026 CPNS target formation list—filtered by default to the 191 `UMUM` formations with `Exact S-1 Ilmu Perpustakaan = Ya` (while keeping the 39 serumpun formations flagged optionally outside the main ranking)—to `cpnsFormasi`'s per-formation applicant interval estimates and 21 Dec 2026 closing growth projections (`Base/Linear` and `Stress/High`), plus an optional override mechanism for official final BKN applicant counts once registration closes. Produce an explicit join-coverage audit report and run end-to-end multi-scenario SKD cutoff predictions across every matched 2026 target formation.

**Blocked by:** 01: End-to-End Tracer Bullet — Zero-PII SKD 2024 Ingest to Baseline Cutoff Simulator

**Status:** done (2026-12-13)

- [x] The target loader filters cleanly to `UMUM` + `Exact S-1 Ilmu Perpustakaan = Ya` (191 formations across Arsiparis Ahli Pertama, Pustakawan Ahli Pertama, and Penelaah Teknis Kebijakan) with zero silent drops, and optionally tags the 39 serumpun formations separately when requested.
- [x] Every target formation is matched against `cpnsFormasi`'s applicant estimates via canonical formation identity; any unmatched or post-snapshot formations (such as agencies newly captured after the latest official aggregate snapshot, e.g., Kemendiktisaintek) are explicitly flagged in a machine-readable and human-readable join-coverage audit report rather than silently dropped or filled with fake zeros.
- [x] Applicant counts $N_{\text{new}}$ are scaled to the 21 Dec 2026 closing projection under both `Base/Linear` and `Stress/High` scenarios while preserving interval uncertainty (`ci_low`–`ci_high`) as simulation inputs to Monte Carlo.
- [x] Supplying an optional final-applicant override file replaces projected intervals for the overridden formations (marking scenario as `FinalBKN`) without modifying code.
- [x] End-to-end execution produces multi-scenario cutoff quantiles and grid pass probabilities for all matched 2026 targets, with automated tests verifying join accounting (`matched + explicitly_flagged == total_targets`), scenario ordering (`Stress` cutoff $\ge$ `Base` cutoff in expectation), and override precedence.
