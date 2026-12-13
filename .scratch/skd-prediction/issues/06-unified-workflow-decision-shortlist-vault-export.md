# 06: Unified Workflow, Conservative Decision Shortlist & Vault Export

**What to build:** Tie the entire SKD prediction lifecycle into clean, reproducible project commands (ingest, backtest, predict, and full end-to-end run) and generate a decision-ready Markdown shortlist report formatted for both GitHub Mobile and Obsidian (static Markdown tables, no Dataview dependency for core tables, consistent with `cpnsFormasi` ADR and CPNS vault conventions). Rank target formations conservatively using interval/scenario bounds, explicitly mark overlapping intervals as `serial`, display `evidence_tier`, eligibility breadth, calibration summary, and invalidation conditions, and provide a safe export step into the CPNS vault without altering raw benchmark or 2026 formasi source files.

**Blocked by:** 04: Calibration Backtest Suite (LOFO & LOIO) & Cross-Year Shift Sensitivity, 05: Personal Score Mode (S_me), Subtest PG Risk & Score-Gap Calculator

**Status:** done (2026-12-13)

- [x] Single reproducible orchestration commands run ingest, backtest, and 2026 prediction end-to-end and verify that no existing `cpns_measure` workflow or test is broken.
- [x] Decision shortlist report presents target 2026 formations ranked conservatively (using upper-bound/stress risk), explicitly flagging `serial` status whenever adjacent candidates have overlapping pass-probability/cutoff intervals (consistent with existing `cpnsFormasi` ADR).
- [x] Report includes key decision columns (`Instansi`, `Jabatan`, `Unit`, `Kuota`, `N_2026 Base–Stress`, `Cutoff P50/P80/P90`, `P(Lolos)` for grid and optional personal score, `Evidence Tier`, `Keterbukaan Jurusan`), a calibration summary pulled directly from the latest LOFO/LOIO backtest, and an explicit invalidation-conditions banner (including snapshot age $> 72$h check and PG-change warning).
- [x] Vault export writes a clean frontmatter-compliant Markdown summary with Obsidian wikilinks (no `file://` absolute paths) while leaving all raw Excel/CSV source files untouched.
- [x] Full end-to-end smoke test and complete repository test suite (`cpns_measure` + `cpns_skd`) pass green with deterministic output verification.
