# 01: End-to-End Tracer Bullet — Zero-PII SKD 2024 Ingest to Baseline Cutoff Simulator

**What to build:** Cut the first complete, runnable vertical slice from the existing 8-sheet SKD 2024 benchmark Excel workbooks through an idempotent, zero-PII DuckDB store and a deterministic baseline Monte Carlo *order-statistics* simulator to an executable CLI command that outputs cutoff quantiles (`P50`, `P75`, `P80`, `P90`) and pass probabilities across the default score grid (`380, 400, 420, 440, 460`) for S-1 Umum formations. This proves the full pipeline—Excel reading, PII stripping, schema validation, exact Beta order-statistic simulation (`Beta(M - 3k + 1, 3k)` with passing-grade floor 311 and ceiling 550), CSV output, and automated invariant tests—works end-to-end before layering statistical hierarchy.

**Blocked by:** None (can start immediately)

**Status:** done (2026-12-13)

- [x] Reading any standardized 8-sheet SKD benchmark workbook succeeds via the project environment (with Excel reader dependency declared) and adding another workbook with the same schema is picked up automatically on re-run without code changes.
- [x] All participant PII (`nama`, `no_peserta`) is dropped on read in memory and verified absent from every DuckDB table, output file, and log; ingestion is idempotent using source file content hashes.
- [x] Schema validation rejects malformed SKD inputs (invalid scores outside `[0, 550]`, missing required columns, negative quotas/counts) and records audit counts for `tahun_skd != 2024` carry-over rows and censored formations ($M \le 3k$).
- [x] Running the baseline CLI command produces deterministic (seeded) cutoff quantiles (`P50 <= P75 <= P80 <= P90`, bounded within `[311, 550]`) and grid pass probabilities (`[0, 1]`, monotonically non-decreasing in score) for S-1 Umum formations using the exact Beta quantile order-statistic formulation.
- [x] Automated tests verify zero-PII persistence, seed reproducibility, monotonicity ($k \uparrow \implies C_{\text{P50}} \downarrow$, $N \uparrow \implies C_{\text{P50}} \uparrow$, $s \uparrow \implies P(\text{lolos}) \uparrow$), censored-formation floor behavior ($M \le 3k \implies C = 311$), and all existing repository tests remain green.
