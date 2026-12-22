PY := .venv/bin/python
DB := data/cpns.duckdb
EVENT := 01a1f6d0-b9de-7098-8ffc-ea929f5ad285
SPF_URL := https://api-rekrutmen.bkn.go.id/portal/api/spf/$(EVENT)
SKD_DB := data/skd/skd_hist.duckdb
SKD_RAW_DIR ?= $(HOME)/vault/01-Projects/CPNS/04-Formasi/Benchmark-SKD-2024/raw
SKD_TARGET_CSV ?= $(if $(wildcard $(HOME)/vault/01-Projects/CPNS/04-Formasi/SSCASN-S1-Perpustakaan-2026.csv),$(HOME)/vault/01-Projects/CPNS/04-Formasi/SSCASN-S1-Perpustakaan-2026.csv,data/reference/SSCASN-S1-Perpustakaan-2026.csv)

.PHONY: venv init capture ingest parse official estimate estimate-ext2026 project validate test reset demo calibrate-allocation calibrate-allocation-v4 audit-v4 skd-ingest skd-predict skd-predict-2026 skd-predict-2026-ext2026 skd-eda skd-cutoff skd-backtest skd-shortlist skd-temporal skd

venv:
	python3 -m venv .venv
	.venv/bin/pip install -e .

init:
	$(PY) -m cpns_measure.init_db --db $(DB) --schema schema/schema.sql

capture:
	$(PY) -m cpns_measure.capture_public_formasi --event-id $(EVENT) --out data/raw/spf

ingest:
	RAW=$$(ls -t data/raw/spf/*spf_$(EVENT).json data/raw/spf/*spf_nasional*.json 2>/dev/null | head -1); \
	$(PY) -m cpns_measure.ingest_public_formasi --raw "$$RAW" --db $(DB) \
	  --source-url "$(SPF_URL)" --captured-at "$$(TZ=Asia/Jakarta date -Iseconds)"

official:
	$(PY) -m cpns_measure.ingest_official_aggregate --db $(DB)

parse: ingest

estimate:
	$(PY) -m cpns_measure.estimate --db $(DB) --out data/estimates --top 30 --per-instansi 2

calibrate-allocation:
	$(PY) -m cpns_measure.calibrate_allocation --skd-db $(SKD_DB) --out docs/measurement/reference/allocation_3.0.0.json --out-external docs/measurement/reference/allocation_3.0.0_ext2026.json $(if $(wildcard data/external/kemendiktisaintek_submit_20261218.xlsx),--external-benchmark data/external/kemendiktisaintek_submit_20261218.xlsx --emit-external,) $(if $(wildcard data/external/kemenkum_submit_20261220.csv),--kemenkum-benchmark data/external/kemenkum_submit_20261220.csv,)

calibrate-allocation-v4:
	$(PY) -m cpns_measure.hurdle
	$(PY) -m cpns_measure.gbdt
	$(PY) -m cpns_measure.ext2026_v4
	$(PY) -m cpns_measure.audit_v4

audit-v4:
	$(PY) -m cpns_measure.audit_v4

project:
	$(PY) -m cpns_measure.project_growth --out data/estimates/projection.json

validate:
	$(PY) -m cpns_measure.validate --db $(DB)

test:
	$(PY) -m pytest -q

reset:
	rm -f $(DB)

skd-ingest:
	$(PY) -m cpns_skd.ingest --input-dir "$(SKD_RAW_DIR)" --db $(SKD_DB)

skd-predict:
	$(PY) -m cpns_skd.simulate --db $(SKD_DB) --out data/skd/baseline_predictions.csv

skd-predict-2026:
	$(PY) -m cpns_skd.targets --target-csv "$(SKD_TARGET_CSV)" --skd-db $(SKD_DB) --measure-db data/cpns.duckdb --estimates-csv data/estimates/estimates_all.csv --projection-json data/estimates/projection.json --out data/skd/predictions_2026.csv --audit-json data/skd/join_coverage.json --audit-md data/skd/join_coverage.md

estimate-ext2026:
	$(PY) -m cpns_measure.estimate --db $(DB) --out data/estimates_ext2026 --prior-track ext2026 --allow-experimental-dual-track --top 30 --per-instansi 2

skd-predict-2026-ext2026:
	$(PY) -m cpns_skd.targets --target-csv "$(SKD_TARGET_CSV)" --skd-db $(SKD_DB) --measure-db data/cpns.duckdb --estimates-csv data/estimates_ext2026/estimates_all.csv --allocation-track ext2026 --allow-experimental-dual-track --projection-json data/estimates/projection.json --out data/skd/predictions_2026_ext2026.csv --audit-json data/skd/join_coverage_ext2026.json --audit-md data/skd/join_coverage_ext2026.md

skd-eda:
	$(PY) -m cpns_skd.eda --db $(SKD_DB) --out data/skd/eda_audit.md

skd-cutoff:
	$(PY) -m cpns_skd.eda_cutoff --db $(SKD_DB) --family pustakawan --out-md data/skd/cutoff_2024_pustakawan.md --out-csv data/skd/cutoff_2024_pustakawan.csv
	$(PY) -m cpns_skd.eda_cutoff --db $(SKD_DB) --family sma --out-md data/skd/cutoff_2024_sma.md --out-csv data/skd/cutoff_2024_sma.csv

skd-backtest:
	$(PY) -m cpns_skd.backtest --db $(SKD_DB) --out-dir data/skd

skd-shortlist:
	$(PY) -m cpns_skd.shortlist --predictions data/skd/predictions_2026.csv --backtest-report data/skd/backtest_report.json --join-audit data/skd/join_coverage.json --projection-json data/estimates/projection.json --out data/skd/summary.md --export-vault

skd-temporal:
	$(PY) -m cpns_skd.temporal --db $(SKD_DB) --out-json data/skd/temporal_shift.json --out-md data/skd/temporal_shift.md

skd: skd-ingest skd-eda skd-backtest skd-predict-2026 skd-shortlist test

demo: reset init ingest official project estimate validate test
	@echo "demo selesai: data/estimates/decision_table.csv"
