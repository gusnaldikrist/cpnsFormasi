PY := .venv/bin/python
DB := data/cpns.duckdb
EVENT := 01a1f6d0-b9de-7098-8ffc-ea929f5ad285
SPF_URL := https://api-rekrutmen.bkn.go.id/portal/api/spf/$(EVENT)
SKD_DB := data/skd/skd_hist.duckdb
SKD_RAW_DIR ?= $(HOME)/vault/01-Projects/CPNS/04-Formasi/Benchmark-SKD-2024/raw
SKD_TARGET_CSV ?= $(HOME)/vault/01-Projects/CPNS/04-Formasi/SSCASN-S1-Perpustakaan-2026.csv

.PHONY: venv init capture ingest parse official estimate project validate test reset demo skd-ingest skd-predict skd-predict-2026 skd-eda skd-backtest skd-shortlist skd

venv:
	python3 -m venv .venv
	.venv/bin/pip install -e .

init:
	$(PY) -m cpns_measure.init_db --db $(DB) --schema schema/schema.sql

capture:
	$(PY) -m cpns_measure.capture_public_formasi --event-id $(EVENT) --out data/raw/spf

ingest:
	RAW=$$(ls -t data/raw/spf/*spf_nasional.json | head -1); \
	$(PY) -m cpns_measure.ingest_public_formasi --raw "$$RAW" --db $(DB) \
	  --source-url "$(SPF_URL)" --captured-at "$$(TZ=Asia/Jakarta date -Iseconds)"

official:
	RAW=$$(ls -t data/raw/release/*bkn_infografik_17des2026_transcription.txt | head -1); \
	$(PY) -m cpns_measure.ingest_official_aggregate --db $(DB) --raw-html "$$RAW" \
	  --csv data/reference/official_instance_2026-12-17.csv \
	  --expected-rows 23 --total-pemilih 1967538 --total-submit 1121008

parse: ingest

estimate:
	$(PY) -m cpns_measure.estimate --db $(DB) --out data/estimates --top 30 --per-instansi 2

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

skd-eda:
	$(PY) -m cpns_skd.eda --db $(SKD_DB) --out data/skd/eda_audit.md

skd-backtest:
	$(PY) -m cpns_skd.backtest --db $(SKD_DB) --out-dir data/skd

skd-shortlist:
	$(PY) -m cpns_skd.shortlist --predictions data/skd/predictions_2026.csv --backtest-report data/skd/backtest_report.json --join-audit data/skd/join_coverage.json --projection-json data/estimates/projection.json --out data/skd/summary.md --export-vault

skd: skd-ingest skd-eda skd-backtest skd-predict-2026 skd-shortlist test

demo: reset init ingest official project estimate validate test
	@echo "demo selesai: data/estimates/decision_table.csv"
