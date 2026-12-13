-- cpnsFormasi measurement schema (DuckDB)
-- Append-only: fakta tidak di-UPDATE. Koreksi = snapshot baru + supersedes_id.
-- Semua fakta membawa snapshot_id, captured_at, source_url, sha256_raw, method.

PRAGMA threads=4;

CREATE TABLE IF NOT EXISTS schema_version (
    version        VARCHAR PRIMARY KEY,
    applied_at     TIMESTAMPTZ NOT NULL DEFAULT current_timestamp
);

INSERT OR IGNORE INTO schema_version(version) VALUES ('1.0.0');

CREATE TABLE IF NOT EXISTS pipeline_run (
    run_id          VARCHAR PRIMARY KEY,
    started_at      TIMESTAMPTZ NOT NULL,
    finished_at     TIMESTAMPTZ,
    git_commit      VARCHAR,
    command         VARCHAR NOT NULL,
    inputs_hash     VARCHAR,
    note            VARCHAR
);

CREATE TABLE IF NOT EXISTS source (
    source_id       VARCHAR PRIMARY KEY,
    kind            VARCHAR NOT NULL CHECK (kind IN ('api','html','js','pdf','har','media','archive','manual')),
    publisher       VARCHAR NOT NULL,
    source_url      VARCHAR NOT NULL,
    trust_tier      SMALLINT NOT NULL CHECK (trust_tier BETWEEN 0 AND 3),
    public_status   VARCHAR NOT NULL CHECK (public_status IN ('public','session','restricted')),
    first_seen_at   TIMESTAMPTZ NOT NULL,
    notes           VARCHAR
);

CREATE TABLE IF NOT EXISTS snapshot (
    snapshot_id     VARCHAR PRIMARY KEY,
    source_id       VARCHAR NOT NULL REFERENCES source(source_id),
    captured_at     TIMESTAMPTZ NOT NULL,
    method          VARCHAR NOT NULL,
    source_url      VARCHAR NOT NULL,
    http_status     SMALLINT,
    content_type    VARCHAR,
    file_path       VARCHAR NOT NULL,
    byte_size       BIGINT NOT NULL CHECK (byte_size >= 0),
    sha256_raw      VARCHAR NOT NULL CHECK (regexp_matches(sha256_raw, '^[0-9a-f]{64}$')),
    parser_version  VARCHAR,
    status          VARCHAR NOT NULL DEFAULT 'ok' CHECK (status IN ('ok','quarantine','superseded')),
    supersedes_id   VARCHAR REFERENCES snapshot(snapshot_id),
    notes           VARCHAR,
    UNIQUE (source_url, sha256_raw)
);

CREATE TABLE IF NOT EXISTS formation_snapshot (
    snapshot_id     VARCHAR NOT NULL REFERENCES snapshot(snapshot_id),
    formation_id    VARCHAR NOT NULL,
    formation_key   VARCHAR NOT NULL,
    event_id        VARCHAR NOT NULL,
    instansi        VARCHAR NOT NULL,
    jenis_pengadaan VARCHAR,
    jenis_formasi   VARCHAR NOT NULL,
    jabatan_kode    VARCHAR NOT NULL,
    nama_jabatan    VARCHAR NOT NULL,
    group_pendidikan VARCHAR,
    nama_pendidikan VARCHAR NOT NULL DEFAULT '',
    lokasi_formasi   VARCHAR NOT NULL DEFAULT '',
    jumlah          INTEGER NOT NULL CHECK (jumlah >= 0),
    is_disabilitas  BOOLEAN,
    captured_at     TIMESTAMPTZ NOT NULL,
    source_url      VARCHAR NOT NULL,
    sha256_raw      VARCHAR NOT NULL,
    method          VARCHAR NOT NULL,
    parser_version  VARCHAR NOT NULL,
    PRIMARY KEY (snapshot_id, formation_id),
    UNIQUE (snapshot_id, formation_key)
);

CREATE INDEX IF NOT EXISTS idx_formation_instansi ON formation_snapshot(instansi);
CREATE INDEX IF NOT EXISTS idx_formation_event ON formation_snapshot(event_id);

CREATE TABLE IF NOT EXISTS official_aggregate (
    snapshot_id     VARCHAR NOT NULL REFERENCES snapshot(snapshot_id),
    as_of_wib       TIMESTAMPTZ NOT NULL,
    phase           VARCHAR NOT NULL CHECK (phase IN ('pendaftaran','seleksi_administrasi','skd','skb','final')),
    level           VARCHAR NOT NULL CHECK (level IN ('nasional','instansi','formasi')),
    instansi        VARCHAR NOT NULL DEFAULT '',
    formation_key   VARCHAR NOT NULL DEFAULT '',
    metric          VARCHAR NOT NULL CHECK (metric IN ('pemilih_formasi','submit','ms','hadir_skd')),
    value           INTEGER NOT NULL CHECK (value >= 0),
    source_url      VARCHAR NOT NULL,
    sha256_raw      VARCHAR NOT NULL,
    method          VARCHAR NOT NULL,
    captured_at     TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (snapshot_id, as_of_wib, level, instansi, formation_key, metric)
);

CREATE INDEX IF NOT EXISTS idx_aggregate_asof ON official_aggregate(as_of_wib, level);

CREATE TABLE IF NOT EXISTS participant_list (
    list_id         VARCHAR PRIMARY KEY,
    snapshot_id     VARCHAR NOT NULL REFERENCES snapshot(snapshot_id),
    instansi        VARCHAR NOT NULL,
    phase           VARCHAR NOT NULL CHECK (phase IN ('seleksi_administrasi','skd')),
    published_at    TIMESTAMPTZ,
    total_rows      INTEGER CHECK (total_rows >= 0),
    unique_rows     INTEGER CHECK (unique_rows >= 0),
    parser_version  VARCHAR NOT NULL,
    status          VARCHAR NOT NULL DEFAULT 'ok' CHECK (status IN ('ok','quarantine')),
    notes           VARCHAR
);

CREATE TABLE IF NOT EXISTS participant_row (
    list_id         VARCHAR NOT NULL REFERENCES participant_list(list_id),
    formation_key   VARCHAR NOT NULL,
    nomor_peserta   VARCHAR NOT NULL,
    status          VARCHAR CHECK (status IN ('MS','TMS','L','TL','HADIR','TIDAK_HADIR',NULL)),
    page            INTEGER,
    bbox_json       VARCHAR,
    PRIMARY KEY (list_id, nomor_peserta)
);

CREATE INDEX IF NOT EXISTS idx_participant_formation ON participant_row(formation_key);

CREATE TABLE IF NOT EXISTS estimate (
    run_id          VARCHAR NOT NULL REFERENCES pipeline_run(run_id),
    formation_key   VARCHAR NOT NULL,
    estimand        VARCHAR NOT NULL CHECK (estimand IN ('pemilih_formasi','submit','ms','hadir_skd')),
    as_of_wib       TIMESTAMPTZ NOT NULL,
    point           DOUBLE NOT NULL CHECK (point >= 0),
    ci_low          DOUBLE NOT NULL CHECK (ci_low >= 0),
    ci_high         DOUBLE NOT NULL CHECK (ci_high >= 0),
    method          VARCHAR NOT NULL CHECK (method IN ('direct','reconstructed','chapman','bounds','hierarchical','allocation')),
    inputs_hash     VARCHAR NOT NULL,
    prior_version   VARCHAR,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT current_timestamp,
    CHECK (ci_low <= point AND point <= ci_high),
    PRIMARY KEY (run_id, formation_key, estimand, as_of_wib)
);

CREATE TABLE IF NOT EXISTS invariant_result (
    run_id          VARCHAR NOT NULL REFERENCES pipeline_run(run_id),
    test_id         VARCHAR NOT NULL,
    status          VARCHAR NOT NULL CHECK (status IN ('pass','fail','skip')),
    observed        VARCHAR,
    expected        VARCHAR,
    detail          VARCHAR,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (run_id, test_id)
);

CREATE TABLE IF NOT EXISTS ppid_request (
    request_id      VARCHAR PRIMARY KEY,
    target          VARCHAR NOT NULL,
    sent_at         TIMESTAMPTZ,
    channel         VARCHAR CHECK (channel IN ('online','email','pos','other')),
    estimand        VARCHAR NOT NULL,
    period_start    TIMESTAMPTZ NOT NULL,
    period_end      TIMESTAMPTZ NOT NULL,
    response_at     TIMESTAMPTZ,
    response_status VARCHAR CHECK (response_status IN ('granted','partial','denied','no_response','objection')),
    file_path       VARCHAR,
    notes           VARCHAR
);

CREATE TABLE IF NOT EXISTS decision (
    run_id          VARCHAR NOT NULL REFERENCES pipeline_run(run_id),
    rank_low        INTEGER NOT NULL,
    formation_key   VARCHAR NOT NULL,
    kuota           INTEGER NOT NULL CHECK (kuota > 0),
    n_point         DOUBLE NOT NULL,
    n_low           DOUBLE NOT NULL,
    n_high          DOUBLE NOT NULL,
    ratio_point     DOUBLE NOT NULL,
    ratio_low       DOUBLE NOT NULL,
    ratio_high      DOUBLE NOT NULL,
    method          VARCHAR NOT NULL,
    status          VARCHAR NOT NULL CHECK (status IN ('solid','estimated','serial','batal')),
    as_of_wib       TIMESTAMPTZ NOT NULL,
    kill_condition  VARCHAR,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT current_timestamp,
    PRIMARY KEY (run_id, formation_key)
);

CREATE OR REPLACE VIEW v_latest_formation AS
SELECT fs.*
FROM formation_snapshot fs
JOIN (
    SELECT event_id, max(captured_at) AS max_captured
    FROM formation_snapshot
    GROUP BY event_id
) latest
  ON latest.event_id = fs.event_id
 AND latest.max_captured = fs.captured_at;

CREATE OR REPLACE VIEW v_ratio_instance AS
SELECT
    a.as_of_wib,
    a.instansi,
    a.value AS pemilih_formasi,
    q.kuota,
    a.value::DOUBLE / NULLIF(q.kuota, 0) AS ratio
FROM official_aggregate a
JOIN (
    SELECT instansi, sum(jumlah) AS kuota
    FROM v_latest_formation
    GROUP BY instansi
) q USING (instansi)
WHERE a.level = 'instansi' AND a.metric = 'pemilih_formasi';
