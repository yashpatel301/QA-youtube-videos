CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE videos (
  video_id     TEXT PRIMARY KEY,
  title        TEXT,
  channel      TEXT,
  language     TEXT,
  duration_s   INT,
  ingested_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE transcripts (
  video_id   TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
  language   TEXT,
  raw_json   JSONB,                -- [{text, start, duration}, ...]
  PRIMARY KEY (video_id, language)
);

CREATE TABLE chunks (
  chunk_id    BIGSERIAL PRIMARY KEY,
  video_id    TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
  language    TEXT,
  chunker     TEXT,                -- e.g. 'time60_o15'
  idx         INT,
  start_s     REAL,
  end_s       REAL,
  text        TEXT,
  tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED
);
CREATE INDEX ON chunks USING GIN (tsv);
CREATE INDEX ON chunks (video_id, chunker);

CREATE TABLE embeddings (
  chunk_id  BIGINT REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  model     TEXT,
  vec       VECTOR,                -- no fixed dim so multiple models can coexist; exact search is fine at this scale
  PRIMARY KEY (chunk_id, model)
);

CREATE TABLE summaries (
  video_id    TEXT REFERENCES videos(video_id) ON DELETE CASCADE,
  model       TEXT,
  bullets     JSONB,               -- [{start_s, text}, ...]
  created_at  TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (video_id, model)
);

CREATE TABLE requests (
  request_id      UUID PRIMARY KEY,
  created_at      TIMESTAMPTZ DEFAULT now(),
  video_id        TEXT,
  question        TEXT,
  question_lang   TEXT,
  video_lang      TEXT,
  config_version  TEXT,
  top_score       REAL,
  n_chunks        INT,
  retrieve_ms     INT,
  llm_ms          INT,
  total_ms        INT,
  tokens_in       INT,
  tokens_out      INT,
  cost_usd        NUMERIC(10,6),
  refused         BOOLEAN,
  answer          TEXT,
  cited_chunks    BIGINT[],
  feedback        SMALLINT,        -- 1 up, -1 down, NULL none
  judge_score     REAL,            -- filled for sampled / simulated requests
  is_simulated    BOOLEAN DEFAULT false
);
CREATE INDEX ON requests (created_at);

CREATE TABLE eval_runs (
  run_id      UUID PRIMARY KEY,
  created_at  TIMESTAMPTZ DEFAULT now(),
  config      TEXT,
  n_questions INT,
  notes       TEXT
);

CREATE TABLE eval_items (
  run_id          UUID REFERENCES eval_runs(run_id) ON DELETE CASCADE,
  question_id     TEXT,
  question_lang   TEXT,
  video_lang      TEXT,
  answerable      BOOLEAN,
  hit_at_5        BOOLEAN,
  reciprocal_rank REAL,
  timestamp_hit   BOOLEAN,
  refused         BOOLEAN,
  judge_correct   BOOLEAN,
  latency_ms      INT,
  cost_usd        NUMERIC(10,6),
  answer          TEXT,
  judge_reason    TEXT,
  PRIMARY KEY (run_id, question_id)
);

-- Views for Power BI
CREATE VIEW vw_requests_daily AS
SELECT date_trunc('day', created_at)::date AS day, config_version,
       count(*) AS questions,
       avg(CASE WHEN refused THEN 1 ELSE 0 END) AS refusal_rate,
       avg(judge_score) AS avg_judge_score,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms) AS p95_ms,
       sum(cost_usd) AS cost_usd,
       avg(CASE WHEN feedback = 1 THEN 1.0 WHEN feedback = -1 THEN 0.0 END) AS thumbs_up_rate
FROM requests GROUP BY 1, 2;

CREATE VIEW vw_lang_pair AS
SELECT question_lang, video_lang, config_version,
       count(*) AS questions, avg(judge_score) AS avg_judge_score
FROM requests GROUP BY 1, 2, 3;

CREATE VIEW vw_eval_summary AS
SELECT r.run_id, r.config, r.created_at,
       avg(i.hit_at_5::int) FILTER (WHERE i.answerable) AS recall_at_5,
       avg(i.reciprocal_rank) FILTER (WHERE i.answerable) AS mrr,
       avg(i.judge_correct::int) FILTER (WHERE i.answerable) AS answer_accuracy,
       avg((i.refused = NOT i.answerable)::int) AS refusal_accuracy,
       avg(i.latency_ms) AS avg_latency_ms
FROM eval_runs r JOIN eval_items i USING (run_id)
GROUP BY 1, 2, 3;
