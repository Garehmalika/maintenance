-- Schéma du copilote de maintenance.
-- Source des données : Microsoft Azure Predictive Maintenance (Kaggle), dates décalées.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE machines (
    machine_id  INTEGER PRIMARY KEY,
    model       TEXT    NOT NULL,          -- model1 .. model4
    age         INTEGER NOT NULL           -- années
);

CREATE TABLE telemetry (
    machine_id  INTEGER     NOT NULL REFERENCES machines (machine_id),
    ts          TIMESTAMPTZ NOT NULL,
    volt        DOUBLE PRECISION NOT NULL,
    rotate      DOUBLE PRECISION NOT NULL,
    pressure    DOUBLE PRECISION NOT NULL,
    vibration   DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (machine_id, ts)
);

CREATE TABLE errors (
    id          BIGSERIAL PRIMARY KEY,
    machine_id  INTEGER     NOT NULL REFERENCES machines (machine_id),
    ts          TIMESTAMPTZ NOT NULL,
    error_id    TEXT        NOT NULL       -- error1 .. error5
);
CREATE INDEX errors_machine_ts ON errors (machine_id, ts);

CREATE TABLE maintenance (
    id          BIGSERIAL PRIMARY KEY,
    machine_id  INTEGER     NOT NULL REFERENCES machines (machine_id),
    ts          TIMESTAMPTZ NOT NULL,
    component   TEXT        NOT NULL       -- comp1 .. comp4
);
CREATE INDEX maintenance_machine_ts ON maintenance (machine_id, ts);

CREATE TABLE failures (
    id          BIGSERIAL PRIMARY KEY,
    machine_id  INTEGER     NOT NULL REFERENCES machines (machine_id),
    ts          TIMESTAMPTZ NOT NULL,
    component   TEXT        NOT NULL       -- comp1 .. comp4
);
CREATE INDEX failures_machine_ts ON failures (machine_id, ts);

-- Documentation technique (fictive) découpée pour le RAG.
-- Dimension 768 : compatible avec text-embedding-005 (Vertex AI) et
-- les modèles Sentence-Transformers de taille "base". À ajuster si tu changes de modèle.
CREATE TABLE doc_chunks (
    id          BIGSERIAL PRIMARY KEY,
    doc_id      TEXT    NOT NULL,          -- identifiant de la fiche, cité dans les réponses
    title       TEXT    NOT NULL,
    section     TEXT,
    content     TEXT    NOT NULL,
    metadata    JSONB   NOT NULL DEFAULT '{}'::jsonb,   -- modèle de machine, composant, type de fiche
    embedding   vector(768),
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('french', content)) STORED
);
CREATE INDEX doc_chunks_tsv ON doc_chunks USING GIN (tsv);
CREATE INDEX doc_chunks_embedding ON doc_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE work_orders (
    id              BIGSERIAL PRIMARY KEY,
    machine_id      INTEGER     NOT NULL REFERENCES machines (machine_id),
    component       TEXT,
    priority        TEXT        NOT NULL CHECK (priority IN ('basse', 'moyenne', 'haute', 'critique')),
    actions         TEXT        NOT NULL,
    justification   TEXT        NOT NULL,
    status          TEXT        NOT NULL DEFAULT 'brouillon'
                                CHECK (status IN ('brouillon', 'valide', 'rejete')),
    validated_by    TEXT,
    validated_at    TIMESTAMPTZ,
    conversation_id TEXT,                  -- traçabilité : conversation d'origine
    trace_id        TEXT,                  -- traçabilité : trace Langfuse
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Un OT validé doit toujours avoir un validateur humain
    CONSTRAINT validated_needs_validator
        CHECK (status <> 'valide' OR (validated_by IS NOT NULL AND validated_at IS NOT NULL))
);
