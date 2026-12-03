#!/bin/bash
# Rôles à droits minimaux. Les mots de passe viennent des variables d'environnement.
set -euo pipefail

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v reader_pw="$PLANT_READER_PASSWORD" \
     -v writer_pw="$GMAO_WRITER_PASSWORD" <<'EOSQL'
-- plant-data et knowledge : lecture seule, sans accès aux ordres de travail
CREATE ROLE plant_reader LOGIN PASSWORD :'reader_pw';
GRANT CONNECT ON DATABASE :"DBNAME" TO plant_reader;
GRANT USAGE ON SCHEMA public TO plant_reader;
GRANT SELECT ON machines, telemetry, errors, maintenance, failures, doc_chunks TO plant_reader;

-- gmao : lit les machines, écrit uniquement dans work_orders, ne supprime rien
CREATE ROLE gmao_writer LOGIN PASSWORD :'writer_pw';
GRANT CONNECT ON DATABASE :"DBNAME" TO gmao_writer;
GRANT USAGE ON SCHEMA public TO gmao_writer;
GRANT SELECT ON machines TO gmao_writer;
GRANT SELECT, INSERT, UPDATE ON work_orders TO gmao_writer;
GRANT USAGE ON SEQUENCE work_orders_id_seq TO gmao_writer;
EOSQL
