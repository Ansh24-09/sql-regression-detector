#!/usr/bin/env bash
# Rebuild every number in the README from scratch (~5 minutes on a laptop).
# Needs a Postgres 16 you can create tables in: export SQLREGRESS_DSN=postgresql://user@host:5432/db
set -euo pipefail
mkdir -p data results models
rm -f data/plans.jsonl
sqlregress setup --sf 0.1
sqlregress collect --n 3000 --out data/plans.jsonl
sqlregress evaluate --data data/plans.jsonl --out results/eval.json
sqlregress train --data data/plans.jsonl --model models/model.pkl
sqlregress inject-eval --model models/model.pkl --out results/inject.json
