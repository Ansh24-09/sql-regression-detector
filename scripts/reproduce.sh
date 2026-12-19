#!/usr/bin/env bash
# Rebuild every number in the README from scratch (~35 minutes on a laptop).
# Needs a Postgres 16 you can create tables in: export SQLREGRESS_DSN=postgresql://user@host:5432/db
# Don't run anything CPU-heavy alongside it: the labels are wall-clock timings.
set -euo pipefail
mkdir -p data results/inject models
rm -f data/plans.jsonl data/gen.jsonl
sqlregress setup --sf 0.1
sqlregress collect --n 3000 --out data/plans.jsonl
sqlregress collect --n 4000 --source random --out data/gen.jsonl --seed 11 --timeout-ms 5000
python scripts/generalization.py data/plans.jsonl data/gen.jsonl results/generalization.json
sqlregress evaluate --data data/plans.jsonl --out results/eval.json
sqlregress train --data data/plans.jsonl data/gen.jsonl --model models/model.pkl
for i in 1 2 3; do sqlregress inject-eval --model models/model.pkl --out "results/inject/run$i.json"; done
