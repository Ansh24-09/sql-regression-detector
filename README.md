# sql-regression-detector

**Catch slow SQL before it ships.** A CI gate for Postgres that compares every workload query's plan before and after a pull request, predicts the runtime of both plans with a model trained on `EXPLAIN ANALYZE` data, and comments on the PR when a query is likely to get slower.

```
PR adds migrations/003_drop_lineitem_pk.sql
        │
        ▼
┌───────────────────────────┐   base branch's migrations + TPC-H style data
│ Postgres 16 (CI service)  │◄─ sqlregress setup
└───────────────────────────┘
        │  for every query in queries/:
        │    base plan  = EXPLAIN (FORMAT JSON)
        │    head plan  = BEGIN; <PR migrations>; EXPLAIN ...; ROLLBACK   ← transactional DDL, nothing changes
        ▼
 featurize plan tree ──► gradient-boosted model ──► predicted ms (base, head)
 structural plan diff ─────────────────────────────► "lineitem: Index Scan → Seq Scan; +Hash Join"
        │
        ▼
 ratio ≥ 1.5× and Δ ≥ 5 ms  →  🔴 PR comment + failed check
```

## Why

A schema change that looks harmless (drop an "unused" index, change a setting, rewrite a predicate) can flip a query plan and take a hot path from 4 ms to 40 ms. Postgres's cost estimate often barely moves when this happens, because cost units are built on cardinality estimates that are wrong for skewed or correlated data. Here is the gate's real output for dropping `lineitem`'s primary key:

| query | predicted ms (base → head) | model Δ | Postgres cost Δ | measured ms (base → head) |
|---|---|---|---|---|
| `customer_order_lines` | 4.13 → 32.18 | **7.78×** | 1.11× | 3.99 → 35.92 |
| `shipping_priority` | 34.82 → 83.73 | **2.40×** | 1.09× | 41.28 → 69.61 |

Postgres's own cost says about +10%. The real slowdown is 9× and 1.7×.

Plans depend on the machine and on Postgres's sampled statistics, so this exact example doesn't reproduce everywhere. On an Apple M3, `customer_order_lines` kept its plan, and `shipping_priority` slowed 2.4× (7.6 → 18.1 ms) but the model predicted only 1.34×, below the flag threshold. That's a miss, and the injected-regression benchmark below is the more reliable measure.

## Where ML fits and where it doesn't

| Deterministic code | Learned model |
|---|---|
| Loading the base schema, applying PR migrations in a rolled-back transaction | Mapping a plan's *estimates* to *actual* runtime |
| Plan-tree parsing and structural diff (access paths, join order, operators) | Learning which plan shapes the optimizer misprices (e.g. nested loops over skewed keys, sorts that spill) |
| Flagging edited or deleted migrations, query errors | |
| The pass/fail threshold and PR comment | |

The model only sees what plain `EXPLAIN` gives you in CI: estimated rows, widths and costs per node, plus `work_mem`. It never sees actuals at prediction time.

## v0.2: generalizing to query shapes it has never seen

v0.1's weak spot was new query shapes: on held-out templates it barely beat Postgres's own estimate. Learning from 12 templates teaches the model those 12 shapes, not how operators cost. v0.2 fixes that with two changes:

1. **Many more query shapes in training.** [`querygen.py`](sqlregress/querygen.py) generates random join queries over the foreign-key graph (1–5 tables, random predicates, aggregates, top-k), the approach used by learned cost-model research such as MSCN and zero-shot cost models. 4,000 generated queries were collected with `EXPLAIN ANALYZE`, and none of them are hand-written templates.
2. **Models that compose per operator and fall back to the optimizer.**
   - *Residual-over-cost GBM:* predicts log(actual / calibrated Postgres estimate), so an unfamiliar plan defaults to the optimizer instead of an arbitrary tree leaf.
   - *Tree network* ([`treemodel.py`](sqlregress/treemodel.py)): a bottom-up message-passing network over plan nodes in PyTorch. Each node's state comes from its own estimates plus the sum and max of its children's states, evaluated level by level for whole batches. It is also residual over cost.
   - *Ensemble:* the mean of the two in log space. This is the default model (`models/model.pkl`).

### Held-out templates (q-error, lower is better)

Each of the 12 hand-written templates is predicted by a model that never saw it, trained on the other 11 plus the generated queries. Predictions are pooled across all 3,000 template runs. Source: [`results/generalization.json`](results/generalization.json), reproduced with `python scripts/generalization.py data/plans.jsonl data/gen.jsonl results/generalization.json`.

| predictor | median | p90 | p95 | p99 |
|---|---|---|---|---|
| Postgres cost, calibrated to ms | 1.60 | 5.14 | 7.40 | 26.79 |
| v0.1: GBM, 11 templates only | 1.57 | 4.27 | 8.47 | 15.17 |
| tree network, 11 templates only | 2.18 | 10.94 | 20.23 | 70.00 |
| GBM + generated queries | 1.31 | 3.45 | 5.02 | 12.70 |
| residual-over-cost GBM + generated queries | 1.29 | 2.72 | 4.07 | 12.47 |
| tree network + generated queries | 1.30 | 2.92 | 4.07 | 17.95 |
| **v0.2: ensemble (residual GBM + tree) + generated queries** | 1.26 | 2.44 | 3.26 | 15.04 |

**Zero-shot** (trained on generated queries only, no hand-written template at all):

| predictor | median | p90 | p95 | p99 |
|---|---|---|---|---|
| Postgres cost, calibrated to ms | 1.66 | 13.94 | 27.93 | 108.46 |
| residual-over-cost GBM | 1.34 | 2.68 | 3.90 | 15.26 |
| tree network | 1.29 | 2.81 | 3.80 | 7.08 |
| **v0.2 ensemble** | 1.28 | 2.38 | 3.22 | 10.32 |

What this shows:
- On unseen shapes the v0.2 ensemble cuts p90 error from 4.27 to 2.44 and p95 from 8.47 to 3.26, roughly half of Postgres's 5.14 and 7.40.
- Generated queries matter more than the architecture. The tree network trained on 11 templates alone is *worse* than v0.1 (p90 10.9), but with the generated queries it matches the residual GBM.
- The tail is still the weak spot. p99 is 15, so the worst 1% of predictions on unseen shapes are still off by more than 10×.

### Injected regressions with v0.2

The 14 scenarios × 10 queries benchmark was run 3 times. All models are scored on the same measured pairs, so the "real" count is identical within a run. Totals are pooled over the 3 runs (machine A). Per-run files are in [`results/inject/`](results/inject/).

| detector | caught | missed | false alarms | recall | precision |
|---|---|---|---|---|---|
| **v0.2 ensemble** | 37 | 6 | 11 | 86% | 77% |
| v0.1 GBM | 30 | 13 | 3 | 70% | 91% |
| Postgres cost ratio | 31 | 12 | 5 | 72% | 86% |
| flag any plan change | 43 | 0 | 65 | 100% | 40% |

v0.2 catches more regressions at the cost of more false alarms. Every one of its false alarms was a real slowdown that only just missed the benchmark's definition. All of them came from dropping `idx_orders_custkey`: either 300–500× slower but under the 5 ms absolute bar (0.01 → 4.4–5.0 ms), or 1.4–2.4× slower at 3–5 ms. Raise `--min-delta-ms` if your team only cares about bigger regressions.

## v0.1 results

The v0.1 benchmark (GBM trained on the 12 templates only) was run end to end on two machines with the same code and seed. Reproduce it with `scripts/reproduce.sh`.

| | Machine A | Machine B |
|---|---|---|
| Hardware | 4 vCPU Linux cloud container | Apple M3, 8 cores, 8 GB |
| Postgres / scikit-learn | 16.15 / 1.10.0 | 16.16 / 1.10.0 |
| Full rebuild time | ~3.5 min | 4 min 28 s |

Data is TPC-H shaped at scale factor 0.1 (600k `lineitem` rows), with a power-law skew on `o_custkey` and `l_shipdate` correlated with `o_orderdate`, the two classic causes of bad cardinality estimates. Training data is 3,000 `EXPLAIN ANALYZE` runs across 12 query templates, with random parameters, random dropped-index sets and 4 `work_mem` values.

### Runtime prediction (q-error, lower is better; 1.0 is perfect)

| split | predictor | median (A / B) | p90 (A / B) | p95 (A / B) | p99 (A / B) |
|---|---|---|---|---|---|
| random hold-out (750) | **model** | **1.08** / — | **1.33 / 1.28** | **1.49** / — | **2.02** / — |
| | Postgres cost, calibrated to ms | 1.59 / — | 4.78 / 7.06 | 8.12 / — | 22.42 / — |
| leave-one-template-out (3,000) | **model** | **1.57 / 1.54** | **4.27 / 6.46** | 8.47 / **10.25** | **15.17 / 21.92** |
| | Postgres cost, calibrated to ms | 1.60 / 1.87 | 5.14 / 7.76 | **7.40** / 12.40 | 26.79 / 28.64 |

(— means the value wasn't recorded on that machine.) The baseline gets the benefit of a per-machine log-linear fit from cost units to milliseconds, so the comparison is fair.

**Honest reading:** on query shapes the model has seen (the realistic CI case, since you train on your own workload), it is 3–5× more accurate at p90 than the optimizer's cost on both machines. On query shapes it has never seen, it is only modestly better, and on machine A it lost at p95. Tree models don't extrapolate, and that's the main thing to fix next (see the roadmap).

### Injected-regression benchmark

14 realistic "PRs" (drop each index, drop the PK, shrink `work_mem`, SSD `random_page_cost`, stats target 1, non-sargable rewrites, plus 3 benign changes) × the 10 workload queries = 122 pairs. Ground truth is measured with `EXPLAIN ANALYZE` on both sides: a regression is ≥1.5× slower and ≥5 ms. Because ground truth is timed on the machine running the benchmark, the number of real regressions differs between machines (14 on A, 18 on B).

| detector | A: caught / real | A: false alarms | B: caught / real | B: false alarms | recall (A / B) | precision (A / B) |
|---|---|---|---|---|---|---|
| **model (this project)** | **10 / 14** | 1 | **16 / 18** | 1 | **71% / 89%** | **91% / 94%** |
| Postgres cost ratio | 7 / 14 | 0 | 7 / 18 | — | 50% / 39% | 100% / — |
| flag any plan change | 14 / 14 | 22 | — | — | 100% / — | 39% / 50% |

On machine A, the misses were three cases where the model got the direction right but predicted an absolute increase under 5 ms (a 94× slowdown of a 0.03 ms query, twice, and a 3.7× slowdown under `work_mem = 64kB`, which is below the training range), plus one `random_page_cost` change, a setting that never varied in training.

Caveat: the benchmark queries come from the same templates the model was trained on, and dropped-index environments were part of training. That matches how you'd deploy it, but it isn't a test of generalization to unseen queries. The leave-one-template-out rows above are that test.

## Quick start

```bash
pip install -e ".[dev]"
export SQLREGRESS_DSN=postgresql://postgres@localhost:5432/tpch   # an empty database you own

sqlregress setup --sf 0.1                 # schema from migrations/ + data (~8 s)
sqlregress collect --n 3000               # template runs -> data/plans.jsonl (~3 min)
sqlregress collect --n 4000 --source random --out data/gen.jsonl --timeout-ms 5000   # generated queries (~9 min)
python scripts/generalization.py data/plans.jsonl data/gen.jsonl results/generalization.json   # held-out-template eval (~20 min)
sqlregress train                          # ensemble on both files -> models/model.pkl (~30 s)
sqlregress inject-eval                    # the regression benchmark

# the gate itself: compare two checkouts
sqlregress check --base ../repo-at-main --head . --verify --report report.md
```

`pytest` runs the unit tests with no database. Set `SQLREGRESS_DSN` to also run the end-to-end test.

## Repository layout

```
migrations/          schema the "application" ships; PRs add files here
queries/             the workload the gate protects, one query per file
sqlregress/
  datagen.py         TPC-H shaped data in pure SQL, with skew and correlation
  workload.py        12 parameterised templates + EXPLAIN ANALYZE collector
  querygen.py        random join-query generator over the foreign-key graph
  features.py        plan tree -> 87 features (per-operator counts/rows/cost, spill risk, nested-loop risk)
  treemodel.py       bottom-up tree network over plan nodes (PyTorch), residual over cost
  model.py           model kinds (gbm, residual, tree, ensemble), calibrated-cost baseline, q-error eval
  diff.py            deterministic structural plan diff
  gate.py            base vs head comparison, migration checks, markdown report
  inject.py          injected-regression benchmark
.github/workflows/
  plan-check.yml     the PR gate (Postgres service, comment on PR, fail on regression)
  ci.yml             tests
results/             generalization.json, inject/, eval.json behind the tables above
models/model.pkl     trained model (pickle: only load files you produced)
```

## Two-week plan

**Week 1 (done in this MVP):** data generator with skew and correlation, workload templates, `EXPLAIN ANALYZE` collector, featurizer, plan diff, transactional what-if gate.

**Week 2 (done in this MVP):** runtime model, q-error evaluation with an honest leave-one-template-out split, injected-regression benchmark, GitHub Action that comments on PRs.

**v0.2 (done):** random query generator, residual-over-cost GBM, tree network, ensemble, held-out-template and zero-shot evaluation.

**Next, in order of resume value:**
1. **Fix the tail.** p99 on unseen shapes is still above 10×. Look at the worst predictions per template, and add per-node `EXPLAIN ANALYZE` timings (`TIMING ON`) as auxiliary training targets.
2. **Join Order Benchmark (IMDB).** It's the standard benchmark for cardinality misestimates and makes the results comparable to published work.
3. **Uncertainty.** Quantile regression or an ensemble, so the gate says "likely 3–9× slower" and only blocks when the lower bound crosses the threshold.
4. **Weight by traffic.** Read `pg_stat_statements` from production to rank flagged queries by calls × Δms.
5. **Cardinality model.** Predict per-node actual rows rather than end-to-end time, which is how the research systems (MSCN, Bao) approach it.

## Resume bullets (numbers from this repo)

- Built a Postgres CI gate that predicts query-runtime regressions from `EXPLAIN` plans before deploy and comments plan diffs on PRs; evaluates migrations as what-if scenarios using transactional DDL (apply, `EXPLAIN`, roll back).
- Cut p90 runtime-prediction error on never-seen query shapes from 4.3× to 2.4× (Postgres's own estimate: 5.1×) with a PyTorch tree network over plan nodes ensembled with a residual-over-cost GBM, trained on 7,000 `EXPLAIN ANALYZE` runs including 4,000 randomly generated join queries.
- Caught 86% of injected regressions (dropped indexes, config changes, non-sargable rewrites) vs 72% for Postgres's cost ratio, over 3 benchmark runs; naive plan diffing reaches 100% recall at only 40% precision.
