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

## Add it to your repository

You need your schema as `.sql` migrations and the queries you care about, one per file. There is nothing to sign up for, and it only ever touches a throwaway Postgres inside the CI job.

**1.** Put your important queries in `queries/`, with real values in place of parameters:

```sql
-- queries/order_history.sql
SELECT id, status, created_at FROM purchases
WHERE user_id = 1234 ORDER BY created_at DESC LIMIT 20;
```

**2.** Write a `seed.sql` that fills the tables with a realistic number of rows. `generate_series` is enough ([example](examples/shop/seed.sql)). Without data, every table is empty, Postgres scans everything, and the check can't tell you much.

**3.** Add `.github/workflows/sql-plan-check.yml`:

```yaml
name: sql-plan-check
on:
  pull_request:
    paths: ["migrations/**", "queries/**"]
permissions:
  contents: read
  pull-requests: write   # for the comment
jobs:
  plan-check:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:16
        env: { POSTGRES_PASSWORD: postgres }
        ports: ["5432:5432"]
        options: --health-cmd pg_isready --health-interval 5s --health-retries 10
    steps:
      - uses: actions/checkout@v7
      - uses: Ansh24-09/sql-regression-detector@main
        with:
          database-url: postgresql://postgres:postgres@localhost:5432/postgres
          migrations: migrations
          queries: queries
          seed: seed.sql
```

The next pull request that adds a migration or edits a query gets a comment like this one, from dropping an index in [`examples/shop`](examples/shop):

| query | status | predicted ms (base → head) | model Δ | PG cost Δ | measured ms (base → head) | plan change |
|---|---|---|---|---|---|---|
| `product_buyers` | 🔴 regression | 0.52 → 20.63 | 39.56× | 8.90× | 0.34 → 25.49 | `i`: Bitmap Heap Scan using purchase_items_product_id_idx → Seq Scan |

### Inputs

| input | default | |
|---|---|---|
| `database-url` | required | an empty, disposable Postgres database |
| `migrations` | `migrations` | directory of `.sql` migrations |
| `queries` | `queries` | directory of queries to protect |
| `seed` | | SQL file that loads representative data |
| `setup-command` | | builds the base database your own way, instead of `migrations` and `seed`; `DATABASE_URL` is set |
| `ratio`, `min-delta-ms` | `1.5`, `5` | flag a query when it gets this many times slower *and* this many ms slower |
| `verify` | `true` | also run each query on both sides and report measured times |
| `fail-on-regression` | `true` | set to `false` to only report |
| `comment` | `true` | post the report on the pull request |
| `base-ref` | the PR's base | what to compare against on other events, e.g. `HEAD~1` with `fetch-depth: 2` on checkout |
| `model` | the bundled model | your own model file |

Outputs: `regressions` (count, empty if the change couldn't be evaluated), `report` (markdown path), `json` (JSON path).

### Migration formats

Plain numbered files and the layouts of golang-migrate, dbmate, goose, sql-migrate, node-pg-migrate, Flyway, Prisma and Drizzle are recognised: files are applied in version order and "down" sections are ignored. If your migrations aren't SQL (Rails, Django, Alembic), use `setup-command` to build the base database, and export the change under review as a `.sql` file in `migrations`.

### Limits

- **The bundled model was trained on one TPC-H style schema.** On the example app, which it never saw, dropping each of the three secondary indexes and one primary key flagged 6 queries, and all 6 were at least 5× slower when measured. That is a small test, so read the measured column, and start with `fail-on-regression: false` if you want to watch it first.
- Only predictions fail the job. A query that measures slower without being predicted slower is marked 🟡 and passes, because CI timings are noisy. That is also how a slowdown inside a function shows up, since `EXPLAIN` can't see into it.
- Results are only as good as the seed data. Real volumes and skew matter more than real values.
- A pull request's migrations run inside a transaction that is rolled back. `CONCURRENTLY` is dropped, and statements such as `VACUUM` that can't run in a transaction are skipped with a warning. A new enum value can't be used by a later migration in the same pull request.
- Pull requests from forks get a read-only token, so their report goes to the job summary instead of a comment.
- Linux runners only.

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

Each of the 12 hand-written templates is predicted by a model that never saw it, trained on the other 11 plus the generated queries. Predictions are pooled across all 3,000 template runs. Machine A is the Linux container; machine B is an Apple M3 (8 GB), each with its own freshly collected data. Machine A's file is [`results/generalization.json`](results/generalization.json); reproduce with `python scripts/generalization.py data/plans.jsonl data/gen.jsonl results/generalization.json`.

| predictor | median (A / B) | p90 (A / B) | p95 (A / B) | p99 (A / B) |
|---|---|---|---|---|
| Postgres cost, calibrated to ms | 1.60 / 1.89 | 5.14 / 7.49 | 7.40 / 11.98 | 26.79 / 28.88 |
| v0.1: GBM, 11 templates only | 1.57 / 1.45 | 4.27 / 4.01 | 8.47 / 7.41 | 15.17 / 27.77 |
| tree network, 11 templates only | 2.18 / 2.24 | 10.94 / 9.25 | 20.23 / 19.40 | 70.00 / 31.94 |
| GBM + generated queries | 1.31 / 1.32 | 3.45 / 2.75 | 5.02 / 3.50 | 12.70 / 9.58 |
| residual-over-cost GBM + generated queries | 1.29 / 1.29 | 2.72 / 2.19 | 4.07 / 3.05 | 12.47 / 12.12 |
| tree network + generated queries | 1.30 / 1.34 | 2.92 / 4.72 | 4.07 / 6.33 | 17.95 / 19.46 |
| **v0.2: ensemble (residual GBM + tree) + generated queries** | **1.26 / 1.30** | **2.44 / 2.78** | **3.26 / 3.75** | **15.04 / 15.72** |

**Zero-shot** (trained on generated queries only, no hand-written template at all):

| predictor | median (A / B) | p90 (A / B) | p95 (A / B) | p99 (A / B) |
|---|---|---|---|---|
| Postgres cost, calibrated to ms | 1.66 / 1.90 | 13.94 / 21.70 | 27.93 / 32.19 | 108.46 / 143.30 |
| residual-over-cost GBM | 1.34 / 1.33 | 2.68 / 2.54 | 3.90 / 4.29 | 15.26 / 11.48 |
| tree network | 1.29 / 1.41 | 2.81 / 2.68 | 3.80 / 3.15 | 7.08 / 6.31 |
| **v0.2 ensemble** | **1.28 / 1.38** | **2.38 / 2.16** | **3.22 / 2.78** | **10.32 / 8.32** |

What this shows:
- On unseen shapes the v0.2 ensemble cuts p90 error from 4.0–4.3 (v0.1) to 2.4–2.8, against 5.1–7.5 for Postgres, on both machines.
- No single model wins everywhere. The residual GBM alone was best on machine B's held-out templates (p90 2.19), while the tree network was unstable across machines (p90 2.92 vs 4.72). The ensemble is never the worst and is close to the best on both, which is why it's the default.
- Generated queries matter more than the architecture. The tree network trained on 11 templates alone is *worse* than v0.1 (p90 10.9), but with the generated queries it matches the residual GBM.
- The tail is still the weak spot. p99 is about 15 on both machines, so the worst 1% of predictions on unseen shapes are still off by more than 10×.

### Injected regressions with v0.2

The 14 scenarios × 10 queries benchmark was run 3 times on each machine. All models are scored on the same measured pairs, so the count of real regressions is identical within a run. Totals are pooled over the 3 runs. Machine A's per-run files are in [`results/inject/`](results/inject/).

| detector | A: caught / real | A: false alarms | B: caught / real | B: false alarms | recall (A / B) | precision (A / B) |
|---|---|---|---|---|---|---|
| **v0.2 ensemble** | **37 / 43** | 11 | **48 / 54** | 0 | **86% / 89%** | **77% / 100%** |
| v0.1 GBM | 30 / 43 | 3 | — | — | 70% / — | 91% / — |
| Postgres cost ratio | 31 / 43 | 5 | 36 / 54 | 0 | 72% / 67% | 86% / 100% |
| flag any plan change | 43 / 43 | 65 | 54 / 54 | 54 | 100% / 100% | 40% / 50% |

On machine B, all three runs gave identical results. On machine A, every v0.2 false alarm was a real slowdown that only just missed the benchmark's definition. All of them came from dropping `idx_orders_custkey`: either 300–500× slower but under the 5 ms absolute bar (0.01 → 4.4–5.0 ms), or 1.4–2.4× slower at 3–5 ms. Raise `--min-delta-ms` if your team only cares about bigger regressions.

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

## Develop or retrain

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
  migrations.py      finds, orders and splits migrations from common tools
  prepare.py         builds the base database from your migrations and seed
  comment.py         the pull request comment
  gate.py            base vs head comparison, migration checks, markdown report
  inject.py          injected-regression benchmark
action.yml           the GitHub Action (body in scripts/action.sh)
examples/shop/       a small app to try it on
.github/workflows/
  plan-check.yml     this repository using its own action
  ci.yml             tests, plus the action run end to end on examples/shop
results/             generalization.json, inject/, eval.json behind the tables above
models/model.pkl     trained model (pickle: only load files you produced)
```

## Roadmap

**Week 1 (done in this MVP):** data generator with skew and correlation, workload templates, `EXPLAIN ANALYZE` collector, featurizer, plan diff, transactional what-if gate.

**Week 2 (done in this MVP):** runtime model, q-error evaluation with an honest leave-one-template-out split, injected-regression benchmark, GitHub Action that comments on PRs.

**v0.2 (done):** random query generator, residual-over-cost GBM, tree network, ensemble, held-out-template and zero-shot evaluation.

**Next:**
1. **Fix the tail.** p99 on unseen shapes is still above 10×. Look at the worst predictions per template, and add per-node `EXPLAIN ANALYZE` timings (`TIMING ON`) as auxiliary training targets.
2. **Join Order Benchmark (IMDB).** It's the standard benchmark for cardinality misestimates and makes the results comparable to published work.
3. **Uncertainty.** Quantile regression or an ensemble, so the gate says "likely 3–9× slower" and only blocks when the lower bound crosses the threshold.
4. **Weight by traffic.** Read `pg_stat_statements` from production to rank flagged queries by calls × Δms.
5. **Cardinality model.** Predict per-node actual rows rather than end-to-end time, which is how the research systems (MSCN, Bao) approach it.

## License

[MIT](LICENSE)
