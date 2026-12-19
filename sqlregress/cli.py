"""Command-line entry point: `python -m sqlregress <command>`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import datagen, db, gate, inject, model, workload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sqlregress", description=__doc__)
    ap.add_argument("--dsn", default=db.DEFAULT_DSN)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="create schema from migrations and load TPC-H style data")
    s.add_argument("--migrations", default="migrations")
    s.add_argument("--sf", type=float, default=0.1)

    c = sub.add_parser("collect", help="run sampled queries with EXPLAIN ANALYZE, append JSONL")
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--out", default="data/plans.jsonl")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--source", choices=["templates", "random"], default="templates")
    c.add_argument("--timeout-ms", type=int, default=20000)

    t = sub.add_parser("train", help="train the runtime model")
    t.add_argument("--data", nargs="+", default=["data/plans.jsonl", "data/gen.jsonl"])
    t.add_argument("--kind", choices=list(model.KINDS), default="ensemble")
    t.add_argument("--model", default="models/model.pkl")

    e = sub.add_parser("evaluate", help="hold-out q-error: model vs Postgres cost")
    e.add_argument("--data", default="data/plans.jsonl")
    e.add_argument("--split", choices=["random", "template", "both"], default="both")
    e.add_argument("--out")

    g = sub.add_parser("check", help="CI gate: compare base vs head checkout")
    g.add_argument("--base", required=True, help="checkout of the base branch")
    g.add_argument("--head", default=".", help="checkout of the PR head")
    g.add_argument("--model", default="models/model.pkl")
    g.add_argument("--ratio", type=float, default=1.5)
    g.add_argument("--min-delta-ms", type=float, default=5.0)
    g.add_argument("--verify", action="store_true", help="also measure with EXPLAIN ANALYZE")
    g.add_argument("--report", help="write markdown report here")
    g.add_argument("--json", help="write JSON report here")
    g.add_argument("--fail-on-regression", action="store_true")

    i = sub.add_parser("inject-eval", help="injected-regression benchmark")
    i.add_argument("--model", default="models/model.pkl")
    i.add_argument("--queries", default="queries")
    i.add_argument("--compare", nargs="*", default=[], metavar="NAME=PATH",
                   help="extra models scored on the same measurements")
    i.add_argument("--out")

    a = ap.parse_args(argv)

    if a.cmd == "evaluate":
        recs = list(workload.iter_records(a.data))
        splits = ["random", "template"] if a.split == "both" else [a.split]
        res = [model.evaluate(recs, split=sp) for sp in splits]
        _emit(res, a.out)
        return 0
    if a.cmd == "train":
        recs = [r for path in a.data for r in workload.iter_records(path)]
        Path(a.model).parent.mkdir(parents=True, exist_ok=True)
        model.train(recs, kind=a.kind).save(a.model)
        print(f"trained {a.kind} model on {len(recs)} plans -> {a.model}")
        return 0

    conn = db.connect(a.dsn)
    if a.cmd == "setup":
        print(json.dumps(datagen.setup(conn, a.migrations, sf=a.sf)))
    elif a.cmd == "collect":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(workload.collect(conn, a.out, a.n, seed=a.seed, source=a.source, timeout_ms=a.timeout_ms)))
    elif a.cmd == "check":
        m = model.RuntimeModel.load(a.model)
        rep = gate.run_gate(conn, m, Path(a.base), Path(a.head), a.ratio, a.min_delta_ms, a.verify)
        md = gate.to_markdown(rep)
        print(md)
        if a.report:
            Path(a.report).write_text(md + "\n")
        if a.json:
            Path(a.json).write_text(json.dumps(rep, indent=2))
        if a.fail_on_regression and rep["regressions"]:
            return 1
    elif a.cmd == "inject-eval":
        m = model.RuntimeModel.load(a.model)
        others = {kv.split("=", 1)[0]: model.RuntimeModel.load(kv.split("=", 1)[1]) for kv in a.compare}
        res = inject.run(conn, m, Path(a.queries), others=others)
        _emit(res["summary"], None)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


def _emit(obj, out):
    text = json.dumps(obj, indent=2)
    print(text)
    if out:
        Path(out).write_text(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
