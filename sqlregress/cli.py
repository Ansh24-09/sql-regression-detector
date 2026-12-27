"""Command-line entry point: `python -m sqlregress <command>`."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
from pathlib import Path

import psycopg

from . import comment, datagen, db, gate, inject, model, prepare, workload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sqlregress", description=__doc__)
    ap.add_argument("--dsn", default=db.DEFAULT_DSN)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="create schema from migrations and load TPC-H style data")
    s.add_argument("--migrations", default="migrations")
    s.add_argument("--sf", type=float, default=0.1)

    p = sub.add_parser("prepare", help="build the base database from your own migrations and seed file")
    p.add_argument("--migrations", type=Path, help="directory of the base branch's migrations")
    p.add_argument("--seed", type=Path, help="SQL file that loads representative data")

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
    g.add_argument("--migrations", default="migrations", help="migrations directory inside each checkout")
    g.add_argument("--queries", default="queries", help="directory of protected queries inside each checkout")
    g.add_argument("--model", default="models/model.pkl")
    g.add_argument("--ratio", type=float, default=1.5)
    g.add_argument("--min-delta-ms", type=float, default=5.0)
    g.add_argument("--verify", action="store_true", help="also measure with EXPLAIN ANALYZE")
    g.add_argument("--verify-timeout-ms", type=int, default=60_000, help="give up measuring a query after this long")
    g.add_argument("--report", help="write markdown report here")
    g.add_argument("--json", help="write JSON report here")
    g.add_argument("--fail-on-regression", action="store_true")

    i = sub.add_parser("inject-eval", help="injected-regression benchmark")
    i.add_argument("--model", default="models/model.pkl")
    i.add_argument("--queries", default="queries")
    i.add_argument("--compare", nargs="*", default=[], metavar="NAME=PATH",
                   help="extra models scored on the same measurements")
    i.add_argument("--out")

    k = sub.add_parser("comment", help="post a report on a pull request (token in GITHUB_TOKEN)")
    k.add_argument("--repo", required=True)
    k.add_argument("--pr", type=int, required=True)
    k.add_argument("--report", type=Path, required=True)
    k.add_argument("--key", default="", help="tells several checks on one pull request apart")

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

    if a.cmd == "comment":
        api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
        try:
            print(comment.upsert(api, a.repo, a.pr, os.environ["GITHUB_TOKEN"], a.report.read_text(), a.key))
        except urllib.error.URLError as e:
            print(f"could not comment on the pull request: {e}", file=sys.stderr)
            return 1
        return 0

    try:
        conn = db.connect(a.dsn)
    except psycopg.OperationalError as e:
        print(f"cannot connect to Postgres: {e}", file=sys.stderr)
        return 2
    if a.cmd == "prepare":
        try:
            print(json.dumps(prepare.prepare(conn, a.dsn, a.migrations, a.seed)))
        except prepare.PrepareError as e:
            print(e, file=sys.stderr)
            return 2
    elif a.cmd == "setup":
        print(json.dumps(datagen.setup(conn, a.migrations, sf=a.sf)))
    elif a.cmd == "collect":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(workload.collect(conn, a.out, a.n, seed=a.seed, source=a.source, timeout_ms=a.timeout_ms)))
    elif a.cmd == "check":
        m = model.RuntimeModel.load(a.model)
        try:
            rep = gate.run_gate(conn, m, Path(a.base), Path(a.head), a.ratio, a.min_delta_ms, a.verify,
                                a.migrations, a.queries, a.verify_timeout_ms)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            return 2
        md = gate.to_markdown(rep)
        print(md)
        if a.report:
            Path(a.report).write_text(md + "\n")
        if a.json:
            Path(a.json).write_text(json.dumps(rep, indent=2))
        if rep["error"]:
            return 2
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
