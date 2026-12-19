"""Deterministic structural diff of two plan trees."""
from __future__ import annotations

from collections import Counter

from .features import walk


def access_paths(plan: dict) -> dict[str, str]:
    """relation alias -> how it is read, e.g. 'Index Scan using idx_orders_custkey'."""
    out: dict[str, str] = {}
    for node, _, _ in walk(plan):
        rel = node.get("Alias") or node.get("Relation Name")
        if node.get("Node Type") == "Bitmap Heap Scan":
            idx = [n.get("Index Name") for n, _, _ in walk(node) if n.get("Index Name")]
            out[rel] = f"Bitmap Heap Scan using {', '.join(idx)}"
        elif rel and "Scan" in node.get("Node Type", "") and rel not in out:
            idx = node.get("Index Name")
            out[rel] = node["Node Type"] + (f" using {idx}" if idx else "")
    return out


def join_order(plan: dict) -> list[str]:
    return [n.get("Alias") or n["Relation Name"] for n, _, _ in walk(plan)
            if n.get("Relation Name") and "Scan" in n.get("Node Type", "")]


def shape(plan: dict) -> list[str]:
    return [f"{'  ' * d}{n['Node Type']}" for n, d, _ in walk(plan)]


def diff_plans(base: dict, head: dict) -> dict:
    a, b = access_paths(base), access_paths(head)
    access = {rel: {"base": a.get(rel), "head": b.get(rel)}
              for rel in sorted(set(a) | set(b)) if a.get(rel) != b.get(rel)}
    ca = Counter(n["Node Type"] for n, _, _ in walk(base))
    cb = Counter(n["Node Type"] for n, _, _ in walk(head))
    return {
        "changed": shape(base) != shape(head) or bool(access) or join_order(base) != join_order(head),
        "access_path_changes": access,
        "join_order": None if join_order(base) == join_order(head)
        else {"base": join_order(base), "head": join_order(head)},
        "operators_added": dict(cb - ca),
        "operators_removed": dict(ca - cb),
    }


def describe(d: dict) -> str:
    if not d["changed"]:
        return "plan unchanged"
    parts = [f"`{rel}`: {c['base']} → {c['head']}" for rel, c in d["access_path_changes"].items()]
    if d["join_order"]:
        parts.append("join order " + " ⋈ ".join(d["join_order"]["base"]) + " → " + " ⋈ ".join(d["join_order"]["head"]))
    if d["operators_added"]:
        parts.append("+" + ", +".join(f"{k}×{v}" for k, v in d["operators_added"].items()))
    if d["operators_removed"]:
        parts.append("-" + ", -".join(f"{k}×{v}" for k, v in d["operators_removed"].items()))
    return "; ".join(parts) or "plan shape changed"
