"""Tree-structured plan model: a bottom-up message-passing network over the plan tree.

Each node is encoded from its own estimates (operator, relation, rows, width,
cost, spill risk). A node's hidden state is computed from its encoding plus the
sum and max of its children's states, so the model learns *per-operator*
behaviour that composes into any plan shape. The root state predicts the
residual of log(runtime) over the calibrated Postgres cost, so an unfamiliar
plan falls back toward the optimizer's own estimate instead of a random leaf
of a tree ensemble.

Batches are evaluated level by level (deepest first), so a whole batch of
plans costs one small matmul per tree level instead of one per node.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch
from torch import nn

from .features import NODE_TYPES, self_cost, walk

warnings.filterwarnings("ignore", message="index_reduce\\(\\) is in beta")

RELATIONS = ["lineitem", "orders", "customer", "part", "partsupp", "supplier", "nation", "region"]
JOIN_TYPES = ["Inner", "Left", "Right", "Full", "Semi", "Anti"]
PARENT_REL = ["Outer", "Inner", "Subquery", "InitPlan", "Member"]


def _l(x: float) -> float:
    return math.log1p(max(float(x), 0.0))


def node_vector(node: dict, work_mem_kb: float) -> list[float]:
    t = node.get("Node Type", "")
    v = [1.0 if t == nt else 0.0 for nt in NODE_TYPES] + [0.0 if t in NODE_TYPES else 1.0]
    rel = node.get("Relation Name")
    v += [1.0 if rel == r else 0.0 for r in RELATIONS]
    jt = node.get("Join Type")
    v += [1.0 if jt == j else 0.0 for j in JOIN_TYPES]
    pr = node.get("Parent Relationship")
    v += [1.0 if pr == p else 0.0 for p in PARENT_REL]
    rows = float(node.get("Plan Rows", 0))
    width = float(node.get("Plan Width", 0))
    est_kb = rows * width / 1024.0
    v += [
        _l(rows) / 10, _l(width) / 5, _l(self_cost(node)) / 10, _l(node.get("Total Cost", 0)) / 10,
        _l(node.get("Startup Cost", 0)) / 10, _l(est_kb / max(work_mem_kb, 1)) / 5,
        1.0 if node.get("Index Cond") or node.get("Recheck Cond") else 0.0,
        1.0 if node.get("Filter") else 0.0,
        1.0 if node.get("Hash Cond") or node.get("Merge Cond") or node.get("Join Filter") else 0.0,
        _l(work_mem_kb) / 10,
    ]
    return v


NODE_DIM = len(node_vector({"Node Type": "Result"}, 4096))


def flatten(plans: list[dict], configs: list[dict]):
    """Flatten plans into node arrays: features, parent index, depth, plan id."""
    feats, parent, depth, plan_id = [], [], [], []
    for pid, (plan, cfg) in enumerate(zip(plans, configs)):
        wm = float((cfg or {}).get("work_mem_kb", 4096))
        index_of = {}
        for node, d, par in walk(plan):
            index_of[id(node)] = len(feats)
            feats.append(node_vector(node, wm))
            parent.append(index_of[id(par)] if par is not None else -1)
            depth.append(d)
            plan_id.append(pid)
    return (torch.tensor(feats, dtype=torch.float32), torch.tensor(parent), torch.tensor(depth),
            torch.tensor(plan_id))


class TreeNet(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.enc = nn.Sequential(nn.Linear(NODE_DIM, hidden), nn.ReLU())
        self.combine = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, feats, parent, depth, plan_id, n_plans):
        n = feats.shape[0]
        x = self.enc(feats)
        h = torch.zeros(n, self.hidden)
        child_sum = torch.zeros(n, self.hidden)
        child_max = torch.zeros(n, self.hidden)
        for d in range(int(depth.max()), -1, -1):
            idx = (depth == d).nonzero(as_tuple=True)[0]
            hd = self.combine(torch.cat([x[idx], child_sum[idx], child_max[idx]], dim=1))
            h = h.index_copy(0, idx, hd)
            par = parent[idx]
            has_par = par >= 0
            if has_par.any():
                p = par[has_par]
                child_sum = child_sum.index_add(0, p, hd[has_par])
                child_max = child_max.index_reduce(0, p, hd[has_par], "amax", include_self=True)
        root = (depth == 0).nonzero(as_tuple=True)[0]
        out = torch.zeros(n_plans)
        out = out.index_copy(0, plan_id[root], self.head(h[root]).squeeze(1))
        return out


class TreeRegressor:
    """Predicts log(ms) = baseline_log(cost) + TreeNet(plan)."""

    def __init__(self, hidden: int = 64, epochs: int = 60, lr: float = 2e-3, batch: int = 128, seed: int = 0):
        self.hidden, self.epochs, self.lr, self.batch, self.seed = hidden, epochs, lr, batch, seed

    def fit(self, plans, configs, log_y, base_log):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = TreeNet(self.hidden)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        target = torch.tensor(np.asarray(log_y) - np.asarray(base_log), dtype=torch.float32)
        n = len(plans)
        batches = [flatten([plans[i] for i in b], [configs[i] for i in b]) + (torch.as_tensor(b),)
                   for b in np.array_split(rng.permutation(n), max(1, n // self.batch))]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        self.net.train()
        for _ in range(self.epochs):
            for k in rng.permutation(len(batches)):
                f, p, d, pid, b = batches[k]
                pred = self.net(f, p, d, pid, len(b))
                loss = nn.functional.smooth_l1_loss(pred, target[b], beta=0.5)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        return self

    @torch.no_grad()
    def predict(self, plans, configs, base_log) -> np.ndarray:
        self.net.eval()
        out = []
        for i in range(0, len(plans), 512):
            f, p, d, pid = flatten(plans[i:i + 512], configs[i:i + 512])
            out.append(self.net(f, p, d, pid, len(plans[i:i + 512])).numpy())
        return np.concatenate(out) + np.asarray(base_log)
