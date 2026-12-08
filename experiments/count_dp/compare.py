"""Shared flow, LP and modular screens; grouped MILP on the residual problem."""

import warnings
from collections import defaultdict
from fractions import Fraction
from math import floor

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

from countviews.flow import Model
from countviews.modular import possible_over_small_primes


def grouped_model(plan, gate):
    catalog, groups = plan.catalog, plan.groups
    quota_rows = [[] for _ in catalog.tree]
    side_rows = [[] for _ in catalog.extra_bounds]
    alerts = []
    for i, row in enumerate(groups.keys):
        node = row.node
        while node is not None:
            quota_rows[node].append(i)
            node = catalog.tree[node].parent
        for j, columns in enumerate(side_rows):
            if row.memberships & (1 << j):
                columns.append(i)
        if row.rival:
            alerts.append(i)
    rows = quota_rows + side_rows + [alerts]
    bounds = (
        [(q.lower, q.upper) for q in catalog.tree]
        + list(catalog.extra_bounds)
        + [(gate, np.inf)]
    )
    columns = [i for row in rows for i in row]
    row_ids = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
    matrix = coo_matrix(
        (np.ones(len(columns), dtype=np.int64), (row_ids, columns)),
        shape=(len(rows), len(groups.keys)),
    ).tocsr()
    lo, hi = zip(*bounds, strict=True)
    objective = np.array([r.incumbent - r.rival for r in groups.keys], dtype=np.int64)
    return Model(
        matrix, np.array(lo), np.array(hi), np.array(groups.capacities), objective
    )


def _tree_flow(plan, type_counts=None):
    """Use the relaxed quota tree for the bound, or fixed alert-type totals for a lift."""
    groups, catalog = plan.groups, plan.catalog
    tree = nx.MultiDiGraph()
    leaves = [None] * len(groups.keys)

    def arc(node, parent, lower, upper):
        tree.add_node(node, demand=lower)
        tree.nodes[parent]["demand"] -= lower
        tree.add_edge(node, parent, key="quota", capacity=upper - lower, weight=0)

    if type_counts is None:
        tree.add_node(plan.tree, demand=catalog.total)
        pending = [plan.tree]
        while pending:
            node = pending.pop()
            if node.group is not None:
                leaves[node.group] = node
            for child in node.children:
                arc(child, node, child.low, child.high)
            pending.extend(reversed(node.children))
        tree.add_node("source", demand=-catalog.total)
        sources = ["source"] * len(leaves)
        weights = [
            (catalog.total + 1) * (r.incumbent - r.rival) - r.rival for r in groups.keys
        ]
    else:
        # Each type fixes p and all side memberships. The original tree routes
        # those supplies while minimizing the incumbent's TP count.
        tree.add_node(0, demand=catalog.total)
        for i, q in enumerate(catalog.tree[1:], 1):
            arc(i, q.parent, q.lower, q.upper)
        for key, total in type_counts.items():
            tree.add_node(key, demand=-total)
        sources = [(r.memberships, r.rival) for r in groups.keys]
        leaves = [r.node for r in groups.keys]
        weights = [r.incumbent - r.rival for r in groups.keys]
    for i, (source, leaf, cost) in enumerate(
        zip(sources, leaves, weights, strict=True)
    ):
        tree.add_edge(source, leaf, key=i, capacity=groups.capacities[i], weight=cost)
    _, flow = nx.network_simplex(tree)
    return np.array(
        [flow[a][b][i] for i, (a, b) in enumerate(zip(sources, leaves, strict=True))]
    )


def _lp(model):
    equality = np.isfinite(model.upper) & (model.lower == model.upper)
    above = np.isfinite(model.lower) & ~equality
    below = np.isfinite(model.upper) & ~equality
    eq = model.matrix[equality]
    eq_bounds = model.lower[equality].astype(np.int64)
    leq = vstack((model.matrix[below], -model.matrix[above])).tocsr()
    leq_bounds = np.r_[model.upper[below], -model.lower[above]].astype(np.int64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        result = linprog(
            model.objective,
            A_eq=eq,
            b_eq=eq_bounds,
            A_ub=leq,
            b_ub=leq_bounds,
            bounds=list(zip(np.zeros_like(model.box_upper), model.box_upper)),
            method="highs",
            options={"threads": 1, "time_limit": 3.0},
        )
    if result.status:
        return None, None
    # Integer arithmetic evaluates the Lagrangian bound after rounding the dual.
    scale = 1_000_000
    lam = np.rint(np.maximum(0, -result.ineqlin.marginals) * scale).astype(np.int64)
    mu = np.rint(-result.eqlin.marginals * scale).astype(np.int64)
    excess = -model.objective * scale - eq.T @ mu - leq.T @ lam
    bound = (
        int(eq_bounds @ mu)
        + int(leq_bounds @ lam)
        + int(np.maximum(0, excess) @ model.box_upper)
    )
    return result.x, Fraction(bound, scale)


def _witness(plan, gate, x):
    if np.any(x < 0) or np.any(x > plan.groups.capacities):
        return None
    positives = [
        i
        for group, count in zip(plan.groups.members, x, strict=True)
        for i in group[: int(count)]
    ]
    try:
        gap = plan.catalog.score(positives, gate)
    except ValueError:
        return None
    return gap, positives


def _lift(plan, gate, x):
    rounded = np.rint(x).astype(np.int64)
    if np.max(np.abs(rounded - x), initial=0) < 1e-7:
        witness = _witness(plan, gate, rounded)
        if witness is not None:
            return witness
    amounts = defaultdict(float)
    for key, amount in zip(plan.groups.keys, x, strict=True):
        amounts[key.memberships, key.rival] += amount
    if any(abs(value - round(value)) > 1e-7 for value in amounts.values()):
        return None
    try:
        lifted = _tree_flow(plan, {key: round(value) for key, value in amounts.items()})
    except nx.NetworkXUnfeasible:
        return None
    return _witness(plan, gate, lifted)


def screen(instance, plan, model):
    """Run the common stages once before either fallback clock starts."""
    gate, h = instance.gate, instance.tolerance
    x = _tree_flow(plan)
    flow_gap = -int(model.objective @ x)
    flow_p = sum(
        int(count) * row.rival for row, count in zip(plan.groups.keys, x, strict=True)
    )
    witness = _witness(plan, gate, x)
    if witness is not None or (
        h is not None and (flow_gap <= h or (flow_gap == h + 1 and flow_p < gate))
    ):
        return {"stage": "flow", "upper": flow_gap}
    x, upper = _lp(model)
    if x is not None:
        witness = _lift(plan, gate, x)
        if witness is not None:
            gap, _ = witness
            if gap == floor(upper) or (h is not None and gap > h):
                return {"stage": "lp", "upper": float(upper)}
        if h is not None and upper < h + 1:
            return {"stage": "lp", "upper": float(upper)}
    maximum = flow_gap if upper is None else min(flow_gap, floor(upper))
    bands = [None]
    if h is not None:
        bands = (
            [(v, v) for v in range(h + 1, maximum + 1)]
            if maximum - h <= 8
            else [(h + 1, maximum)]
        )
    tests = [possible_over_small_primes(model, band) for band in bands]
    stage = "fallback" if any(survives for survives, _ in tests) else "modular"
    return {
        "stage": stage,
        "flow_upper": flow_gap,
        "lp_upper": None if upper is None else str(upper),
        "bands": bands,
        "modular": tests,
    }


def grouped_milp(plan, gate, model, seconds):
    options = {
        "threads": 1,
        "presolve": True,
        "mip_abs_gap": 0.0,
        "mip_rel_gap": 0.0,
        "time_limit": seconds,
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        result = milp(
            model.objective,
            integrality=np.ones(len(model.objective), dtype=np.uint8),
            bounds=Bounds(0, model.box_upper),
            constraints=LinearConstraint(model.matrix, model.lower, model.upper),
            options=options,
        )
    status = {0: "optimal", 1: "timeout", 2: "infeasible"}.get(result.status)
    if status is None:
        raise RuntimeError(result.message)
    gap = rows = None
    if result.x is not None:
        rounded = np.rint(result.x).astype(np.int64)
        witness = _witness(plan, gate, rounded)
        if np.max(abs(result.x - rounded), initial=0) > 1e-5 or witness is None:
            raise ValueError("MILP incumbent does not yield an integer labeling")
        gap, rows = witness
        if abs(gap + result.fun) > 1e-5:
            raise ValueError("MILP objective differs from its row witness")
    return {"status": status, "gap": gap, "rows": rows}
