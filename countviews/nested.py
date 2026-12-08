"""Zero-regret evaluation for nested alert sets and interval block counts.

Bit i of an alert or labeling mask corresponds to row i of the release.
The marginal flows are computed once and reused across risk budgets.
"""

from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class Release:
    """Rows carry (left block, right block, known label or None); quotas include disclosures."""

    rows: tuple[tuple[int, int, int | None], ...]
    left: tuple[tuple[int, int], ...]
    right: tuple[tuple[int, int], ...]
    positives: int


@dataclass(frozen=True)
class Arc:
    u: int
    v: int
    lo: int
    hi: int
    cost: int
    row: int | None = None


def marginal_flow(release, alerts, maximize):
    """Return a minimum- or maximum-TP physical flow for this policy."""
    nl, nr = len(release.left), len(release.right)
    source, sink = nl + nr, nl + nr + 1
    demands = [0] * (sink + 1)
    fixed = sum(1 << i for i, (_, _, label) in enumerate(release.rows) if label == 1)
    residual_total = release.positives - fixed.bit_count()
    demands[source], demands[sink] = -residual_total, residual_total
    arcs = []
    for side, intervals in enumerate((release.left, release.right)):
        for block, (lo, hi) in enumerate(intervals):
            labels = [row[2] for row in release.rows if row[side] == block]
            known = labels.count(1)
            ends = (source, block) if side == 0 else (nl + block, sink)
            arcs.append(
                Arc(*ends, max(0, lo - known), min(labels.count(None), hi - known), 0)
            )
    sign = -1 if maximize else 1
    for i, (left, right, label) in enumerate(release.rows):
        if label is None:
            arcs.append(Arc(left, nl + right, 0, 1, sign * ((alerts >> i) & 1), i))

    graph = nx.MultiDiGraph()
    for i, a in enumerate(arcs):
        if not 0 <= a.lo <= a.hi:
            raise ValueError("A residual quota conflicts with the disclosed labels")
        graph.add_edge(a.u, a.v, key=i, capacity=a.hi - a.lo, weight=a.cost)
        demands[a.u] += a.lo
        demands[a.v] -= a.lo
    graph.add_nodes_from((v, {"demand": d}) for v, d in enumerate(demands))
    _, selected = nx.network_simplex(graph)
    flow = [a.lo + selected[a.u][a.v][i] for i, a in enumerate(arcs)]
    return arcs, flow, fixed


def world_from_flow(arcs, flow, fixed):
    return fixed | sum(
        1 << a.row for a, x in zip(arcs, flow) if a.row is not None and x
    )


def shortest_returns(edges, n, source):
    """Exact integer distances and predecessors, once per distinct row head."""
    dist, pred = [None] * n, [None] * n
    dist[source] = 0
    for _ in range(n - 1):
        changed = False
        for edge in edges:
            u, v, cost, _, _ = edge
            if dist[u] is None:
                continue
            d = dist[u] + cost
            if dist[v] is None or d < dist[v]:
                dist[v], pred[v], changed = d, edge, True
        if not changed:
            break
    assert all(dist[u] is None or dist[v] <= dist[u] + c for u, v, c, _, _ in edges)
    return dist, pred


def forced_row_minima(arcs, base, fixed_positive_mask, alerts, requested):
    """Minimum attainable FP and a physical witness when each requested row is positive.

    Arcs with physical row IDs have unit capacity and cost minus the alert
    bit. Other arcs are the interval arcs. base is an integral minimum-FP
    flow. Rows omitted from arcs have publicly known labels. Return None
    for an unreachable row and (FP, physical label mask, used outer arc)
    for a reachable one. The final field audits the interval-quota tests.
    """
    n = 1 + max((max(a.u, a.v) for a in arcs), default=-1)
    row_arc = {a.row: j for j, a in enumerate(arcs) if a.row is not None}
    residual = []
    for j, (a, x) in enumerate(zip(arcs, base)):
        if x < a.hi:
            residual.append((a.u, a.v, a.cost, j, 1))
        if x > a.lo:
            residual.append((a.v, a.u, -a.cost, j, -1))
    world = world_from_flow(arcs, base, fixed_positive_mask)
    base_fp = (alerts & ~world).bit_count()
    paths, answers = {}, {}
    for i in requested:
        if world & (1 << i):
            answers[i] = base_fp, world, False
            continue
        if i not in row_arc:
            answers[i] = None  # Known negative.
            continue
        j = row_arc[i]
        a = arcs[j]
        if a.v not in paths:
            paths[a.v] = shortest_returns(residual, n, a.v)
        dist, pred = paths[a.v]
        if dist[a.u] is None:
            answers[i] = None
            continue
        changed = base.copy()
        changed[j] += 1
        v, outer = a.u, False
        while v != a.v:
            v, _, _, pos, direction = pred[v]
            changed[pos] += direction
            outer |= arcs[pos].row is None
        witness = world_from_flow(arcs, changed, fixed_positive_mask)
        price = base_fp + a.cost + dist[a.u]
        assert (alerts & ~witness).bit_count() == price and witness & (1 << i)
        answers[i] = price, witness, outer
    return answers


@dataclass(frozen=True)
class RowMinimum:
    """First threshold alerting on a row, and a labeling minimizing FP with that row positive."""

    policy: int
    false_positives: int
    positive_mask: int
    uses_outer_arc: bool


@dataclass
class ThresholdProfile:
    """Marginal TP ranges and row witnesses shared by every zero-regret risk budget."""

    masks: tuple[int, ...]
    tp_ranges: list[tuple[int, int]]
    row_minima: dict[int, RowMinimum]

    def evaluate(self, minimum_tp, fp_budget):
        """Return all certain policies and a rival witness for each refuted robust policy."""
        if minimum_tp < 0 or fp_budget < 0:
            raise ValueError("Risk counts must be nonnegative")
        qualified_rows = {
            row: witness
            for row, witness in self.row_minima.items()
            if witness.false_positives <= fp_budget
        }
        marked = sum(1 << row for row in qualified_rows)
        possible = False
        certain = []
        refutations = {}
        for policy, (alerts, (low, high)) in enumerate(
            zip(self.masks, self.tp_ranges, strict=True)
        ):
            gate = max(minimum_tp, alerts.bit_count() - fp_budget)
            possible |= high >= gate
            if low < gate:
                continue
            outside = marked & ~alerts
            if outside:
                row = (outside & -outside).bit_length() - 1
                refutations[policy] = qualified_rows[row]
            else:
                certain.append(policy)
        state = "Q" if certain else ("Pending" if possible else "I")
        return {"state": state, "certain": certain, "refutations": refutations}


def prepare_thresholds(release, alert_masks):
    """Precompute the profile for masks in increasing order of inclusion."""
    masks = tuple(alert_masks)
    previous = 0
    ranges = []
    row_minima = {}
    for policy, alerts in enumerate(masks):
        if alerts < 0 or alerts.bit_length() > len(release.rows) or previous & ~alerts:
            raise ValueError(
                "Alert masks must be nested and refer to rows in the release"
            )
        high_arcs, high_flow, fixed = marginal_flow(release, alerts, maximize=True)
        low_arcs, low_flow, _ = marginal_flow(release, alerts, maximize=False)
        low_world = world_from_flow(low_arcs, low_flow, fixed)
        high_world = world_from_flow(high_arcs, high_flow, fixed)
        ranges.append(
            ((alerts & low_world).bit_count(), (alerts & high_world).bit_count())
        )
        new_rows = [
            row for row in range(len(release.rows)) if (alerts ^ previous) & (1 << row)
        ]
        minima = forced_row_minima(high_arcs, high_flow, fixed, alerts, new_rows)
        for row, result in minima.items():
            if result is not None:
                row_minima[row] = RowMinimum(policy, *result)
        previous = alerts
    return ThresholdProfile(masks, ranges, row_minima)
