"""Conditional advantage on a quota tree with crossing count views.

Rows are indexed in input order. A row belongs to its specified tree node and
all its ancestors. Bit j of its membership mask selects the j-th extra count.
An arbitrary interval catalog can use a tree containing only its exact root.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import inf
from time import perf_counter
from typing import NamedTuple

import networkx as nx


class Quota(NamedTuple):
    parent: int | None
    lower: int
    upper: int


class CountRow(NamedTuple):
    node: int
    rival: int
    incumbent: int
    memberships: int


@dataclass(frozen=True)
class CountCatalog:
    tree: tuple[Quota, ...]
    rows: tuple[CountRow, ...]
    extra_bounds: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if not self.tree or self.tree[0].parent is not None:
            raise ValueError("the first tree node must be the root")
        if self.tree[0].lower != self.tree[0].upper:
            raise ValueError("the root positive count must be exact")
        if not 0 <= self.total <= len(self.rows):
            raise ValueError("root quota outside the row count")
        for i, node in enumerate(self.tree[1:], 1):
            if node.parent is None or not 0 <= node.parent < i:
                raise ValueError("each nonroot node must follow its parent")
        for row in self.rows:
            if not 0 <= row.node < len(self.tree):
                raise ValueError("unknown tree node")
            if row.rival not in (0, 1) or row.incumbent not in (0, 1):
                raise ValueError("predictions must be binary")
            if row.memberships < 0 or row.memberships.bit_length() > len(
                self.extra_bounds
            ):
                raise ValueError("unknown count view")

    @property
    def total(self):
        return self.tree[0].lower

    def score(self, positives, gate=0):
        """Verify all original quotas and the rival's gate, then return p - q."""
        ids = tuple(positives)
        if len(ids) != self.total or len(ids) != len(set(ids)):
            raise ValueError("wrong number of distinct positive row IDs")
        totals = [0] * len(self.tree)
        extras = [0] * len(self.extra_bounds)
        rival = incumbent = 0
        for index in ids:
            if not 0 <= index < len(self.rows):
                raise ValueError("unknown positive row ID")
            row = self.rows[index]
            totals[row.node] += 1
            rival += row.rival
            incumbent += row.incumbent
            for view in _bits(row.memberships):
                extras[view] += 1
        for i in reversed(range(len(self.tree))):
            node = self.tree[i]
            if not node.lower <= totals[i] <= node.upper:
                raise ValueError("labeling violates a tree quota")
            if node.parent is not None:
                totals[node.parent] += totals[i]
        for count, (lower, upper) in zip(extras, self.extra_bounds, strict=True):
            if not lower <= count <= upper:
                raise ValueError("labeling violates an extra count")
        if rival < gate:
            raise ValueError("labeling does not admit the rival")
        return rival - incumbent


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class Groups(NamedTuple):
    keys: tuple[CountRow, ...]
    members: tuple[tuple[int, ...], ...]
    capacities: tuple[int, ...]


class View(NamedTuple):
    mask: int
    size: int
    lower: int
    upper: int

    def cheapest_form(self, ground, n, total):
        """Pick a side and label with minimum possible counter width."""
        complement = ground ^ self.mask
        lo, hi = self.lower, self.upper
        return min(
            (
                (hi, lo, self.mask, False),
                (total - lo, total - hi, complement, False),
                (self.size - lo, self.size - hi, self.mask, True),
                (
                    n - total - self.size + hi,
                    n - total - self.size + lo,
                    complement,
                    True,
                ),
            ),
            key=lambda form: form[0],
        )


def _group(catalog):
    buckets = defaultdict(list)
    for i, row in enumerate(catalog.rows):
        buckets[row].append(i)
    keys = tuple(sorted(buckets))
    members = tuple(tuple(buckets[key]) for key in keys)
    return Groups(keys, members, tuple(map(len, members)))


def _views(catalog, groups, ground):
    tree_masks = [0] * len(catalog.tree)
    extra_masks = [0] * len(catalog.extra_bounds)
    for i, row in enumerate(groups.keys):
        tree_masks[row.node] |= 1 << i
        for j in _bits(row.memberships):
            extra_masks[j] |= 1 << i
    for i in range(len(catalog.tree) - 1, 0, -1):
        tree_masks[catalog.tree[i].parent] |= tree_masks[i]
    entries = [
        (mask, q.lower, q.upper) for mask, q in zip(tree_masks[1:], catalog.tree[1:])
    ]
    base_count = len(entries)
    entries.extend(
        (mask, *bounds) for mask, bounds in zip(extra_masks, catalog.extra_bounds)
    )
    views, extras = [], set()
    n, total = len(catalog.rows), catalog.total
    for j, (mask, lo, hi) in enumerate(entries):
        size = sum(groups.capacities[i] for i in _bits(mask))
        lo, hi = max(lo, 0, total - n + size), min(hi, size, total)
        if lo > hi:
            raise ValueError("a quota is incompatible with the root total")
        if mask in (0, ground):
            continue
        if j >= base_count:
            extras.add(len(views))
        views.append(View(mask, size, lo, hi))
    return views, extras


def _crossing_graph(views, ground):
    graph = nx.Graph()
    for i, left in enumerate(views):
        a = left.mask
        for j in range(i + 1, len(views)):
            b = views[j].mask
            if (a & b) and (a & ~b) and (b & ~a) and ground != a | b:
                graph.add_edge(i, j)
    return graph


def _minimum_cover(graph, weights, initial):
    """Minimum weighted vertex cover of the crossing graph."""
    if not graph:
        return set()
    if nx.is_bipartite(graph):
        source, sink = -1, -2
        colors = nx.bipartite.color(graph)
        network = nx.DiGraph()
        network.add_nodes_from((source, sink))
        infinity = sum(weights[v] for v in graph) + 1
        for vertex in graph:
            if colors[vertex]:
                network.add_edge(source, vertex, capacity=weights[vertex])
            else:
                network.add_edge(vertex, sink, capacity=weights[vertex])
        for u, v in graph.edges:
            if not colors[u]:
                u, v = v, u
            network.add_edge(u, v, capacity=infinity)
        _, (left, right) = nx.minimum_cut(network, source, sink)
        return {
            v
            for v in graph
            if (colors[v] and v in right) or (not colors[v] and v in left)
        }

    neighbors = [0] * len(weights)
    for u, v in graph.edges:
        neighbors[u] |= 1 << v
        neighbors[v] |= 1 << u
    forced = {v for v in graph if weights[v] == 0}
    best = (initial & set(graph)) | forced
    if any(u not in best and v not in best for u, v in graph.edges):
        best = set(graph)
    bound = sum(weights[v] for v in best)

    def visit(active, cost, selected):
        nonlocal best, bound
        if cost >= bound:
            return
        candidates = [
            (v, neighbors[v] & active) for v in _bits(active) if neighbors[v] & active
        ]
        if not candidates:
            bound, best = cost, selected
            return
        # A vertex cover must pay for one endpoint of each edge of a matching.
        used, lower = 0, cost
        for v, adjacent in candidates:
            if used & (1 << v):
                continue
            available = adjacent & ~used
            if available:
                u = max(_bits(available), key=weights.__getitem__)
                used |= (1 << v) | (1 << u)
                lower += min(weights[v], weights[u])
                if lower >= bound:
                    return
        v, adjacent = max(candidates, key=lambda item: item[1].bit_count())
        neighbors_v = set(_bits(adjacent))
        choices = [
            (weights[v], 1 << v, {v}),
            (sum(weights[u] for u in neighbors_v), adjacent, neighbors_v),
        ]
        for price, remove, vertices in sorted(choices, key=lambda choice: choice[0]):
            visit(active & ~remove & ~(1 << v), cost + price, selected | vertices)

    visit(sum(1 << v for v in graph if v not in forced), 0, forced)
    return best


@dataclass(eq=False)
class Node:
    mask: int
    size: int
    low: int
    high: int
    group: int | None = None
    children: tuple = ()


def _balanced(nodes):
    if len(nodes) == 1:
        return nodes[0]
    middle = len(nodes) // 2
    left, right = _balanced(nodes[:middle]), _balanced(nodes[middle:])
    return Node(
        left.mask | right.mask,
        left.size + right.size,
        left.low + right.low,
        left.high + right.high,
        children=(left, right),
    )


def _binarize(nodes, supports):
    """Keep siblings linked by a deleted count together so its counter closes early."""
    leaders = list(range(len(nodes)))

    def root(i):
        while leaders[i] != i:
            leaders[i] = leaders[leaders[i]]
            i = leaders[i]
        return i

    for support in supports:
        linked = [i for i, node in enumerate(nodes) if node.mask & support]
        for i in linked[1:]:
            leaders[root(i)] = root(linked[0])
    components = defaultdict(list)
    for i, node in enumerate(nodes):
        components[root(i)].append(node)
    return _balanced([_balanced(component) for component in components.values()])


def _quota_tree(views, removed, ground, capacities, total, deleted):
    if not capacities:
        return Node(0, 0, 0, 0)
    retained = [view for j, view in enumerate(views) if j not in removed]
    laminar = all(
        not (a.mask & b.mask and a.mask & ~b.mask and b.mask & ~a.mask)
        for i, a in enumerate(retained)
        for b in retained[i + 1 :]
    )
    quotas = {ground: (total, total)}
    for view in retained:
        mask, lo, hi = view.mask, view.lower, view.upper
        if not laminar and mask & 1:
            mask, lo, hi = ground ^ mask, total - hi, total - lo
        old_lo, old_hi = quotas.get(mask, (lo, hi))
        quotas[mask] = max(lo, old_lo), min(hi, old_hi)
    order = sorted(quotas, key=lambda mask: (mask.bit_count(), mask))
    children = defaultdict(list)
    for i, capacity in enumerate(capacities):
        bit = 1 << i
        owner = next(mask for mask in order if mask & bit)
        children[owner].append(Node(bit, capacity, 0, capacity, group=i))
    supports = [form[2] for form in deleted]
    for i, mask in enumerate(order):
        members = sorted(
            children[mask], key=lambda node: (node.mask & -node.mask).bit_length()
        )
        node = _binarize(members, supports)
        lo, hi = quotas[mask]
        node.low, node.high = max(node.low, lo), min(node.high, hi)
        if mask == ground:
            return node
        parent = next(
            candidate for candidate in order[i + 1 :] if not mask & ~candidate
        )
        children[parent].append(node)
    raise AssertionError("missing quota root")


@dataclass(frozen=True)
class PreparedCatalog:
    catalog: CountCatalog
    groups: Groups
    tree: Node
    deleted: tuple
    kappa: int
    s: int


def prepare(catalog: CountCatalog) -> PreparedCatalog:
    """Group interchangeable rows and minimize count bits over crossing-graph covers."""
    groups = _group(catalog)
    ground = (1 << len(groups.keys)) - 1
    views, extra_ids = _views(catalog, groups, ground)
    forms = [v.cheapest_form(ground, len(catalog.rows), catalog.total) for v in views]
    weights = [form[0].bit_length() for form in forms]
    graph = _crossing_graph(views, ground)
    removed = _minimum_cover(graph, weights, extra_ids)
    deleted = tuple(forms[v] for v in sorted(removed))
    root = _quota_tree(
        views, removed, ground, groups.capacities, catalog.total, deleted
    )
    base_cover = _minimum_cover(graph, [1] * len(views), extra_ids)
    return PreparedCatalog(
        catalog,
        groups,
        root,
        deleted,
        len(base_cover),
        sum(weights[v] for v in removed),
    )


@dataclass(frozen=True)
class DPResult:
    status: str
    gap: int | None
    rows: tuple[int, ...] | None
    total_entries: int
    peak_entries: int
    join_attempts: int


class _CountDP:
    def __init__(self, plan, gate, seconds):
        self.plan = plan
        self.gate = max(0, gate)
        self.deadline = inf if seconds is None else perf_counter() + seconds
        self.tables = {}
        self.total_entries = self.peak_entries = self.join_attempts = 0
        self.partial_entries = 0

        # One packed key stores the local total, capped rival count and all
        # open side counts. Guard bits let a join detect overflows in parallel.
        self.total_mask = (1 << max(1, plan.tree.size.bit_length())) - 1
        self.gate_shift = self.total_mask.bit_length() + 1
        gate_width = max(1, self.gate.bit_length()) + 1
        self.gate_mask = (1 << gate_width) - 1
        offset = self.gate_shift + gate_width
        self.fields = []
        self.guards = self.payload = self.upper = 0
        for upper, lower, support, negative in plan.deleted:
            width = max(1, upper.bit_length())
            mask = (1 << (width + 1)) - 1
            guard = 1 << (offset + width)
            self.fields.append((offset, mask, lower, upper, support, negative))
            self.guards |= guard
            self.payload |= ((1 << width) - 1) << offset
            self.upper |= guard | (upper << offset)
            offset += width + 1

    def check_time(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError

    def closing_fields(self, node):
        return [
            field
            for field in self.fields
            if not (field[4] & ~node.mask)
            and all(field[4] & ~child.mask for child in node.children)
        ]

    @staticmethod
    def close(key, fields):
        for offset, mask, lower, upper, _, _ in fields:
            if not lower <= ((key >> offset) & mask) <= upper:
                return None
            key &= ~(mask << offset)
        return key

    def leaf(self, node, low, high, table):
        if node.group is None:  # Empty root.
            if low == 0:
                table[0] = (0, 0)
            return
        row = self.plan.groups.keys[node.group]
        fields = [field for field in self.fields if field[4] & node.mask]
        for _, _, _, upper, _, negative in fields:
            if negative:
                low = max(low, node.size - upper)
            else:
                high = min(high, upper)
        closing = self.closing_fields(node)
        for x in range(low, high + 1):
            if x % 2048 == 0:
                self.partial_entries = len(table)
                self.check_time()
            key = x | (min(self.gate, row.rival * x) << self.gate_shift)
            for offset, _, _, _, _, negative in fields:
                key |= (node.size - x if negative else x) << offset
            key = self.close(key, closing)
            if key is not None:
                table[key] = ((row.rival - row.incumbent) * x, x)

    def merge(self, node, low, high, output):
        left, right = (self.tables[child] for child in node.children)
        swapped = len(left) > len(right)
        if swapped:
            left, right = right, left
        closing = self.closing_fields(node)
        exact = [field for field in closing if field[2] == field[3]]
        # Retrieve only pairs whose closing exact counts add to their quota.
        index_mask = sum(field[1] << field[0] for field in exact)
        index_target = sum(field[2] << field[0] for field in exact)
        total_mask, gate = self.total_mask, self.gate
        shift, gate_mask = self.gate_shift, self.gate_mask
        guards, caps, payload = self.guards, self.upper, self.payload
        buckets = {}
        for key, (value, _) in right.items():
            bands = buckets.setdefault(key & index_mask, {})
            bands.setdefault(key & total_mask, []).append((key, value))
        by_subtotal = {key: sorted(bands.items()) for key, bands in buckets.items()}
        attempts = self.join_attempts
        for ka, (va, _) in left.items():
            subtotal = ka & total_mask
            complement = index_target - (ka & index_mask)
            for other_total, band in by_subtotal.get(complement, ()):
                if subtotal + other_total < low:
                    continue
                if subtotal + other_total > high:
                    break
                for kb, vb in band:
                    attempts += 1
                    if attempts % 2048 == 0:
                        self.join_attempts = attempts
                        self.partial_entries = len(output)
                        self.check_time()
                    key = ka + kb
                    if key & guards or ((caps - (key & payload)) & guards) != guards:
                        continue
                    if ((key >> shift) & gate_mask) > gate:
                        key = (key & ~(gate_mask << shift)) | (gate << shift)
                    if closing:
                        key = self.close(key, closing)
                        if key is None:
                            continue
                    value = va + vb
                    if key not in output or value > output[key][0]:
                        output[key] = (value, (kb, ka) if swapped else (ka, kb))
        self.join_attempts = attempts

    def visit(self, node, low, high):
        self.check_time()
        table = self.tables[node] = {}
        if node.children:
            a, b = node.children
            self.visit(a, max(a.low, low - b.high), min(a.high, high - b.low))
            self.visit(b, max(b.low, low - a.high), min(b.high, high - a.low))
            self.merge(node, low, high, table)
        else:
            self.leaf(node, low, high, table)
        self.total_entries += len(table)
        self.peak_entries = max(self.peak_entries, len(table))
        self.partial_entries = 0

    def backtrack(self, node, key, rows):
        _, pointer = self.tables[node][key]
        if node.group is not None:
            rows.extend(self.plan.groups.members[node.group][:pointer])
        elif node.children:
            for child, child_key in zip(node.children, pointer, strict=True):
                self.backtrack(child, child_key, rows)

    def run(self):
        root = self.plan.tree
        gap = positives = None
        try:
            self.visit(root, root.low, root.high)
            root_key = self.plan.catalog.total | (self.gate << self.gate_shift)
            if root_key in self.tables[root]:
                gap = self.tables[root][root_key][0]
                positives = []
                self.backtrack(root, root_key, positives)
                status = "optimal"
            else:
                status = "infeasible"
            self.check_time()
        except TimeoutError:
            status, gap, positives = "timeout", None, None
        return DPResult(
            status,
            gap,
            None if positives is None else tuple(positives),
            self.total_entries + self.partial_entries,
            max(self.peak_entries, self.partial_entries),
            self.join_attempts,
        )


def solve(
    plan: PreparedCatalog, gate: int, *, seconds: float | None = None
) -> DPResult:
    """Maximize the residual TP advantage subject to the rival's residual TP gate.

    Counts and scores refer to the unknown rows. Subtract known rival positives
    from its gate before calling and add the known advantage to the result.
    total_entries sums all subtree table sizes. peak_entries is the size of the
    largest one. A timed-out solve reports the work performed and no optimum.
    """
    if seconds is not None and seconds < 0:
        raise ValueError("time budget must be nonnegative")
    return _CountDP(plan, gate, seconds).run()
