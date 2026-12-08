"""Two exact margins, one rival gate, and a checkable alternating-cycle witness."""

import warnings
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import floor

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

from .modular import possible_over_small_primes


@dataclass
class Model:
    """Box bounds and constrained rows for the integer minimization of q minus p."""

    matrix: csr_matrix
    lower: np.ndarray
    upper: np.ndarray
    box_upper: np.ndarray
    objective: np.ndarray


@dataclass
class Pair:
    """Group interchangeable original rows by their two blocks and two alert bits."""

    keys: np.ndarray
    members: list
    capacities: np.ndarray
    left: np.ndarray
    right: np.ndarray
    margin_matrix: csr_matrix

    @classmethod
    def create(cls, keys, left, right):
        values, inv, cap = np.unique(
            keys, axis=0, return_inverse=True, return_counts=True
        )
        rows = len(left) + len(right)
        m = len(values)
        indices = np.arange(m)
        matrix = coo_matrix(
            (
                np.ones(2 * m, dtype=np.int64),
                (
                    np.r_[values[:, 0], len(left) + values[:, 1]],
                    np.r_[indices, indices],
                ),
            ),
            shape=(rows, m),
        ).tocsr()
        groups = [[] for _ in values]
        for i, group in enumerate(inv):
            groups[group].append(i)
        return cls(values, groups, cap, left, right, matrix)

    @property
    def p(self):
        return self.keys[:, 2]

    @property
    def q(self):
        return self.keys[:, 3]

    @property
    def gap(self):
        return self.p - self.q

    @property
    def quotas(self):
        return np.r_[self.left, self.right]

    def feasible(self, x, target=None):
        return (
            np.all(x >= 0)
            and np.all(x <= self.capacities)
            and np.array_equal(self.margin_matrix @ x, self.quotas)
            and (target is None or self.p @ x >= target)
        )

    def lift(self, x, target):
        """Choose a deterministic set of physical rows for the given integer counts."""
        if not self.feasible(x, target) or np.any(x != np.floor(x)):
            raise ValueError("A row witness requires feasible integral group counts")
        return sorted(
            i
            for group, count in zip(self.members, x, strict=True)
            for i in group[: int(count)]
        )

    def flow(self, weights):
        start, end = self.keys[:, 0], len(self.left) + self.keys[:, 1]
        return solve_flow(
            -self.left,
            self.right,
            start,
            end,
            self.capacities,
            weights,
            right_offset=len(self.left),
        )

    def lex_flow(self):
        K = int(self.left.sum())
        x = self.flow(-(K + 1) * self.gap - self.p)
        return int(self.gap @ x), int(self.p @ x), x

    def model(self, target):
        return Model(
            vstack([self.margin_matrix, csr_matrix(self.p[None, :])]).tocsr(),
            np.r_[self.quotas, target],
            np.r_[self.quotas, np.inf],
            self.capacities,
            -self.gap,
        )


def solve_flow(
    left_demands, right_demands, start, end, capacities, weights, right_offset
):
    graph = nx.MultiDiGraph()
    for i, count in enumerate(left_demands):
        graph.add_node(i, demand=int(count))
    for i, count in enumerate(right_demands):
        graph.add_node(i + right_offset, demand=int(count))
    for i, (u, v, c, w) in enumerate(zip(start, end, capacities, weights, strict=True)):
        graph.add_edge(int(u), int(v), key=i, capacity=int(c), weight=int(w))
    if not graph:
        return np.empty(0, dtype=np.int64)
    _, flows = nx.network_simplex(graph)
    return np.array(
        [
            flows[int(u)][int(v)][i]
            for i, (u, v) in enumerate(zip(start, end, strict=True))
        ],
        dtype=np.int64,
    )


def closure(keys, left, right):
    """Infer all forced physical labels using one feasible flow and residual SCCs."""
    dummy = np.zeros((len(keys), 2), dtype=np.int64)
    pair = Pair.create(np.c_[keys, dummy], left, right)
    z = pair.flow(np.zeros(len(pair.keys), dtype=np.int64))
    residual = nx.DiGraph()
    off = len(left)
    residual.add_nodes_from(range(off + len(right)))
    for (l, r, _, _), amount, cap in zip(pair.keys, z, pair.capacities, strict=True):
        if amount < cap:
            residual.add_edge(int(l), off + int(r))
        if amount > 0:
            residual.add_edge(off + int(r), int(l))
    components = {
        i: j
        for j, group in enumerate(nx.strongly_connected_components(residual))
        for i in group
    }
    fixed = np.full(len(keys), -1, dtype=np.int64)
    occupied = nx.Graph()
    for i, (l, r, _, _) in enumerate(pair.keys):
        if components[int(l)] == components[off + int(r)]:
            occupied.add_edge(int(l), off + int(r))
        else:
            assert z[i] in {0, pair.capacities[i]}
            fixed[pair.members[i]] = int(z[i] > 0)
    beta = (
        occupied.number_of_edges()
        - occupied.number_of_nodes()
        + nx.number_connected_components(occupied)
    )
    return fixed, beta


def marginal(keys, left, right, candidate):
    if not len(keys):
        return 0, 0
    pair = Pair.create(
        np.c_[keys, candidate, np.zeros(len(candidate), dtype=np.int64)], left, right
    )
    low = int(pair.p @ pair.flow(pair.p))
    high = int(pair.p @ pair.flow(-pair.p))
    return low, high


def lp(pair, target):
    """Solve the risk-gated LP and bound its residual advantage with rounded dual prices."""
    budget = csr_matrix(-pair.p[None, :])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        answer = linprog(
            -pair.gap,
            A_eq=pair.margin_matrix,
            b_eq=pair.quotas,
            A_ub=budget,
            b_ub=[-target],
            bounds=[(0, n) for n in pair.capacities],
            method="highs-ds",
            options={"threads": 1, "time_limit": 5.0},
        )
    if answer.status != 0:
        raise RuntimeError(f"Feasible-rival LP did not solve: {answer.message}")
    # A rational Lagrangian upper bound is valid even after dual rounding.
    scale = 1_000_000
    lam = round(max(0, -answer.ineqlin.marginals[0]) * scale)
    mu = np.rint(-answer.eqlin.marginals * scale).astype(np.int64)
    excess = scale * pair.gap + lam * pair.p - pair.margin_matrix.T @ mu
    upper = (
        int(pair.quotas @ mu)
        - target * lam
        + int(np.maximum(0, excess) @ pair.capacities)
    )
    return answer.x, Fraction(upper, scale)


def integer_lp_lift(pair, x, target):
    """Try both integral type decompositions of the same fractional point."""
    rounded = np.rint(x).astype(np.int64)
    if np.max(np.abs(x - rounded), initial=0) < 1e-7 and pair.feasible(rounded, target):
        return rounded
    for dimension in (0, 1):
        types, inv = np.unique(
            pair.keys[:, [dimension, 2]], axis=0, return_inverse=True
        )
        total = np.bincount(inv, weights=x, minlength=len(types))
        integral = np.rint(total).astype(np.int64)
        if np.max(np.abs(total - integral), initial=0) > 1e-7:
            continue
        margins = pair.right if dimension == 0 else pair.left
        start = inv
        end = len(types) + pair.keys[:, 1 - dimension]
        try:
            z = solve_flow(
                -integral, margins, start, end, pair.capacities, -pair.gap, len(types)
            )
        except nx.NetworkXUnfeasible:
            continue
        if pair.feasible(z, target):
            return z
    return None


def round_cycle(pair, x, target):
    """Recover the two neighboring integer points on one fractional cycle."""
    nearest = np.rint(x).astype(np.int64)
    ids = np.flatnonzero(np.abs(x - nearest) > 1e-7)
    if len(ids) == 0:
        return None
    off = len(pair.left)
    adjacency = defaultdict(list)
    endpoints = {}
    for i in ids.tolist():
        left, right = map(int, pair.keys[i, :2])
        right += off
        adjacency[left].append(i)
        adjacency[right].append(i)
        endpoints[i] = (left, right)
    if any(len(group) != 2 for group in adjacency.values()):
        return None
    pos = adjacency[next(iter(adjacency))][0]
    start = vertex = endpoints[pos][0]
    signs = np.zeros(len(nearest), dtype=np.int64)
    sign = 1
    while not signs[pos]:
        signs[pos] = sign
        a, b = endpoints[pos]
        vertex = b if vertex == a else a
        edges = adjacency[vertex]
        pos = edges[0] if edges[1] == pos else edges[1]
        sign = -sign
    if vertex != start or np.count_nonzero(signs) != len(ids):
        return None
    dp = int(pair.p @ signs)
    if dp < 0:
        dp, signs = -dp, -signs
    dq = int(pair.q @ signs)
    if dp < 2 or dq < dp:
        return None
    below = nearest.copy()
    below[signs > 0] = np.floor(x[signs > 0]).astype(np.int64)
    below[signs < 0] = np.ceil(x[signs < 0]).astype(np.int64)
    above = below + signs
    numerator = target - int(pair.p @ below)
    if (
        not (0 < numerator < dp)
        or not pair.feasible(below)
        or not pair.feasible(above, target)
    ):
        return None
    theta = Fraction(numerator, dp)
    if np.max(np.abs(x - (below + float(theta) * signs)), initial=0) > 1e-7:
        return None
    optimum = int(pair.gap @ below) + theta * (dp - dq)
    objective = int(pair.gap @ above)
    assert optimum - objective == (1 - theta) * (dq - dp)
    k = len(ids) // 2
    assert len(ids) == 2 * k and dq <= k
    return above, {
        "length": len(ids),
        "rival_step": dp,
        "incumbent_step": dq,
        "theta": str(theta),
        "lp_primal": str(optimum),
        "recovered_gap": objective,
        "loss": str(optimum - objective),
    }


def modular_rejection(pair, target, h, upper):
    """Rule out the entire integer gain range above the allowed residual regret."""
    model = pair.model(target)
    ranges = (
        [(v, v) for v in range(h + 1, upper + 1)]
        if upper - h <= 8
        else [(h + 1, upper)]
    )
    surviving = [possible_over_small_primes(model, bounds)[0] for bounds in ranges]
    return not any(surviving)


def integer_optimum(pair, target):
    model = pair.model(target)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        answer = milp(
            model.objective,
            integrality=np.ones(len(pair.keys), dtype=np.uint8),
            bounds=Bounds(0, pair.capacities),
            constraints=LinearConstraint(model.matrix, model.lower, model.upper),
            options={
                "threads": 1,
                "mip_rel_gap": 0.0,
                "mip_abs_gap": 0.0,
                "time_limit": 5.0,
            },
        )
    if answer.status != 0:
        raise RuntimeError(
            f"Feasible-rival grouped MILP did not solve: {answer.message}"
        )
    x = np.rint(answer.x).astype(np.int64)
    if not pair.feasible(x, target) or abs(answer.fun + int(pair.gap @ x)) >= 1e-6:
        raise ArithmeticError(
            "The integer solution disagrees with the released counts or objective"
        )
    return x


def grouped_decision(pair, target, h, upper, solutions, cycle=None):
    key = ("integer", target)
    new_solve = key not in solutions
    if new_solve:
        solutions[key] = integer_optimum(pair, target)
    x = solutions[key]
    score = int(pair.gap @ x)
    return {
        "step": "milp",
        "refutes": score > h,
        "gap": score,
        "upper": upper,
        "new_solve": new_solve,
        "cycle": None if cycle is None else cycle[1],
        "rows": pair.lift(x, target),
    }


def judge(pair, target, h, method, solutions):
    """Decide whether the rival exceeds the residual gap threshold."""
    if "flow" not in solutions:
        solutions["flow"] = pair.lex_flow()
    G, T, witness = solutions["flow"]
    if G <= h:
        return {"step": "flow", "refutes": False, "upper": G}
    if T >= target:
        return {
            "step": "flow",
            "refutes": True,
            "gap": G,
            "rows": pair.lift(witness, target),
        }
    if G == h + 1:
        return {"step": "flow", "refutes": False, "upper": h}
    if method == "flow-milp":
        return grouped_decision(pair, target, h, G, solutions)

    if ("lp", target) not in solutions:
        solutions["lp", target] = lp(pair, target)
    x, upper = solutions["lp", target]
    integer_upper = floor(upper)
    if integer_upper <= h:
        return {"step": "lp-bound", "refutes": False, "upper": integer_upper}
    if ("lift", target) not in solutions:
        solutions["lift", target] = integer_lp_lift(pair, x, target)
    lifted = solutions["lift", target]
    if lifted is not None and int(pair.gap @ lifted) > h:
        return {
            "step": "lp-lift",
            "refutes": True,
            "gap": int(pair.gap @ lifted),
            "rows": pair.lift(lifted, target),
            "upper": integer_upper,
        }

    cycle = None
    if method == "cycle":
        if ("cycle", target) not in solutions:
            solutions["cycle", target] = round_cycle(pair, x, target)
        cycle = solutions["cycle", target]
        if cycle is not None:
            z, audit = cycle
            gap = audit["recovered_gap"]
            assert gap <= integer_upper
            if gap > h:
                return {
                    "step": "cycle",
                    "refutes": True,
                    "gap": gap,
                    "upper": integer_upper,
                    "cycle": audit,
                    "floor_exact": gap == integer_upper,
                    "rows": pair.lift(z, target),
                }
    if modular_rejection(pair, target, h, integer_upper):
        return {
            "step": "modular",
            "refutes": False,
            "upper": integer_upper,
            "cycle": None if cycle is None else cycle[1],
        }
    return grouped_decision(pair, target, h, integer_upper, solutions, cycle)
