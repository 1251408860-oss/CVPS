"""Exact primal, dual and row-level checks for the controlled eight-arc LP vertices."""

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .exact_matching import rank


def check_vertex(pair, target, approximation, screened_upper):
    """Certify a rational primal vertex and an independently solved dual."""
    size = len(pair.capacities)
    primal = [Fraction(float(v)).limit_denominator(size) for v in approximation]
    margins = pair.margin_matrix.toarray().astype(int).tolist()
    p, c, capacities = pair.p.tolist(), pair.gap.tolist(), pair.capacities.tolist()

    def dot(left, right):
        return sum(a * b for a, b in zip(left, right, strict=True))

    assert all(0 <= x <= u for x, u in zip(primal, capacities, strict=True))
    assert [dot(row, primal) for row in margins] == pair.quotas.tolist()
    assert dot(p, primal) == target
    objective = dot(c, primal)
    free = [
        j for j, (x, u) in enumerate(zip(primal, capacities, strict=True)) if 0 < x < u
    ]
    fractional = [j for j, x in enumerate(primal) if x.denominator != 1]
    # Interior integral coordinates are free columns too. Boxes fix every other column.
    degrees = [[row[j] for j in free] for row in margins]
    margin_rank = rank(degrees)
    active_rank = rank(degrees + [[p[j] for j in free]])
    assert margin_rank + 1 == active_rank == len(free)
    assert len(fractional) == 8

    # Minimize b.mu - target*lambda + cap.s, subject to
    # A^T mu - p*lambda + s >= c, lambda >= 0, s >= 0. Round the
    # unrestricted block prices and the gate price, then derive valid box
    # prices anew. All inequalities and the objective below use fractions.
    n = len(margins)
    dual = linprog(
        np.r_[pair.quotas, -target, pair.capacities],
        A_ub=np.column_stack((-np.array(margins).T, pair.p, -np.eye(size))),
        b_ub=-pair.gap,
        bounds=[(None, None)] * n + [(0, None)] * (size + 1),
        method="highs-ds",
    )
    if not dual.success:
        raise ArithmeticError(dual.message)
    mu = [Fraction(float(v)).limit_denominator(size) for v in dual.x[:n]]
    lam = Fraction(float(dual.x[n])).limit_denominator(size)
    assert lam >= 0
    prices = [
        dot(col, mu) - bit * lam for col, bit in zip(zip(*margins), p, strict=True)
    ]
    s = [max(Fraction(0), w - price) for w, price in zip(c, prices, strict=True)]
    assert all(price + slack >= w for price, slack, w in zip(prices, s, c, strict=True))
    bound = dot(pair.quotas.tolist(), mu) - target * lam + dot(capacities, s)
    assert objective == bound == screened_upper
    return primal, {
        "interior_columns": free,
        "fractional_columns": fractional,
        "margin_rank": margin_rank,
        "active_rank": active_rank,
        "grouped_primal": [str(v) for v in primal],
        "margin_prices": [str(v) for v in mu],
        "gate_price": str(lam),
        "box_prices": [str(v) for v in s],
        "residual_value": str(bound),
    }


def check_fractional_labeling(pair, primal, data, z, disclosed, target):
    """Lift a grouped fractional LP vertex to physical rows of the actual release."""
    unknown = np.flatnonzero(~disclosed)
    physical = [
        int(y) if fixed else 0
        for y, fixed in zip(data["labels"], disclosed, strict=True)
    ]
    for members, value in zip(pair.members, primal, strict=True):
        whole = value.numerator // value.denominator
        for j in members[:whole]:
            physical[unknown[j]] = 1
        if value != whole:
            physical[unknown[members[whole]]] = value - whole
    assert all(0 <= v <= 1 for v in physical)
    assert all(physical[j] == int(data["labels"][j]) for j in np.flatnonzero(disclosed))
    for j, name in enumerate(("left_counts", "right_counts")):
        totals = [0] * len(data[name])
        for i, b in enumerate(data["x"][:, j]):
            totals[int(b)] += physical[i]
        assert totals == data[name].tolist()
    tp = [sum(physical[i] for i in np.flatnonzero(alert)) for alert in z.T]
    fractional_ids = [
        int(data["row_ids"][i]) for i, v in enumerate(physical) if 0 < v < 1
    ]
    assert tp[0] == target and len(fractional_ids) == len(set(fractional_ids)) == 8
    return tp[0] - tp[1], fractional_ids
