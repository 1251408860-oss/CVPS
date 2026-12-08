"""Check sharp single-cycle LP losses with exact arithmetic and original row masks.

The exhaustive mask test uses the two integer matchings of a bare cycle.
The sharpness test builds actual policy tables, enumerates their matchings
by the released margins, and computes the LP on their projected convex hull.
The latter optimizer does not use the cycle-loss formula.
"""

import json
from collections import Counter
from fractions import Fraction
from math import ceil, floor, isqrt


def envelope(m):
    if m < 2:
        return Fraction(0)
    return max(Fraction((m - a) * (a - 1), a) for a in range(2, m + 1))


def integer_envelope(m):
    """Compute m + 1 - ceil(2*sqrt(m)) without floating point."""
    perimeter = isqrt(4 * m)
    if perimeter * perimeter < 4 * m:
        perimeter += 1
    return m + 1 - perimeter


def all_alert_masks(k, counts):
    plus = sum(1 << (2 * i) for i in range(k))
    minus = plus << 1
    endpoints = [
        ((rows & minus).bit_count(), (rows & plus).bit_count())
        for rows in range(1 << (2 * k))
    ]
    bounds = [envelope(w) for w in range(k + 1)]
    observed = [Fraction(0)] * (k + 1)
    counts["ordered_cycle_mask_pairs"] += len(endpoints) ** 2

    for p0, p1 in endpoints:
        step = abs(p1 - p0)
        if step < 2:
            continue  # No integer risk threshold strictly between these endpoints.
        for q0, q1 in endpoints:
            width = abs(q1 - q0)
            g0, g1 = p0 - q0, p1 - q1
            if p0 > p1:
                g0, g1 = g1, g0
            for r in range(1, step):
                # The clipped segment runs from its gate intersection to endpoint 1.
                at_gate = (step - r) * g0 + r * g1
                at_endpoint = step * g1
                best_numerator = max(at_gate, at_endpoint)
                loss = Fraction(best_numerator - at_endpoint, step)
                assert loss <= bounds[width]
                observed[width] = max(observed[width], loss)
                if at_gate == best_numerator:
                    assert min(k, width) >= 2
                    counts["fractional_optimal_vertices"] += 1
                counts["strictly_cut_mask_thresholds"] += 1
    assert observed == bounds


def row_graph(k, width, step):
    core_width = min(k, width)
    rows = []
    for i in range(k):
        rows.append((i, i, i < core_width, i < core_width))
        rows.append((i, (i + 1) % k, i < core_width - step, False))
    for vertex in range(k, max(k, width)):
        # Positive on the shared alert can only help the rival pass its gate.
        rows.extend([(vertex, vertex, True, True), (vertex, vertex, False, False)])
    return rows


def matchings(rows):
    size = max(row[0] for row in rows) + 1
    adjacency = [[] for _ in range(size)]
    for edge, (left, right, _, _) in enumerate(rows):
        adjacency[left].append((right, edge))

    def visit(left, used_right, selected):
        if left == size:
            yield selected
            return
        for right, edge in adjacency[left]:
            if not used_right & (1 << right):
                yield from visit(
                    left + 1, used_right | (1 << right), selected | (1 << edge)
                )

    return list(visit(0, 0, 0))


def public_pool(rows, width, core_width, rates):
    gamma, epsilon, eta = rates
    residual = len(rows) // 2
    P = max(1, residual)
    while P - residual - floor(eta * P) < ceil(gamma * P):
        P += 1
    N = max(ceil(width / epsilon), ceil((residual - core_width + 1) / (1 - epsilon)))
    h, f = floor(eta * P), floor(epsilon * N)
    shared_positive = P - residual - h
    p_false = f - core_width + 1
    assert 0 <= p_false <= N - residual
    known_rows = (
        [(1, 1, 1)] * shared_positive
        + [(1, 1, 0)] * h
        + [(0, 1, 0)] * p_false
        + [(0, 0, 0)] * (N - residual - p_false)
    )
    assert len(known_rows) + len(rows) == P + N
    assert sum(y for y, _, _ in known_rows) + residual == P
    alerts_p = sum(p for _, p, _ in known_rows) + sum(p for _, _, p, _ in rows)
    alerts_q = sum(q for _, _, q in known_rows) + sum(q for _, _, _, q in rows)
    known_tp_p = sum(y * p for y, p, _ in known_rows)
    known_tp_q = sum(y * q for y, _, q in known_rows)
    assert all(q <= p for _, p, q in known_rows) and all(q <= p for _, _, p, q in rows)
    return (
        P,
        N,
        h,
        f,
        max(ceil(gamma * P), alerts_p - f),
        max(ceil(gamma * P), alerts_q - f),
        known_tp_p,
        known_tp_q,
    )


def conditional_lp(points, gate):
    # A cut of a convex hull of (TP, advantage) points attains its upper
    # endpoint at one feasible point or on a segment crossing the gate.
    values = [Fraction(g) for p, g in points if p >= gate]
    for p0, g0 in points:
        for p1, g1 in points:
            if p0 < gate < p1:
                values.append(g0 + Fraction(gate - p0, p1 - p0) * (g1 - g0))
    return max(values)


def check_sharp_table(k, width, step, rates, counts):
    core = min(k, width)
    rows = row_graph(k, width, step)
    P, N, h, f, tau_p, tau_q, known_p, known_q = public_pool(rows, width, core, rates)
    p_mask = sum(1 << i for i, row in enumerate(rows) if row[2])
    q_mask = sum(1 << i for i, row in enumerate(rows) if row[3])
    worlds = matchings(rows)
    scores = {}
    for world in worlds:
        tp_p = known_p + (world & p_mask).bit_count()
        tp_q = known_q + (world & q_mask).bit_count()
        assert tp_q >= tau_q
        scores[world] = (tp_p, tp_p - tp_q)

    inc_scores = [p - g for p, g in scores.values()]
    assert max(inc_scores) - min(inc_scores) == width
    points = set(scores.values())
    integer = max(g for p, g in points if p >= tau_p)
    lp = conditional_lp(points, tau_p)
    assert integer == h and lp - integer == envelope(core)
    assert floor(lp) - integer == integer_envelope(core)

    # Fix the extra blocks at their shared alerts. The remaining face is a
    # segment because precisely two integral row labelings agree off cycle.
    extra_alerts = sum(1 << i for i in range(2 * k, len(rows), 2))
    selected = [w for w in worlds if w & extra_alerts == extra_alerts]
    assert len(selected) == 2 and (selected[0] ^ selected[1]).bit_count() == 2 * k
    lo, hi = sorted(scores[w] for w in selected)
    assert lo[0] + 1 == tau_p and hi[0] - lo[0] == step
    assert hi[1] == integer and lo[1] + Fraction(hi[1] - lo[1], step) == lp
    if rates == (Fraction(1, 8), Fraction(4, 5), Fraction(1, 8)) and k == width == 4:
        assert (P, N, f, h, lp - integer) == (5, 5, 4, 0, 1)
    counts["padded_policy_tables"] += 1
    counts["enumerated_table_labelings"] += len(worlds)
    if width > k:
        counts["tables_with_tp_width_exceeding_cycle_half_length"] += 1


def run():
    counts = Counter()
    for width in range(2, 1025):
        assert floor(envelope(width)) == integer_envelope(width)
        counts["rounded_envelopes_checked"] += 1
    for k in range(2, 6):
        all_alert_masks(k, counts)
    rates = [
        (Fraction(1, 8), Fraction(4, 5), Fraction(1, 8)),
        (Fraction(4, 5), Fraction(1, 1000), Fraction(1, 1000)),
        (Fraction(1, 2), Fraction(1, 3), Fraction(0)),
    ]
    for k in range(2, 11):
        for width in range(2, k + 3):
            m = min(k, width)
            for step in range(2, m + 1):
                if Fraction((m - step) * (step - 1), step) != envelope(m):
                    continue
                for fixed_rates in rates:
                    check_sharp_table(k, width, step, fixed_rates, counts)
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
