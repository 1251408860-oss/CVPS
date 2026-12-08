"""Exact check of the single-cycle proof with interval quotas on the outer arcs."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations


def cycle_path(k, split_side, copies):
    rows = []
    for i in range(k):
        for left, right, plus in ((i, i, True), (i, (i + 1) % k, False)):
            if not plus and (left, right)[split_side] == 0:
                if split_side == 0:
                    left = k
                else:
                    right = k
            p = int(plus or i < k - 2)
            q = int(plus)
            rows.extend([(left, right, p, q)] * copies)
    return rows


def block_bounds(k, split_side, copies):
    bounds = [[(copies, copies)] * k, [(copies, copies)] * k]
    bounds[split_side][0] = (0, copies)
    bounds[split_side].append((0, copies))
    return bounds


def row_scores(rows, selected):
    p = sum(rows[i][2] for i in selected)
    q = sum(rows[i][3] for i in selected)
    return p, p - q


def meets_margins(rows, bounds, selected):
    degrees = [[0] * len(side) for side in bounds]
    for i in selected:
        left, right = rows[i][:2]
        degrees[0][left] += 1
        degrees[1][right] += 1
    return all(
        lo <= deg <= hi
        for side, counts in zip(bounds, degrees)
        for (lo, hi), deg in zip(side, counts)
    )


def literal_worlds(rows, bounds, total):
    scores = set()
    count = 0
    for selected in combinations(range(len(rows)), total):
        if meets_margins(rows, bounds, selected):
            scores.add(row_scores(rows, selected))
            count += 1
    return scores, count


def lp_over_worlds(scores, target):
    # One gate cuts a simplex of mixture weights. Its extreme mixtures
    # use one world or two worlds on opposite sides of the gate.
    values = [gap for tp, gap in scores if tp >= target]
    for tp0, g0 in scores:
        for tp1, g1 in scores:
            if tp0 < target <= tp1:
                alpha = Fraction(target - tp0, tp1 - tp0)
                values.append((1 - alpha) * g0 + alpha * g1)
    return max(values)


def original_rows(k, copies, amplitude):
    selected = set()
    for group in range(2 * k):
        size = amplitude if group % 2 == 0 else copies - amplitude
        selected.update(range(group * copies, group * copies + size))
    return selected


def check_lifted_cycle(k, side, copies):
    rows = cycle_path(k, side, copies)
    bounds = block_bounds(k, side, copies)
    scores, worlds = literal_worlds(rows, bounds, k * copies)
    tests = 0
    for j in range(copies):
        below = original_rows(k, copies, j)
        above = original_rows(k, copies, j + 1)
        assert len(below) == len(above) == k * copies
        assert meets_margins(rows, bounds, below) and meets_margins(rows, bounds, above)
        tp0, g0 = row_scores(rows, below)
        tp1, g1 = row_scores(rows, above)
        target = tp0 + 1
        assert tp1 == tp0 + 2
        assert (tp0, g0) in scores and (tp1, g1) in scores
        integer = max(gap for tp, gap in scores if tp >= target)
        lp_value = lp_over_worlds(scores, target)
        assert g1 == integer and Fraction(g0 + g1, 2) == lp_value
        assert lp_value - g1 == Fraction(k - 2, 2)

        # The row-support path closes through the two interval quota arcs.
        # At its midpoint every other row is fixed at a zero/one bound.
        changed = below ^ above
        assert len(changed) == 2 * k
        adjacency = defaultdict(set)
        for i in changed:
            left, right = rows[i][:2]
            adjacency[0, left].add((1, right))
            adjacency[1, right].add((0, left))
        endpoints = [v for v in adjacency if len(adjacency[v]) == 1]
        assert set(endpoints) == {(side, 0), (side, k)}
        for v in endpoints:
            adjacency[v].add((2, side))
            adjacency[2, side].add(v)
        assert all(len(neighbors) == 2 for neighbors in adjacency.values())
        reached = {(side, 0)}
        stack = list(reached)
        while stack:
            for neighbor in adjacency[stack.pop()] - reached:
                reached.add(neighbor)
                stack.append(neighbor)
        assert reached == set(adjacency)
        tests += 1
    return tests, worlds


def run():
    instances = comparisons = worlds = 0
    for k in range(2, 7):
        for copies in (1, 2) if k <= 4 else (1,):
            for side in (0, 1):
                checked, feasible = check_lifted_cycle(k, side, copies)
                instances += 1
                comparisons += checked
                worlds += feasible
    return {
        "releases": instances,
        "physical labelings": worlds,
        "fractional vertices": comparisons,
    }


if __name__ == "__main__":
    print(run())
