"""Check the supplied eight-arc vertex reduction against literal perfect matchings."""

import json
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import ceil, floor


def perfect_matchings(size, edges):
    """Enumerate matchings from the adjacency lists of the final row graph."""
    adjacency = [[] for _ in range(size)]
    for index, (left, right, *_) in enumerate(edges):
        adjacency[left].append((right, index))

    def visit(lefts, used, selected):
        if not lefts:
            yield frozenset(selected)
            return
        choices = [
            (left, [(v, e) for v, e in adjacency[left] if v not in used])
            for left in lefts
        ]
        left, options = min(choices, key=lambda item: len(item[1]))
        others = lefts - {left}
        for right, edge in options:
            yield from visit(others, used | {right}, selected + [edge])

    yield from visit(set(range(size)), set(), [])


def odd_path(size, left, right, interior_pairs):
    edges = []
    for internal in range(size, size + interior_pairs):
        edges.extend([(left, internal), (internal, internal)])
        left = internal
    edges.append((left, right))
    return size + interior_pairs, edges


def selector_cycle(size, half_length):
    cycle = []
    for offset in range(half_length):
        vertex = size + offset
        cycle.append((vertex, vertex, True))
        cycle.append((size + (offset + 1) % half_length, vertex, False))
    return size + half_length, cycle


def build_row_graph(size, source, target, min_red):
    colored = []
    for left, right, red in source:
        if red:
            size, path = odd_path(size, left, right, 2)
            colored.extend((u, v, j % 2 == 0) for j, (u, v) in enumerate(path))
        else:
            colored.append((left, right, False))
    size, large = selector_cycle(size, 3 * (target - min_red) - 1)
    size, square = selector_cycle(size, 2)
    colored += large
    square_start = len(colored)
    colored += square
    total_red = sum(red for _, _, red in colored)
    rows, last_cycle = [], set()
    for index, (left, right, red) in enumerate(colored):
        start = len(rows)
        if red:
            size, path = odd_path(size, left, right, 1)
            rows.extend((u, v, 1, int(j != 1)) for j, (u, v) in enumerate(path))
        else:
            rows.append((left, right, 0, 0))
        if index >= square_start:
            last_cycle.update(range(start, len(rows)))
    return size, rows, frozenset(last_cycle), total_red


def rank(matrix):
    mat = [[Fraction(x) for x in row] for row in matrix]
    pivots = 0
    for col in range(len(mat[0])):
        i = next((i for i in range(pivots, len(mat)) if mat[i][col]), None)
        if i is None:
            continue
        mat[pivots], mat[i] = mat[i], mat[pivots]
        scale = mat[pivots][col]
        mat[pivots] = [x / scale for x in mat[pivots]]
        for i, row in enumerate(mat):
            if i != pivots and row[col]:
                mat[i] = [a - row[col] * b for a, b in zip(row, mat[pivots])]
        pivots += 1
    return pivots


def check_literal(size, source, spectrum, k):
    m, rows, cycle, red = build_row_graph(size, source, k, min(spectrum))
    assert len(cycle) == 8
    # With off-cycle arcs fixed at their box bounds, the LP has one free direction.
    cycle_rows = [rows[j] for j in sorted(cycle)]
    degrees = []
    for side in (0, 1):
        for vertex in sorted({row[side] for row in cycle_rows}):
            degrees.append([int(row[side] == vertex) for row in cycle_rows])
    assert rank(degrees) == 7
    assert rank(degrees + [[row[2] for row in cycle_rows]]) == 8

    worlds = {}
    for matching in perfect_matchings(m, rows):
        p = sum(rows[j][2] for j in matching)
        q = sum(rows[j][3] for j in matching)
        worlds[matching] = p, q
        assert q == 2 * (p - red)
    target = 3 * k
    assert any(p - red == target for p, q in worlds.values()) == (k in spectrum)

    left, right = next(
        (match, match ^ cycle)
        for match, (p, q) in worlds.items()
        if p == red + target - 1
        and match ^ cycle in worlds
        and worlds[match ^ cycle][0] == red + target + 1
    )
    assert worlds[right][1] - worlds[left][1] == 4
    unknown_neg = len(rows) - m
    for gamma, epsilon, eta in [
        (Fraction(1, 2), Fraction(1, 3), Fraction(1, 5)),
        (Fraction(0), Fraction(2, 3), Fraction(1, 4)),
    ]:
        P = max(ceil(red / eta), ceil((m + target + 2) / (1 - gamma - eta)))
        N = max(1, ceil(2 * red / epsilon), ceil(unknown_neg / (1 - epsilon)))
        h, f = floor(eta * P), floor(epsilon * N)
        extra_p = h + 1 - red + target
        known_p = P - m
        known_q = known_p - extra_p
        known_fp = f - 2 * red + target
        assert 0 <= known_q <= known_p and 0 <= known_fp <= N - unknown_neg
        A_p = known_p + known_fp + sum(row[2] for row in rows)
        A_q = known_q + sum(row[3] for row in rows)
        gate_p, gate_q = max(ceil(gamma * P), A_p - f), max(ceil(gamma * P), A_q - f)
        values = {}
        for match, (p, q) in worlds.items():
            assert known_q + q >= gate_q
            values[match] = known_p + p - gate_p, known_p + p - known_q - q
        assert values[left] == (-1, h + 2) and values[right] == (1, h)
        # All flow vertices satisfy this affine identity, hence so does their hull.
        assert all(surplus + gap == h + 1 for surplus, gap in values.values())
        assert max(gap for surplus, gap in values.values() if surplus >= 0) == h + (
            k in spectrum
        )
    return len(worlds)


def run():
    counts = Counter()
    examples = {}
    for n in (2, 3):
        matchings = list(permutations(range(n)))
        for colors in product(range(3), repeat=n * n):
            counts["source_graphs"] += 1
            spectrum = set()
            for match in matchings:
                selected = [colors[i * n + v] for i, v in enumerate(match)]
                if all(selected):
                    spectrum.add(selected.count(2))
            if not spectrum:
                continue
            for k in range(min(spectrum) + 1, max(spectrum) + 1):
                counts["nontrivial_targets"] += 1
                t, b = 3 * k, 3 * (k - min(spectrum)) - 1
                possible = {
                    3 * r + b * u + 2 * v
                    for r in spectrum
                    for u, v in product((0, 1), repeat=2)
                }
                assert (t in possible) == (k in spectrum)
                assert {t - 1, t + 1} <= possible
                key = n, tuple(sorted(spectrum)), k
                if key not in examples:
                    examples[key] = [
                        (i // n, i % n, c == 2) for i, c in enumerate(colors) if c
                    ]
    for (n, spectrum, k), edges in examples.items():
        counts["expanded_matchings"] += check_literal(n, edges, spectrum, k)
        counts["literal_yes" if k in spectrum else "literal_no"] += 1
    counts["literal_graph_target_pairs"] = len(examples)
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
