"""Compare the solver and its witnesses with enumerated small integer fibers."""

import json
from fractions import Fraction
from itertools import product

import numpy as np

from countviews import pair_value
from countviews.flow import Pair, closure, lp, modular_rejection, round_cycle


def cycle_keys(k, p, q):
    return np.array(
        [
            (i, r, p[edge], q[edge])
            for i in range(k)
            for edge, r in [(2 * i, i), (2 * i + 1, (i + 1) % k)]
        ],
        dtype=np.int64,
    )


def exhaustive(pair, target):
    best = None
    for assignment in product(*(range(int(cap) + 1) for cap in pair.capacities)):
        z = np.array(assignment, dtype=np.int64)
        if pair.feasible(z, target):
            objective = int(pair.gap @ z)
            best = objective if best is None else max(best, objective)
    assert best is not None
    return best


def sharp_and_long_cycles():
    envelope_checks = 0
    sharp = {}
    for k in range(2, 10):
        quota = np.ones(k, dtype=np.int64)
        for rival_step in range(2, k + 1):
            for incumbent_step in range(rival_step + 1, k + 1):
                p = tuple(int(not i % 2 and i // 2 < rival_step) for i in range(2 * k))
                q = tuple(
                    int(not i % 2 and i // 2 < incumbent_step) for i in range(2 * k)
                )
                pair = Pair.create(cycle_keys(k, p, q), quota, quota)
                for target in range(1, rival_step):
                    x, upper = lp(pair, target)
                    above, audit = round_cycle(pair, x, target)
                    assert pair.feasible(above, target) and audit["length"] == 2 * k
                    loss = (incumbent_step - rival_step) * (
                        1 - Fraction(target, rival_step)
                    )
                    assert Fraction(audit["loss"]) == loss
                    assert int(pair.gap @ above) == rival_step - incumbent_step
                    assert Fraction(audit["lp_primal"]) <= upper
                    if rival_step == target + 1 == 2 and incumbent_step == k and k <= 4:
                        sharp[2 * k] = loss
                    envelope_checks += 1
    assert sharp == {6: Fraction(1, 2), 8: Fraction(1)}

    # The four-cycle can have a fractional optimum with a flat objective.
    p = q = (1, 0, 1, 0)
    pair = Pair.create(
        cycle_keys(2, p, q), np.ones(2, dtype=int), np.ones(2, dtype=int)
    )
    above, record = round_cycle(pair, np.full(4, 0.5), 1)
    assert (
        pair.feasible(above, 1)
        and record["length"] == 4
        and Fraction(record["loss"]) == 0
    )

    # A long independent cycle remains in the graph; only C6 is fractional.
    short = cycle_keys(3, (1, 0, 1, 0, 0, 0), (1, 0, 1, 0, 1, 0))
    long = cycle_keys(7, [0] * 14, [0] * 14)
    long[:, :2] += 3
    pair = Pair.create(
        np.r_[short, long], np.ones(10, dtype=int), np.ones(10, dtype=int)
    )
    x, upper = lp(pair, 1)
    above, record = round_cycle(pair, x, 1)
    assert (
        record["length"] == 6
        and int(pair.gap @ above) == int(np.floor(float(upper))) == -1
    )
    return envelope_checks + 2


def random_grouped_pairs():
    rng = np.random.default_rng(1842026)
    graph = [(i, j) for i in range(3) for j in range(3)]
    solved = fractional = 0
    for _ in range(128):
        n = int(rng.integers(5, 10))
        selected = rng.choice(len(graph), n, replace=False)
        keys = np.c_[np.array(graph)[selected], rng.integers(0, 2, size=(n, 2))]
        capacities = rng.integers(1, 3, size=n)
        # Duplicate rows exercise integer capacities and physical witness lifting.
        raw = np.repeat(keys, capacities, axis=0)
        y = rng.integers(0, 2, size=len(raw))
        left = np.bincount(raw[:, 0], weights=y, minlength=3).astype(np.int64)
        right = np.bincount(raw[:, 1], weights=y, minlength=3).astype(np.int64)
        pair = Pair.create(raw, left, right)
        max_rival = int(pair.p @ pair.flow(-pair.p))
        for threshold in range(max_rival + 1):
            x, upper = lp(pair, threshold)
            reference = exhaustive(pair, threshold)
            assert reference <= upper
            above = round_cycle(pair, x, threshold)
            if above is not None:
                z, audit = above
                fractional += 1
                assert len(pair.lift(z, threshold)) == left.sum()
                assert audit["recovered_gap"] <= reference
                if audit["length"] <= 6 or audit["incumbent_step"] <= 3:
                    assert audit["recovered_gap"] == reference
            else:
                assert np.max(np.abs(x - np.rint(x)), initial=0) < 1e-7
            solved += 1
    for capacity in (2, 3):
        quota = np.full(3, capacity)
        keys = cycle_keys(3, (1, 0, 1, 0, 0, 0), (1, 0, 1, 0, 1, 0))
        pair = Pair.create(np.repeat(keys, capacity, axis=0), quota, quota)
        for target in range(1, 2 * capacity, 2):
            x, upper = lp(pair, target)
            z, audit = round_cycle(pair, x, target)
            assert audit["length"] == 6
            assert len(pair.lift(z, target)) == int(quota.sum())
            assert (
                int(pair.gap @ z)
                == exhaustive(pair, target)
                == upper.numerator // upper.denominator
            )
            solved += 1
            fractional += 1
    return solved, fractional


def closure_audit():
    keys = np.array(
        [(0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1)], dtype=np.int64
    )
    families = {}
    for y in product([0, 1], repeat=len(keys)):
        left = tuple(np.bincount(keys[:, 0], weights=y, minlength=3).astype(np.int64))
        right = tuple(np.bincount(keys[:, 1], weights=y, minlength=3).astype(np.int64))
        families.setdefault((left, right), []).append(y)
    for (left, right), family in families.items():
        expected = [
            values[0] if len(set(values)) == 1 else -1 for values in zip(*family)
        ]
        inferred, _ = closure(keys, np.array(left), np.array(right))
        assert inferred.tolist() == expected
    return len(families)


def short_cycles():
    checks = {}
    for k in (2, 3, 4):
        blocks, alerts = [], []
        for i in range(k):
            blocks.extend([(i, i), (i, (i + 1) % k)])
            alerts.extend([(1, 1), (int(i < k - 2), 0)])
        blocks += [(k, k), (k, k)]
        alerts += [(1, 1), (1, 0)]
        ids = np.arange(700, 700 + len(blocks))
        labels = [-1] * (2 * k) + [1, 0]
        counts = np.ones(k + 1, dtype=int)
        args = blocks, counts, counts, alerts, labels, ids
        result = pair_value(*args, k)
        assert result["advantage"] == 0
        assert result["positive_row_ids"] == ids[[*range(0, 2 * k, 2), 2 * k]].tolist()
        assert pair_value(*args, k + 2) is None
        checks[2 * k] = result["method"]
    assert checks == {4: "flow", 6: "cycle", 8: "MILP"}
    return checks


def modular_ranges():
    """Cover all candidate gains, including cases where the first target is impossible."""
    p = (1, 0, 1, 0, 0, 0, 0, 0)
    q = (1, 0, 1, 0, 1, 0, 1, 0)
    pair = Pair.create(
        cycle_keys(4, p, q), np.ones(4, dtype=int), np.ones(4, dtype=int)
    )
    legal = {
        int(pair.gap @ np.asarray(bits))
        for bits in product((0, 1), repeat=8)
        if pair.feasible(np.asarray(bits), 1)
    }
    assert legal == {-2}
    cases = [
        (-2, 6, True),
        (-2, 7, False),
        (-3, 5, False),
        (-3, 6, False),
        (0, 9, True),
        (-4, -2, False),
    ]
    for h, upper, expected in cases:
        rejected = modular_rejection(pair, 1, h, upper)
        assert rejected == expected
        assert not rejected or not any(h < g <= upper for g in legal)
    return len(cases)


def run():
    compared, fractional = random_grouped_pairs()
    return {
        "value API on 4/6/8 arcs": short_cycles(),
        "cycle endpoint checks": sharp_and_long_cycles(),
        "grouped comparisons": compared,
        "fractional vertices": fractional,
        "margin fibers": closure_audit(),
        "modular ranges": modular_ranges(),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
