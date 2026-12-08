"""Select Bike cycle supports using covariates and construct their three menus."""

from fractions import Fraction
from itertools import combinations, permutations, product
from typing import NamedTuple

import numpy as np

from .sources import check_arrays, json_digest, require


class Ring(NamedTuple):
    plus_cells: tuple
    minus_cells: tuple
    plus_rows: list
    minus_rows: list


MODES = ("three-alert-cells", "four-alert-cells", "two-cycles")
RISK = [["4/5", "1/10", "0"]]


def public_supports(left, right, score, masks):
    """Fix the row sets and orientations before reading held-out demand."""
    pools, weights = {}, {}
    months, bands = sorted(set(left.tolist())), sorted(set(right.tolist()))
    for m, b in product(months, bands):
        rows = np.flatnonzero((left == m) & (right == b))
        if len(rows) < 2:
            continue
        ranked = rows[np.lexsort((rows, score[rows]))]
        ranks = np.linspace(0, len(rows) - 1, min(24, len(rows)), dtype=int)
        sample = ranked[ranks]
        votes = masks[sample].sum(axis=0)
        pools[m, b] = sample.tolist()
        weights[m, b] = int(max(np.minimum(votes, len(sample) - votes)))

    def diversity(cells):
        values = [weights[cell] for cell in cells]
        return min(values), sum(values)

    def ring(plus, minus):
        return Ring(plus, minus, [pools[c] for c in plus], [pools[c] for c in minus])

    cycles = []
    for ms, bs in product(combinations(months, 4), combinations(bands, 4)):
        best = None
        for ordered in permutations(bs):
            plus = tuple(zip(ms, ordered))
            minus = tuple(zip(ms[1:] + ms[:1], ordered))
            cells = plus + minus
            if all(c in pools for c in cells):
                key = (*diversity(cells), tuple(-b for b in ordered))
                if best is None or key > best[0]:
                    best = (key, plus, minus)
        if best is not None:
            cycles.append(best)
    cycles.sort(key=lambda c: (-c[0][0], -c[0][1], c[1]))

    supports = []
    for _, plus, minus in cycles[:16]:
        remaining_m = sorted(set(months) - {m for m, _ in plus})
        remaining_b = sorted(set(bands) - {b for _, b in plus})
        candidates = []
        for ms, bs in product(
            combinations(remaining_m, 2), combinations(remaining_b, 2)
        ):
            a, b = tuple(zip(ms, bs)), tuple(zip(ms[::-1], bs))
            if all(c in pools for c in a + b):
                lowest, total = diversity(a + b)
                candidates.append(((-lowest, -total, a), a, b))
        require(candidates, "The registered auxiliary four-cycle has no candidate.")
        _, a, b = min(candidates)
        supports.append((ring(plus, minus), ring(a, b)))

    digest = json_digest([[*primary, *side] for primary, side in supports])
    require(
        digest == "70c1928f6d86ded6641c16ff8b46f64093fdd2df64245a3dd48021cd63665ad9",
        "Cycle supports differ from the frozen public selection.",
    )
    return supports


def lower_endpoint(ring, left, right):
    """At coordinate u, plus cell i has lower[i]+u positives; capacities bound u."""
    shifts = [0]
    cells = ring.plus_cells
    for (month, _), (_, band) in zip(cells[1:], cells[:-1], strict=True):
        shifts.append(int(shifts[-1] + left[month] - right[band]))
    require(
        shifts[-1] + left[cells[0][0]] == right[cells[-1][1]],
        "Inconsistent cycle margins.",
    )
    lows, highs = [], []
    for (_, band), plus, minus, offset in zip(
        cells, ring.plus_rows, ring.minus_rows, shifts, strict=True
    ):
        lows.append(max(0, int(right[band]) - len(minus)) - offset)
        highs.append(min(len(plus), int(right[band])) - offset)
    lo, hi = max(lows), min(highs)
    require(hi > lo, "A registered cycle cannot make its prescribed unit exchange.")
    return [lo + shift for shift in shifts], hi - lo


def controlled_menu(keys, margins, visible, main, side, mode):
    """Only the public counts and the rows outside the retained cycles are observed."""
    known_positive = np.flatnonzero(visible == 1)
    known_negative = np.flatnonzero(visible == 0)
    left, right = [
        margin - np.bincount(keys[known_positive, j], minlength=len(margin))
        for j, margin in enumerate(margins)
    ]
    positive_total = int(margins[0].sum())
    fp_budget = (len(keys) - positive_total) // 10
    recall = (4 * positive_total + 4) // 5
    base, width = lower_endpoint(main, left, right)
    inc_cells = 3 if mode == MODES[0] else 4
    incumbent_alerts = np.concatenate(main.plus_rows[:inc_cells])
    rival_alerts = np.concatenate(main.plus_rows[:2])
    min_rival = sum(base[:2])
    min_incumbent = sum(base[:inc_cells])
    exchanges = [(main, base, 1)]
    if mode == MODES[2]:
        side_base, _ = lower_endpoint(side, left, right)
        incumbent_alerts = np.r_[incumbent_alerts, side.plus_rows[0]]
        min_incumbent += side_base[0]
        exchanges.append((side, side_base, 0))

    a_q = max(0, recall - min_incumbent)
    a_p = a_q + 2 + min_incumbent - min_rival
    n_p = fp_budget + 1 - len(rival_alerts) + min_rival
    require(
        0 <= a_q <= len(known_positive)
        and 0 <= a_p <= len(known_positive)
        and 0 <= n_p <= len(known_negative)
        and len(incumbent_alerts) - min_incumbent <= fp_budget,
        "The disclosed rows cannot realize the prescribed policy offsets.",
    )
    flags = np.zeros((len(keys), 2), dtype=np.uint8)
    flags[rival_alerts, 0] = flags[known_positive[:a_p], 0] = flags[
        known_negative[:n_p], 0
    ] = 1
    flags[incumbent_alerts, 1] = flags[known_positive[:a_q], 1] = 1
    gates = np.maximum(recall, flags.sum(axis=0, dtype=np.int64) - fp_budget)
    require(
        a_p + min_rival + 1 == gates[0] and a_q + min_incumbent >= gates[1],
        "The generated policies have the wrong risk thresholds.",
    )

    # The admissible endpoint uses one main-cycle exchange and zero side exchanges.
    chosen = visible == 1
    for ring, starts, exchange in exchanges:
        for (_, band), plus, minus, start in zip(
            ring.plus_cells, ring.plus_rows, ring.minus_rows, starts, strict=True
        ):
            count = start + exchange
            chosen[plus[:count]] = True
            chosen[minus[: int(right[band]) - count]] = True
    for j, margin in enumerate(margins):
        require(
            np.array_equal(np.bincount(keys[chosen, j], minlength=len(margin)), margin),
            "The analytic endpoint violates a released margin.",
        )
    rival, incumbent = flags[chosen].sum(axis=0, dtype=np.int64)
    gain = int(rival - incumbent)
    require(
        rival >= gates[0] and gain == int(inc_cells == 3),
        "The endpoint has the wrong gain.",
    )
    return (
        flags,
        chosen,
        {
            "mode": mode,
            "cycle_width": width,
            "gain": gain,
            "lp_gain": "3/2" if inc_cells == 3 else "1",
        },
    )


def controls(raw, supports):
    tasks, certificates = [], []
    labels = raw["labels"]
    for motif, (main, side) in enumerate(supports):
        for mode in MODES:
            rings = [main, side] if mode == MODES[2] else [main]
            unknown = np.concatenate(
                [rows for ring in rings for rows in ring.plus_rows + ring.minus_rows]
            )
            seen = np.ones(len(labels), dtype=bool)
            seen[unknown] = False
            visible = np.full(len(labels), -1, dtype=np.int8)
            visible[seen] = labels[seen]
            flags, chosen, certificate = controlled_menu(
                raw["x"],
                (raw["left_counts"], raw["right_counts"]),
                visible,
                main,
                side,
                mode,
            )
            case = len(tasks)
            tasks.append((case, flags, seen, RISK))
            require(
                np.array_equal(chosen[seen], labels[seen]),
                "The analytic endpoint changed a disclosure.",
            )
            certificates.append({"case": case, "support": motif, **certificate})
    check_arrays(
        {
            "predictions": [z for _, z, _, _ in tasks],
            "disclosed": [v for _, _, v, _ in tasks],
        },
        "a8c8d56d1b2705ad1b307e015a40d75345545670c26feb7bb60be7f81b00f8b6",
        "Bike controlled policies and disclosure masks",
    )
    return tasks, certificates


def verify_vertices(raw, tasks, specs, report):
    """Reconstruct the rational LP certificate and admissible original-row endpoint for each menu."""
    from checks.certificates import check_fractional_labeling, check_vertex
    from countviews.flow import Pair, lp, round_cycle

    rows = []
    floor_hits = 0
    wide_hits = 0
    for (case, flags, seen, _), spec, cell in zip(
        tasks, specs, report["cells"], strict=True
    ):
        z = flags.astype(np.int64)
        positive = seen & (raw["labels"] == 1)
        unknown = np.flatnonzero(~seen)
        a_p, a_q = map(int, z[positive].sum(axis=0))
        offset = a_p - a_q
        margins = [
            margin - np.bincount(raw["x"][positive, j], minlength=len(margin))
            for j, margin in enumerate((raw["left_counts"], raw["right_counts"]))
        ]
        pair = Pair.create(np.c_[raw["x"][unknown], z[unknown]], *margins)
        gate = cell["tau"][0] - a_p
        x, upper = lp(pair, gate)
        primal, prices = check_vertex(pair, gate, x, upper)
        value, fractional_ids = check_fractional_labeling(
            pair, primal, raw, z, seen, cell["tau"][0]
        )
        require(
            value == upper + offset == Fraction(spec["lp_gain"]),
            "Primal and upper bound disagree.",
        )

        y, exchange = round_cycle(pair, x, gate)
        selected = np.sort(np.r_[np.flatnonzero(positive), unknown[pair.lift(y, gate)]])
        actual = np.zeros(len(raw["labels"]), dtype=np.int8)
        actual[selected] = 1
        for j, margin in enumerate((raw["left_counts"], raw["right_counts"])):
            require(
                np.array_equal(
                    np.bincount(raw["x"][selected, j], minlength=len(margin)), margin
                ),
                "The returned endpoint has an incorrect margin.",
            )
        rival, incumbent = map(int, z[selected].sum(axis=0))
        gain = rival - incumbent
        require(
            np.array_equal(actual[seen], raw["labels"][seen])
            and rival >= cell["tau"][0]
            and gain == spec["gain"] == exchange["recovered_gap"] + offset,
            "Invalid integer endpoint.",
        )
        require(
            len(fractional_ids) == exchange["length"] == 8,
            "Unexpected fractional support.",
        )
        hit = value.numerator // value.denominator == gain
        q_min, q_max = cell["marginal_tp"][1]
        floor_hits += hit
        wide_hits += hit and q_max - q_min > 3
        rows.append(
            {
                **spec,
                "group_keys": pair.keys.tolist(),
                "capacities": pair.capacities.tolist(),
                "block_margins": pair.quotas.tolist(),
                "residual_gate": gate,
                "known_gain": offset,
                "fractional_row_ids": fractional_ids,
                "primal_dual": prices,
                "attains_floor": hit,
                "gate": cell["tau"][0],
                "positive_row_ids": raw["row_ids"][selected].tolist(),
            }
        )
    require(
        (floor_hits, wide_hits) == (16, 15),
        "The number of locally certified optima changed.",
    )
    return rows
