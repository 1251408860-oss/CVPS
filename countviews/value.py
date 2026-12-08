"""Exact conditional advantage and a physical-row witness for two exact margins."""

from math import floor

import numpy as np

from .flow import Pair, integer_lp_lift, integer_optimum, lp, round_cycle


def pair_value(
    blocks, left_counts, right_counts, alerts, observed, row_ids, rival_threshold
):
    """Maximize TP_p - TP_q subject to TP_p >= rival_threshold.

    blocks and alerts each have two columns. Alert columns are p then q. Set each
    observed label to -1, 0 or 1. All released block counts include the fixed
    labels. On a consistent release return None for an impossible rival. The
    positive_row_ids in every other result give a complete maximizing labeling.
    floor_upper_bound is the floored rational LP bound, or None when flow suffices.
    The LP and grouped MILP each use the experiment's five-second limit.
    Failure to reach an optimum within that limit raises RuntimeError.
    """
    blocks = np.asarray(blocks)
    alerts = np.asarray(alerts)
    observed = np.asarray(observed)
    ids = np.asarray(row_ids)
    n = len(ids)
    counts = tuple(np.asarray(c) for c in (left_counts, right_counts))
    if (
        ids.ndim != 1
        or len(np.unique(ids)) != n
        or blocks.shape != (n, 2)
        or alerts.shape != (n, 2)
        or observed.shape != (n,)
    ):
        raise ValueError(
            "Expected one unique row ID, two block keys, two alerts and one label per row"
        )
    if (
        not np.isin(alerts, (0, 1)).all()
        or not np.isin(observed, (-1, 0, 1)).all()
        or not np.issubdtype(blocks.dtype, np.integer)
        or not isinstance(rival_threshold, (int, np.integer))
    ):
        raise ValueError(
            "Invalid binary alerts, observed labels, integer block keys or gate"
        )
    for axis, c in enumerate(counts):
        if (
            c.ndim != 1
            or not np.issubdtype(c.dtype, np.integer)
            or np.any(c < 0)
            or np.any(blocks[:, axis] < 0)
            or np.any(blocks[:, axis] >= len(c))
        ):
            raise ValueError(
                "Block keys must index the released nonnegative integer counts"
            )
    if int(counts[0].sum()) != int(counts[1].sum()):
        raise ValueError("Left and right released totals differ")

    blocks = blocks.astype(np.int64, copy=False)
    alerts = alerts.astype(np.int64, copy=False)
    known = observed == 1
    unknown = np.flatnonzero(observed == -1)
    margins = [
        c.astype(np.int64) - np.bincount(blocks[known, j], minlength=len(c))
        for j, c in enumerate(counts)
    ]
    pair = Pair.create(np.column_stack((blocks[unknown], alerts[unknown])), *margins)
    known_p, known_q = map(int, alerts[known].sum(axis=0))
    target = int(rival_threshold) - known_p
    _, tp_at_max, z = pair.lex_flow()
    stage, lp_floor = "flow", None
    if tp_at_max < target:
        if int(pair.p @ pair.flow(-pair.p)) < target:
            return None
        x, upper = lp(pair, target)
        lp_floor = floor(upper)
        rounded = round_cycle(pair, x, target)
        if rounded is not None and int(pair.gap @ rounded[0]) == lp_floor:
            stage, z = "cycle", rounded[0]
        else:
            lifted = integer_lp_lift(pair, x, target)
            if lifted is not None and int(pair.gap @ lifted) == lp_floor:
                integral = np.max(np.abs(x - np.rint(x)), initial=0) < 1e-7
                stage, z = "integral LP" if integral else "type lift", lifted
            else:
                stage, z = "MILP", integer_optimum(pair, target)
        if int(pair.gap @ z) > lp_floor:
            raise ArithmeticError(
                "The returned labeling exceeds the rational upper bound"
            )
        lp_floor += known_p - known_q

    chosen = known.copy()
    chosen[unknown[pair.lift(z, target)]] = True
    tp_p, tp_q = map(int, alerts[chosen].sum(axis=0))
    if (
        tp_p < rival_threshold
        or np.any(chosen[observed >= 0] != observed[observed >= 0])
        or any(
            not np.array_equal(np.bincount(blocks[chosen, j], minlength=len(c)), c)
            for j, c in enumerate(counts)
        )
    ):
        raise ArithmeticError(
            "The reconstructed rows violate the released labels, counts or gate"
        )
    return {
        "advantage": tp_p - tp_q,
        "rival_tp": tp_p,
        "incumbent_tp": tp_q,
        "method": stage,
        "floor_upper_bound": lp_floor,
        "positive_row_ids": ids[chosen].tolist(),
    }
