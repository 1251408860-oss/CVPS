"""Evaluate a fixed policy menu on a panel of two-partition count releases."""

from collections import Counter
from fractions import Fraction
from math import ceil, floor

import numpy as np

from .flow import Pair, closure, judge, marginal

METHODS = ("flow-milp", "base", "cycle")
STAGES = ("flow", "lp", "modular", "complete")
STEPS = {"flow": 0, "lp-bound": 1, "lp-lift": 1, "cycle": 1, "modular": 2, "milp": 3}


def count_groups(keys, values, size):
    return np.bincount(keys, weights=values, minlength=size).astype(np.int64)


def screen_answers(robust, possible, comparisons, last):
    certain, undecided = [], []
    for q in robust:
        relevant = [row for row in comparisons if row["q"] == q]
        known = [row for row in relevant if STEPS[row["step"]] <= last]
        if any(row["refutes"] for row in known):
            continue
        if len(known) == len(relevant):
            certain.append(q)
        else:
            undecided.append(q)
    state = "Q" if certain else "I" if not possible else "Pending"
    return {"state": state, "certain": certain, "undecided": undecided}


def replay_panel(raw, tasks, method, *, stop_after_refutation=False):
    """Evaluate all risk triples for each task and retain original-row witnesses.

    raw supplies integer block pairs in x, two margin vectors, unique row_ids,
    and labels used by the replay to reveal requested rows. Each task supplies
    its identifier, row-by-policy alert matrix, Boolean disclosure mask, and
    grid of (recall floor, false-positive rate ceiling, regret rate) triples.
    Only disclosed labels and published margins enter a decision. All caches
    start fresh on each call and are scoped to a disclosure and policy pair.
    """
    if method not in METHODS:
        raise ValueError(
            f"Unknown evaluation method {method!r}. Choose one of {METHODS}."
        )

    keys, labels = raw["x"], raw["labels"]
    left, right = raw["left_counts"], raw["right_counts"]
    P = int(left.sum())
    N = len(labels) - P
    results, supports, witnesses = [], [], {}
    totals = Counter()

    for task, predictions, seen, grid in tasks:
        predictions = predictions.astype(np.int64)
        left_paid = count_groups(keys[seen, 0], labels[seen], len(left))
        right_paid = count_groups(keys[seen, 1], labels[seen], len(right))
        unknown = np.flatnonzero(~seen)
        inferred, beta = closure(keys[unknown], left - left_paid, right - right_paid)
        fixed = np.full(len(keys), -1, dtype=np.int64)
        fixed[seen] = labels[seen]
        fixed[unknown] = inferred
        known_pos = fixed == 1
        residual = np.flatnonzero(fixed == -1)
        residual_keys = keys[residual]
        sub_left = left - count_groups(
            keys[known_pos, 0], np.ones(sum(known_pos)), len(left)
        )
        sub_right = right - count_groups(
            keys[known_pos, 1], np.ones(sum(known_pos)), len(right)
        )
        known_tp = predictions[known_pos].sum(axis=0)
        total_alarms = predictions.sum(axis=0)
        sub_predictions = predictions[residual]
        limits = (
            np.array(
                [
                    marginal(residual_keys, sub_left, sub_right, z)
                    for z in sub_predictions.T
                ],
                dtype=np.int64,
            )
            + known_tp[:, None]
        )
        support = {
            "task": task,
            "paid": int(seen.sum()),
            "inferred": int((inferred >= 0).sum()),
            "residual": len(residual),
            "beta": beta,
        }
        supports.append(support)
        pair_cache = {}

        for i, rate in enumerate(grid):
            gamma, epsilon, eta = map(Fraction, rate)
            f, h = floor(epsilon * N), floor(eta * P)
            tau = np.maximum(ceil(gamma * P), total_alarms - f)
            robust = np.flatnonzero(limits[:, 0] >= tau).tolist()
            possible = np.flatnonzero(limits[:, 1] >= tau).tolist()
            comparisons = []
            for q in robust:
                for p in possible:
                    if p == q:
                        continue
                    key = p, q
                    if key not in pair_cache:
                        pair_cache[key] = (
                            Pair.create(
                                np.c_[
                                    residual_keys,
                                    sub_predictions[:, p],
                                    sub_predictions[:, q],
                                ],
                                sub_left,
                                sub_right,
                            ),
                            {},
                        )
                    pair, solutions = pair_cache[key]
                    target = int(tau[p] - known_tp[p])
                    h_relative = h - int(known_tp[p] - known_tp[q])
                    row = judge(pair, target, h_relative, method, solutions)
                    row |= {"p": p, "q": q, "threshold": int(tau[p]), "h": h}
                    offset = int(known_tp[p] - known_tp[q])
                    for field in ("gap", "upper"):
                        if field in row:
                            row[field] += offset
                    if row.get("cycle") is not None:
                        row["cycle"] = row["cycle"] | {
                            "lp_primal": str(
                                Fraction(row["cycle"]["lp_primal"]) + offset
                            ),
                            "recovered_gap": row["cycle"]["recovered_gap"] + offset,
                        }
                    if "rows" in row:
                        chosen = row.pop("rows")
                        witness_key = f"{task}:{p}:{q}:{target}:{row['step']}"
                        if witness_key not in witnesses:
                            witnesses[witness_key] = {
                                "task": task,
                                "p": p,
                                "q": q,
                                "threshold": int(tau[p]),
                                "gap": row["gap"],
                                "positive_row_ids": raw["row_ids"][
                                    np.sort(
                                        np.r_[
                                            np.flatnonzero(known_pos), residual[chosen]
                                        ]
                                    )
                                ].tolist(),
                            }
                        row["witness"] = witness_key
                    totals[row["step"]] += 1
                    if row.get("new_solve"):
                        totals["actual_milp_calls"] += 1
                    if row.get("floor_exact"):
                        totals["cycle_exact_values"] += 1
                    comparisons.append(row)
                    if stop_after_refutation and row["refutes"]:
                        break

            answers = {
                stage: screen_answers(robust, possible, comparisons, last)
                for last, stage in enumerate(STAGES)
            }
            assert not answers["complete"]["undecided"]
            for stage, answer in answers.items():
                totals[f"{stage}_{answer['state']}"] += 1
            totals["quality_queries"] += len(robust)
            totals["eligible_comparisons"] += len(comparisons)
            totals["unique_pair_count"] += len(
                {(row["p"], row["q"]) for row in comparisons}
            )
            results.append(
                {
                    "task": task,
                    "rate_index": i,
                    "rates": rate,
                    "h": h,
                    "f": f,
                    "robust": robust,
                    "possible": possible,
                    "tau": tau.tolist(),
                    "marginal_tp": limits.tolist(),
                    "answers": answers,
                    "comparisons": comparisons,
                }
            )
        totals["distinct_prefix_pairs"] += len(pair_cache)
        totals["distinct_lp_calls"] += sum(
            sum(isinstance(key, tuple) and key[0] == "lp" for key in solutions)
            for _, solutions in pair_cache.values()
        )

    return {
        "counts": dict(totals),
        "cells": results,
        "supports": supports,
        "witnesses": witnesses,
    }


def validate(raw, tasks, report):
    """Check each returned positive-row list against both margins, disclosures, gate and gap."""
    index_of = {row: i for i, row in enumerate(raw["row_ids"].tolist())}
    spec = {task: (z, seen) for task, z, seen, _ in tasks}
    checked = {}
    if len(index_of) != len(raw["row_ids"]):
        raise ValueError("Physical row IDs must be unique")
    for key, record in report["witnesses"].items():
        z, seen = spec[record["task"]]
        y = np.zeros(len(raw["labels"]), dtype=np.int64)
        positives = record["positive_row_ids"]
        if len(positives) != len(set(positives)) or len(positives) != int(
            np.sum(raw["left_counts"])
        ):
            raise ValueError(f"{key}: incorrect number of distinct positive rows")
        y[[index_of[row] for row in positives]] = 1
        if not np.array_equal(y[seen], raw["labels"][seen]):
            raise ValueError(f"{key}: a disclosed label changed")
        for side, name in enumerate(("left_counts", "right_counts")):
            actual = count_groups(raw["x"][:, side], y, len(raw[name]))
            if not np.array_equal(actual, raw[name]):
                raise ValueError(f"{key}: incompatible with {name}")
        p, q = record["p"], record["q"]
        tp_p, tp_q = int(z[:, p] @ y), int(z[:, q] @ y)
        if tp_p < record["threshold"] or tp_p - tp_q != record["gap"]:
            raise ValueError(f"{key}: witness fails its gate or reported advantage")
        checked[key] = tp_p, tp_p - tp_q
    for item in report["cells"]:
        for row in item["comparisons"]:
            if row["refutes"] and "witness" not in row:
                raise ValueError("A strict refutation requires a row witness")
            if "witness" in row:
                key = row["witness"]
                witness = report["witnesses"][key]
                if (witness["task"], witness["p"], witness["q"]) != (
                    item["task"],
                    row["p"],
                    row["q"],
                ):
                    raise ValueError(
                        f"{key}: witness belongs to a different release or policy pair"
                    )
                tp, gap = checked[key]
                if (
                    tp < row["threshold"]
                    or gap != row["gap"]
                    or (gap > row["h"]) != row["refutes"]
                ):
                    raise ValueError(f"{key}: witness disagrees with the menu decision")
