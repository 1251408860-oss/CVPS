"""Evaluate the registered site-by-season menus and the robust-rivals comparison."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from countviews.menu import replay_panel, validate

from .support import remaining_support

INPUTS = Path(__file__).parent / "inputs"


def replay_camera():
    protocol = json.loads((INPUTS / "camera_protocol.json").read_text(encoding="utf-8"))
    rates = [
        protocol[field] for field in ("recall", "false_positive_rate", "regret_rate")
    ]
    records = []
    stage_counts = Counter()

    for entry in protocol["ledgers"]:
        path = INPUTS / (entry["ledger"] + ".npz")
        if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Camera inputs changed for {entry['ledger']}")
        with np.load(path, allow_pickle=False) as archive:
            groups = archive["groups"].astype(np.int64)
            labels = archive["labels"].astype(np.int64)
            alerts = archive["alerts"].astype(np.int64)
            order = archive["disclosure_order"].astype(np.int64)
            left = archive["site_margin"].astype(np.int64)
            right = archive["season_margin"].astype(np.int64)

        slots = entry["slot_ids"]
        raw = {
            "x": groups,
            "labels": labels,
            "row_ids": np.arange(len(labels)),
            "left_counts": left,
            "right_counts": right,
        }
        tasks = []
        for prefix in entry["prefixes"]:
            seen = np.zeros(len(labels), dtype=bool)
            seen[order[:prefix]] = True
            tasks.append((prefix, alerts, seen, [rates]))

        report = replay_panel(raw, tasks, "cycle", stop_after_refutation=False)
        validate(raw, tasks, report)
        observed_tp = labels @ alerts
        for cell, (prefix, _, seen, _) in zip(report["cells"], tasks, strict=True):
            comparisons = cell["comparisons"]
            stage_counts.update(pair["step"] for pair in comparisons)
            robust = set(cell["robust"])
            refuted_by_robust = {
                p["q"] for p in comparisons if p["refutes"] and p["p"] in robust
            }
            restricted = sorted(robust - refuted_by_robust)
            exact = cell["answers"]["complete"]

            # Evaluate the restricted rule's returns on the recorded labeling.
            # All row labels are available only for this retrospective score.
            gains = []
            if restricted:
                best = int(observed_tp[observed_tp >= cell["tau"]].max())
                gains = [best - int(observed_tp[q]) for q in restricted]
            only_restricted = exact["state"] == "Pending" and bool(restricted)
            records.append(
                {
                    "ledger": entry["ledger"],
                    "prefix": prefix,
                    "h": cell["h"],
                    "eligible_comparisons": len(comparisons),
                    "exact_state": exact["state"],
                    "certain_slots": [slots[q] for q in exact["certain"]],
                    "robust_rivals_only_slots": [slots[q] for q in restricted],
                    "observed_regrets_in_return_order": gains,
                    "restricted_returns_while_exact_pending": only_restricted,
                    "all_these_returns_exceed_observed_tolerance": (
                        only_restricted and all(gap > cell["h"] for gap in gains)
                    ),
                    **remaining_support(groups, left, right, seen, labels[seen]),
                }
            )

    summary = {
        "ledgers": len(protocol["ledgers"]),
        "prefixes": len(records),
        "eligible_comparisons": sum(stage_counts.values()),
        "decisions_by_stage": dict(stage_counts),
        "restricted_returns_while_exact_pending": sum(
            item["restricted_returns_while_exact_pending"] for item in records
        ),
        "all_these_returns_exceed_observed_tolerance": sum(
            item["all_these_returns_exceed_observed_tolerance"] for item in records
        ),
        "circumference_histogram": dict(
            Counter(item["circumference"] for item in records)
        ),
    }
    return {"summary": summary, "prefixes": records}
