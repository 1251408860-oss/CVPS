"""Run or verify the Bike and Seoul policy-selection experiments."""

import argparse
import gc
import gzip
import json
from collections import Counter
from io import TextIOWrapper
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

from threadpoolctl import threadpool_limits

from countviews.menu import METHODS, STAGES, replay_panel, validate

from . import bike, seoul
from .cycles import verify_vertices
from .sources import dataset, json_digest, require

ORDERS = (
    ("flow-milp", "base", "cycle"),
    ("cycle", "base", "flow-milp"),
    ("base", "cycle", "flow-milp"),
    ("flow-milp", "cycle", "base"),
    ("cycle", "flow-milp", "base"),
    ("base", "flow-milp", "cycle"),
)
ANSWER_DIGESTS = {
    "learned": "3d4443401ab72ccfa4499f23fa4a8656e9266a48ae704bd56bd30492d1a40f4c",
    "operating": "ebd0b595073cf4418caf2bd4871e7dba1cdb962189724e74c5f09d2790ea67f1",
    "diagnostic": "df2282dd6cb20420a907c83e931c398f73d46f5880f6fe2f827478c0a88ecb34",
    "seoul": "0d3c314e36e0e1eee281fc1fd165b2d2a0c253656f026b3e16cc4fdc7f5f48d8",
}


def warm_up(raw, tasks):
    for method in METHODS:
        replay_panel(raw, tasks, method, stop_after_refutation=True)


def measure(ledgers, rounds):
    records, timings = {}, []
    for repeat in range(rounds):
        for method in ORDERS[repeat % len(ORDERS)]:
            gc.collect()
            start = perf_counter()
            run = [
                replay_panel(raw, tasks, method, stop_after_refutation=True)
                for raw, tasks in ledgers
            ]
            elapsed = perf_counter() - start
            timings.append({"repeat": repeat + 1, "method": method, "seconds": elapsed})
            if method in records:
                require(
                    records[method] == run,
                    f"Answers or witnesses changed in repeat {repeat + 1}.",
                )
            else:
                records[method] = run
    return records, timings


def summarize(name, ledgers, records, timings, rounds):
    expected_order = [
        (i + 1, method) for i in range(rounds) for method in ORDERS[i % len(ORDERS)]
    ]
    require(
        [(r["repeat"], r["method"]) for r in timings] == expected_order
        and all(isfinite(r["seconds"]) and r["seconds"] >= 0 for r in timings),
        "Invalid timing schedule.",
    )
    summaries = {}
    for method in METHODS:
        counts, states, decisions = Counter(), Counter(), Counter()
        stage_states = {stage: Counter() for stage in STAGES}
        answer_rows = []
        eligible, witnesses = 0, 0
        for (raw, tasks), report in zip(ledgers, records[method], strict=True):
            validate(raw, tasks, report)
            counts.update(report["counts"])
            witnesses += len(report["witnesses"])
            for cell in report["cells"]:
                answer = cell["answers"]["complete"]
                require(
                    not answer["undecided"],
                    "An exact evaluator left an open incumbent.",
                )
                states[answer["state"]] += 1
                eligible += len(cell["robust"]) * (len(cell["possible"]) - 1)
                decisions.update(row["step"] for row in cell["comparisons"])
                for stage in STAGES:
                    interim = cell["answers"][stage]
                    stage_states[stage][
                        "Open" if interim["undecided"] else interim["state"]
                    ] += 1
                answer_rows.append(
                    [
                        cell["task"],
                        cell["rate_index"],
                        answer["state"],
                        answer["certain"],
                    ]
                )
        require(
            json_digest(answer_rows) == ANSWER_DIGESTS[name],
            f"{name}/{method}: named policy sets changed.",
        )
        summaries[method] = {
            "menus": len(answer_rows),
            "states": dict(states),
            "eligible_pairs": eligible,
            "comparisons_examined": counts["eligible_comparisons"],
            "decisions": dict(decisions),
            "menus_after_stage": {stage: dict(n) for stage, n in stage_states.items()},
            "distinct_prefix_pairs_visited": counts["distinct_prefix_pairs"],
            "milp_calls": counts["actual_milp_calls"],
            "witnesses": witnesses,
            "median_seconds": median(
                t["seconds"] for t in timings if t["method"] == method
            ),
        }
    if name == "diagnostic":
        require(
            [summaries[m]["milp_calls"] for m in METHODS] == [48, 32, 16],
            "A controlled comparison reached a different integer fallback stage.",
        )
    paired = {
        method: [t["seconds"] for t in timings if t["method"] == method]
        for method in ("base", "cycle")
    }
    savings = [a - b for a, b in zip(paired["base"], paired["cycle"], strict=True)]
    return {"methods": summaries, "median_paired_seconds_saved": median(savings)}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", delete=False
    ) as output:
        temporary = Path(output.name)
    try:
        with (
            temporary.open("wb") as binary,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=binary, compresslevel=6, mtime=0
            ) as compressed,
            TextIOWrapper(compressed, encoding="utf-8") as stream,
        ):
            json.dump(payload, stream, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_panel(name, ledgers, definition, specs, args):
    path = args.output / f"{name}.json.gz"
    if args.verify_only:
        if not path.is_file():
            raise FileNotFoundError(
                f"No result at {path}. Run the selected panel before verifying it."
            )
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            saved = json.load(stream)
        require(
            saved["panel"] == name and saved["definition"] == definition,
            "Unexpected release or policies.",
        )
        records, times, rounds = (
            saved["records"],
            saved["timings"],
            saved["repetitions"],
        )
        require(
            rounds in {1, 6 if name == "seoul" else 12},
            "Unexpected number of repetitions.",
        )
    else:
        rounds = (6 if name == "seoul" else 12) if args.timing else 1
        records, times = measure(ledgers, rounds)
    summary = summarize(name, ledgers, records, times, rounds)
    checks = {}
    if name == "diagnostic":
        checks["vertices"] = verify_vertices(*ledgers[0], specs, records["cycle"][0])
    elif name == "operating":
        checks["conditional_value"] = bike.operating_values(
            *ledgers[0], records["cycle"][0]
        )
    elif name == "seoul":
        checks["worlds_by_week"] = seoul.verify_menus(ledgers, records["cycle"])
    if args.verify_only:
        require(
            saved["summary"] == summary and saved["checks"] == checks,
            "Stored summaries or certificates changed.",
        )
    else:
        save(
            path,
            {
                "panel": name,
                "definition": definition,
                "repetitions": rounds,
                "timings": times,
                "summary": summary,
                "records": records,
                "checks": checks,
            },
        )
    by_method = summary["methods"]
    result = by_method["cycle"]
    calls = "/".join(str(by_method[method]["milp_calls"]) for method in METHODS)
    print(
        f"{name}: {result['menus']} menus, {result['states']}, grouped MILP calls {calls}. {path}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        choices=["all", "bike", "learned", "operating", "diagnostic", "seoul"],
        default="all",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/demand"),
        help="Cache for the two official UCI ZIPs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Directory for compressed results, summaries and witnesses.",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Use the paper's 12 Bike or 6 Seoul repetitions.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check saved results against the rebuilt source releases.",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/demand") / ("timing" if args.timing else "quick")
    with threadpool_limits(limits=1):
        if args.panel != "seoul":
            panels, definition, controls = bike.load(dataset("bike", args.data_dir))
            if not args.verify_only:
                raw, tasks = panels["diagnostic"][0]
                warm_up(raw, tasks[:3])
            for name, ledgers in panels.items():
                if args.panel in ("all", "bike", name):
                    panel_definition = definition
                    if name == "diagnostic":
                        panel_definition = {
                            "positive_cutoff": definition["positive_cutoff"],
                            "months": definition["months"],
                            "policies": [
                                {"policy": 0, "role": "rival"},
                                {"policy": 1, "role": "incumbent"},
                            ],
                            "controls_per_support": 3,
                            "supports": len(controls) // 3,
                        }
                    run_panel(name, ledgers, panel_definition, controls, args)
        if args.panel in {"all", "seoul"}:
            panels, definition = seoul.load(dataset("seoul", args.data_dir))
            if not args.verify_only:
                raw, tasks = panels[0]
                warm_up(raw, tasks[:1])
            run_panel("seoul", panels, definition, None, args)


if __name__ == "__main__":
    main()
