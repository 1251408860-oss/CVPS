"""Compare count-state DP and grouped MILP after identical screens."""

import argparse
import json
import os
import warnings
from dataclasses import asdict
from statistics import median
from time import perf_counter

# The published runs use one solver thread per method.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

from scipy.optimize import Bounds, milp

from countviews.quota import prepare, solve

from .compare import grouped_milp, grouped_model, screen
from .instances import cover_instances, width_instances


def run(instance, index, repeats, seconds):
    start = perf_counter()
    plan = prepare(instance.catalog)
    model = grouped_model(plan, instance.gate)
    setup_ms = 1000 * (perf_counter() - start)
    start = perf_counter()
    common = screen(instance, plan, model)
    screen_ms = 1000 * (perf_counter() - start)
    report = {
        "instance": instance.name,
        "rows": len(instance.catalog.rows),
        "kappa": plan.kappa,
        "s": plan.s,
        "reference_gap": instance.optimum,
        "setup_ms": setup_ms,
        "screen_ms": screen_ms,
        "screen": common,
        "runs": [],
    }
    if common["stage"] != "fallback":
        return report
    for rep in range(repeats):
        methods = ("dp", "milp") if (index + rep) % 2 == 0 else ("milp", "dp")
        for method in methods:
            start = perf_counter()
            if method == "dp":
                answer = solve(plan, instance.gate, seconds=seconds)
                duration = 1000 * (perf_counter() - start)
                result = asdict(answer)
            else:
                result = grouped_milp(plan, instance.gate, model, seconds)
                duration = 1000 * (perf_counter() - start)
            if (
                result["rows"] is not None
                and instance.catalog.score(result["rows"], instance.gate)
                != result["gap"]
            ):
                raise ValueError(f"{instance.name}: invalid row witness")
            if result["status"] == "optimal":
                if result["rows"] is None or result["gap"] != instance.optimum:
                    raise ValueError(
                        f"{instance.name}: objective differs from the independent reference"
                    )
            elif result["status"] != "timeout":
                raise ValueError(f"{instance.name}: unexpected {result['status']}")
            report["runs"].append(
                dict(result, method=method, repetition=rep, ms=duration)
            )
    return report


def print_summary(report):
    print(
        f"{report['instance']}  kappa={report['kappa']}  s={report['s']}  "
        f"stage={report['screen']['stage']}  reference gap={report['reference_gap']}",
        flush=True,
    )
    for method in ("dp", "milp"):
        runs = [r for r in report["runs"] if r["method"] == method]
        if not runs:
            continue
        complete = [r for r in runs if r["status"] == "optimal"]
        details = [
            f"{len(complete)}/{len(runs)} optimal",
            f"{len(runs) - len(complete)} timeouts",
        ]
        if len(complete) == len(runs):
            details.append(f"median {median(r['ms'] for r in runs):.1f} ms")
            if method == "dp":
                details.append(
                    f"{complete[0]['total_entries']:,} entries across subtree tables"
                )
        print(f"  {method}: " + ", ".join(details), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("all", "width", "cover"), default="all")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--seconds", type=float, default=3, help="per-fallback time budget"
    )
    parser.add_argument(
        "--json", action="store_true", help="print every run including positive row IDs"
    )
    args = parser.parse_args()
    if args.repetitions < 1 or not args.seconds > 0:
        parser.error("--repetitions and --seconds must be positive")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        milp([1.0], integrality=[1], bounds=Bounds(0, 1), options={"threads": 1})
    cases = []
    if args.family in ("width", "all"):
        cases.extend(enumerate(width_instances()))
    if args.family in ("cover", "all"):
        cases.extend(enumerate(cover_instances(), start=5))
    records = []
    for index, instance in cases:
        report = run(instance, index, args.repetitions, args.seconds)
        if args.json:
            records.append(report)
        else:
            print_summary(report)
    if args.json:
        print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
