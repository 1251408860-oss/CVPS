"""Run the structural checks on small releases and exact matching instances."""

import json

from . import cycle_bounds, exact_matching, flow, interval_cycles, thresholds


def main():
    for suite in (flow, cycle_bounds, interval_cycles, thresholds, exact_matching):
        print(suite.__name__, flush=True)
        print(json.dumps(suite.run(), indent=2), flush=True)


if __name__ == "__main__":
    main()
