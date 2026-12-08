# Count-View Policy Selection (CVPS)

This repository contains the implementation and experiments for **Certain Risk-Constrained Policy Selection from Count Views**. Given published positive counts and a set of alert policies, the evaluator asks whether one policy meets its risk limits and stays within the regret budget in every compatible labeling. A rival can refute it only when the same labeling both admits the rival and gives it a sufficiently large lead. Each refutation lists the positive rows of that labeling by their original IDs.

## Repository Navigation

| Component | What you can reproduce | Directory |
| --- | --- | --- |
| Evaluation algorithms | Exact conditional advantage, recovery along a fractional flow cycle, nested thresholds at zero regret, and the count-sensitive quota-tree DP | [countviews](./countviews/) |
| Demand experiments | Bike Sharing and Seoul menus, the eight-arc comparisons, integer fallback counts, and end-to-end times | [experiments/demand](./experiments/demand/README.md) |
| Camera and room replays | The effect of restricting rivals on Snapshot Serengeti and the residual intersection graphs on Room Occupancy | [experiments/camera_room](./experiments/camera_room/README.md) |
| Count-state experiments | DP and grouped MILP on the fixed-crossing sweep and the six exact-cover instances | [experiments/count_dp](./experiments/count_dp/README.md) |
| Structural checks | Enumeration of small releases and matchings, the sharp rounding loss, and the zero-regret threshold algorithm | [checks](./checks/) |

## Environment

The experiments use CPU solvers. NetworkX supplies integral min-cost flows and SciPy supplies the HiGHS LP and MILP solvers. The demand and room experiments also use scikit-learn to refit the registered scoring rules. The published runs used Python 3.12.10. The exact Python package versions are in [requirements.txt](./requirements.txt).

## Data Access

The demand runner downloads the original UCI Bike Sharing and Seoul Bike Sharing Demand archives into the local data cache. The room runner can download its UCI archive or read a local copy. Each runner checks the source archive's SHA-256 digest. The experiment guides give the official dataset links, attribution and offline commands.

The eight Snapshot Serengeti ledgers in [camera_room/inputs](./experiments/camera_room/inputs/) contain the study-specific alerts, count margins and disclosure orders needed for replay. The structural checks and count-state experiments generate their own inputs and run offline.

## Quick Installation

From the repository root, install the pinned dependencies and run the structural checks.

```sh
python -m pip install -r requirements.txt
python -m checks
```

## Reproduce the Experiments

The shortest route to the main experimental result is the controlled Bike panel.

```sh
python -m experiments.demand --panel diagnostic
```

All three methods return 32 certain menus and 16 pending menus. Direct grouped MILP makes 48 integer calls. Adding the conditional LP and modular tests leaves 32 calls. Recovering the integer cycle endpoint reduces that count to 16.

The following commands run all three experiments. The demand timing mode uses twelve repetitions per Bike panel and six for Seoul. Its output includes the measured times, named policy sets and row-level witnesses.

```sh
python -m experiments.demand --timing
python -m experiments.camera_room --output runs/camera-room.json
python -m experiments.count_dp
```

## Evaluate a Single Comparison

Two sites and two seasons each contain one positive row. The rival alerts on the first three rows and needs two true positives. Row IDs in the result refer to the supplied table, even when the solver groups rows internally.

```python
from countviews import pair_value

result = pair_value(
    blocks=[(0, 0), (0, 1), (1, 0), (1, 1)],
    left_counts=[1, 1],
    right_counts=[1, 1],
    alerts=[(1, 0), (1, 1), (1, 1), (0, 0)],
    observed=[-1, -1, -1, -1],
    row_ids=["A-1", "A-2", "B-1", "B-2"],
    rival_threshold=2,
)
assert result["advantage"] == 0
assert result["positive_row_ids"] == ["A-2", "B-1"]
```

Each alert pair lists the rival first and the incumbent second. An observed label of -1 denotes an undisclosed row. The returned advantage is the largest admissible difference in true positives. On a consistent release, the function returns Python's `None` if the rival cannot meet its gate.
