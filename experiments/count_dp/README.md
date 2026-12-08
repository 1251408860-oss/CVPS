# Count-sensitive exact evaluation

Run the appendix comparison from the repository root.

```sh
python -m experiments.count_dp
```

The default runs both families, with three repetitions and a three-second budget for each fallback. These commands select one family or export all measured times and zero-based positive row IDs for each returned witness.

```sh
python -m experiments.count_dp --family width
python -m experiments.count_dp --family cover --repetitions 1
python -m experiments.count_dp --json > count-dp-runs.json
```

The width sweep fixes the same 1,536 rows and twelve crossing views. Each side view gets the same odd quota, drawn from 1, 3, 7, 15 and 31. A triangle can place at most the floor of half its total vertex degree on edges. The four triangles attain this limit independently, giving the reference gap `4 * ((3 * b) // 2)`.

The second family uses 24, 36 or 48 vertices and the respective seeds 74001, 74003 and 74005. Six shuffled partitions generate the initial triples. Degree-preserving switches either protect the first partition or operate on every triple. One auxiliary pair per vertex supplies a feasible labeling. Admitting the rival forces every auxiliary pair onto its inactive row, leaving an exact triple cover. An independent minimum-incidence search computes the best such cover using the alert bits of the two rows of each triple.

Both fallbacks receive the same problem after lexicographic flow, a conditional LP with a rational dual bound, an integral lift when available, and checks modulo 2, 3, 5 and 7. The order of DP and MILP alternates across cases and repetitions. Grouping, decomposition and screening are timed separately. Fallback time includes optimization and row reconstruction. Every returned labeling is checked against the original tree quotas, exceptional counts and rival gate. Only complete runs contribute a median in the text report.

`total_entries` sums the number of retained keys across all subtree tables. `peak_entries` is the largest single table. For a timeout, these counters report work through the last deadline check. Exact witness rows can differ when several labelings attain the same score.

## Use the DP on a count catalog

```python
from countviews.quota import CountCatalog, CountRow, Quota, prepare, solve

# Each of the two blocks has one positive. The crossing view covers rows 0 and 2.
tree = (Quota(None, 2, 2), Quota(0, 1, 1), Quota(0, 1, 1))
rows = (
    CountRow(1, 1, 0, 1),
    CountRow(1, 1, 1, 0),
    CountRow(2, 1, 1, 1),
    CountRow(2, 0, 0, 0),
)
catalog = CountCatalog(tree, rows, extra_bounds=((1, 1),))
plan = prepare(catalog)
answer = solve(plan, gate=2)
assert answer.status == "optimal"
assert answer.gap == catalog.score(answer.rows, gate=2) == 0
```

`CountRow(node, rival, incumbent, memberships)` records both alerts and a bit mask for the extra views. Tree nodes precede their children. An arbitrary catalog can put every row at the root and encode every view in the mask. Its gate and advantage are residual counts on the unknown rows. A solver call without a time budget finishes the exact evaluation.
