# Demand experiments

Run the following commands from the repository root with the project dependencies installed. The default run rebuilds the releases and evaluates every registered menu under all three methods. The timing run repeats each Bike panel twelve times and the Seoul panel six times.

```sh
python -m experiments.demand
python -m experiments.demand --timing
python -m experiments.demand --timing --verify-only
```

Choose one panel with `--panel learned`, `operating`, `diagnostic` or `seoul`. `--panel bike` runs the first three. Use `--data-dir DIR` for a different UCI cache and `--output DIR` for results. The default cache is `data/demand`. For offline use, put the official Bike and Seoul downloads there as `uci275.zip` and `uci560.zip`. The loader checks the source SHA-256 before reading either archive.

| Panel | Public count partitions | Menus | Exact result | Grouped MILP calls in flow / screened / cycle order |
| --- | --- | ---: | --- | --- |
| Bike primary grid | Calendar month and three-hour band | 200 | 6 certain, 130 infeasible, 64 pending | 0 / 0 / 0 |
| Bike operating grid | Same release and predictions | 192 | 72 certain, 120 pending | 0 / 0 / 0 |
| Bike controlled comparisons | Same margins, sixteen selected eight-cycles | 48 | 32 certain, 16 pending | 48 / 32 / 16 |
| Seoul weekly grid | Weekday and clock hour | 1,404 | 1,248 certain, 156 infeasible | 0 / 0 / 0 |

## From hourly records to menus

Bike Sharing uses 2011 for fitting, January–June 2012 for calibration and July–December 2012 for evaluation. An hour with at least 243 rentals is positive. This cutoff is the higher empirical 80th percentile in the fitting split. A logistic model, an extra-trees model and a linear SVM each contribute six calibrated thresholds. The calibration split also selects the score used to order disclosures. The primary grid was fixed before reading the held-out outcomes. The secondary grid was registered after the primary result and reuses its 4,376 held-out hours.

The controlled Bike comparison selects its sixteen supports from public row occupancy, score ranks and alert masks. Every retained cell contributes 24 rows. The curator reveals the complement. Each support gives three two-policy menus with specified gains on an alternating exchange. Their conditional integer optima are respectively 1, 0 and 0. The code checks the learned masks, disclosure order, selected supports and constructed menus against content digests of the frozen inputs.

Seoul uses the weekday hours beginning at 07, 08, 09, 17, 18 and 19. The ten busiest hours in each complete week are positive, with ties resolved chronologically. Three models fit 39 weeks before September 2018. Each model alerts on its top 6, 10 or 14 hours in each of the 13 held-out weeks. The risk grid crosses minimum TP counts of 5, 7 or 9 with FP budgets of 2, 3, 4, 5, 6 or 8 and regret budgets of 0 or 1. Prefixes disclose 0, 10 or 20 hours in decreasing calendar-and-weather logistic score.

## Reading and checking a run

Each panel writes one compressed JSON file under `runs/demand/quick` or `runs/demand/timing`. `summary.methods` gives menu states, eligible and visited comparisons, solver calls and median seconds. `timings` lists the measurements in execution order. `flow-milp` sends unresolved comparisons directly to grouped MILP. `base` adds the conditional LP, integral lift and modular screen. `cycle` recovers the admissible endpoint before the modular screen. The timed region begins with prepared arrays and includes grouping, first-refutation stopping and construction of row witnesses. Each invocation starts with fresh solver caches. The full run balances all six method orders on one worker with one solver thread.

`records[method]` contains one ledger for Bike or thirteen for Seoul. In each ledger, `cells` stores the policy IDs, marginal TP ranges, pair decisions and the certain set for each prefix and risk setting. `witnesses` identifies positive rows by the Bike source `instant` or the zero-based Seoul CSV data row. Bike diagnostic slot 0 is the rival and slot 1 the incumbent. `definition.policies` describes the learned policy slots.

Every run checks the complete named answers against frozen answer digests and validates returned labelings on the original rows. `checks.vertices` gives the 48 rational LP certificates and admissible integer endpoints for the controlled comparisons. `checks.conditional_value` gives the operating-grid query where the gate lowers the optimum from −514 to −515. `checks.worlds_by_week` enumerates Seoul labelings and permits direct inspection of the four ambiguous hours in the week of 3 September. `--verify-only` rebuilds the releases, validates the saved reports and recomputes these checks.

## Data credits

Hadi Fanaee-T supplied *Bike Sharing* in 2013. Sathishkumar Veerappampalayam Easwaramoorthy supplied *Seoul Bike Sharing Demand* in 2020. Both datasets are distributed by UCI under CC BY 4.0. This experiment derives labels, count partitions, disclosure orders and policy masks from their hourly records. [Bike Sharing](https://doi.org/10.24432/C5W894) · [Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
