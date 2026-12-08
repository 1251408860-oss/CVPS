# Camera and room replays

Run from the repository root. The default command evaluates both datasets and prints a summary. Add `--output` to write per-prefix results, including a longest cycle whenever the residual support contains one.

```console
python -m experiments.camera_room --dataset camera
python -m experiments.camera_room --output runs/camera-room.json
python -m experiments.camera_room --dataset room --room-zip /path/to/uci864.zip
```

## Snapshot Serengeti

The eight study inputs cover disjoint groups of camera sites. Each row represents a capture event. The alert policies used one group of volunteer votes and the reference label used a strict majority from a separate group. The replay starts at the frozen alert bits. The supplied study inputs contain local site and season codes, labels, the two published count vectors, and the physical row order from the original site-based disclosure procedure. The protocol lists the registered prefixes, risk rates, original policy slot IDs and an input digest for each group. The camera replay runs offline.

At each prefix the evaluator tests every ordered pair of a robust incumbent and a distinct possible rival. It checks every returned refuting labeling against the released counts and disclosed replies. The restricted rule then considers only the pairs whose rival is robust. For prefixes in which this rule returns a policy while exact evaluation is pending, the program measures regret against the best feasible policy on the recorded labels.

Alexandra Swanson, Margaret Kosmala, Chris Lintott, Robert Simpson, Arfon Smith and Craig Packer released the camera classifications and metadata on Dryad under CC0. The coded groups and labels are derived data. The alert bits and disclosure order are study-specific. [Dryad dataset](https://doi.org/10.5061/dryad.5pt92) · [Data paper](https://doi.org/10.1038/sdata.2015.26) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

## Room Occupancy Estimation

The program reads the original UCI ZIP and verifies its SHA-256 digest. Without `--room-zip` it downloads the archive in memory. It refits the registered logistic disclosure score on 22 December 2017. The following day served for calibration. Readings on the five remaining dates form the test table. Descending score and original row index determine the disclosure order. The full permutation is checked against its frozen digest before constructing the release.

The positive label means that the room contains at least one person. The published margins are counts by date and by four-hour clock interval. For each registered prefix, row-level inference removes every label forced by the counts and replies. The remaining occupied intersections form the graph used for the forest check.

Adarsh Pal Singh and Sachin Chaudhari released these measurements through the UCI Machine Learning Repository under CC BY 4.0. The program derives the binary labels, date and time groups, and score order from their table. [UCI dataset](https://doi.org/10.24432/C5P605) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
