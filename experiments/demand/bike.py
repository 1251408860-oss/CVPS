"""Fit the Bike Sharing policies, construct the releases, and check conditional values."""

from fractions import Fraction
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .cycles import controls, public_supports
from .sources import check_arrays, csv_columns, require

FEATURES = [
    "hr",
    "mnth",
    "weekday",
    "holiday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]
CALIBRATION = ("0", "1/1000", "1/100", "1/40", "1/20", "1/10")
PREFIXES = ("0", "1/100", "1/20", "1/10", "1/4", "1/2", "3/4", "9/10")
PRIMARY = [["4/5", "1/1000", "1/1000"]] + [
    list(rate)
    for rate in product(
        ("7/10", "4/5", "9/10"), ("1/100", "1/40", "1/20", "1/10"), ("0", "1/100")
    )
]
OPERATING = [
    list(rate)
    for rate in product(
        ("1/4", "1/2", "7/10"), ("3/20", "1/4", "2/5", "11/20"), ("0", "1/100")
    )
]


def fitted_scores(table, fit_rows, fit_labels):
    calendar = np.column_stack(
        (
            np.eye(24)[table["hr"]],
            np.eye(12)[table["mnth"] - 1],
            np.eye(7)[table["weekday"]],
            table[["holiday", "workingday"]].to_numpy(),
        )
    )
    weather = table[["temp", "atemp", "hum", "windspeed", "weathersit"]].to_numpy()
    models = [
        (
            "calendar_weather_logistic",
            np.c_[calendar, weather],
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, max_iter=2000, random_state=1729),
            ),
        ),
        (
            "raw_weather_calendar_extra_trees",
            table[FEATURES].to_numpy(),
            ExtraTreesClassifier(
                n_estimators=96,
                max_depth=10,
                min_samples_leaf=4,
                random_state=1729,
                n_jobs=1,
            ),
        ),
        (
            "calendar_only_linear_svm",
            calendar,
            make_pipeline(
                StandardScaler(), LinearSVC(C=1, max_iter=20000, random_state=1729)
            ),
        ),
    ]
    with threadpool_limits(limits=1):
        for name, features, model in models:
            model.fit(features[fit_rows], fit_labels)
            if hasattr(model, "decision_function"):
                yield name, model.decision_function(features)
            else:
                yield name, model.predict_proba(features)[:, 1]


def fit_public(archive):
    """Train and calibrate on pre-July 2012 counts; score the holdout using covariates."""
    table = csv_columns(archive, "hour.csv", usecols=["instant", "dteday", *FEATURES])
    date = pd.to_datetime(table["dteday"], format="%Y-%m-%d")
    stamp = date + pd.to_timedelta(table["hr"], unit="h")
    require(
        stamp.is_monotonic_increasing and stamp.is_unique,
        "The hourly row order changed.",
    )
    fit = (date < "2012-01-01").to_numpy()
    cal = ((date >= "2012-01-01") & (date < "2012-07-01")).to_numpy()
    held = ~(fit | cal)
    counts = csv_columns(
        archive, "hour.csv", usecols=["cnt"], nrows=int((fit | cal).sum())
    )["cnt"].to_numpy()
    cutoff = int(np.quantile(counts[: fit.sum()], 0.8, method="higher"))
    y_fit, y_cal = counts[: fit.sum()] >= cutoff, counts[fit.sum() :] >= cutoff

    slots, columns, scores = [], [], {}
    for family, score in fitted_scores(table, fit, y_fit):
        negatives = np.sort(score[cal][~y_cal])[::-1]
        scores[family] = score[held]
        for fraction in CALIBRATION:
            budget = int(Fraction(fraction) * len(negatives))
            boundary = float(negatives[budget])
            alarms = score[cal] > boundary
            slots.append(
                {
                    "score": family,
                    "target": fraction,
                    "threshold": boundary,
                    "calibration_tp": int((alarms & y_cal).sum()),
                    "calibration_fp": int((alarms & ~y_cal).sum()),
                }
            )
            columns.append(score[held] > boundary)
    eligible = [i for i, slot in enumerate(slots) if slot["target"] == "1/20"]
    anchor = max(eligible, key=lambda i: (slots[i]["calibration_tp"], -i))
    original = np.array(columns, dtype=np.uint8).T
    _, first = np.unique(original.T, axis=0, return_index=True)
    first = np.sort(first)
    masks = original[:, first]
    months, left = np.unique(
        date[held].to_numpy(dtype="datetime64[M]"), return_inverse=True
    )
    _, right = np.unique(
        table["hr"].to_numpy(dtype=int)[held] // 3, return_inverse=True
    )
    score = scores[slots[anchor]["score"]]
    public = {
        "x": np.column_stack((left, right)),
        "predictions": masks,
        "prefix_order": np.lexsort((np.arange(len(left)), -score)),
        "prefix_lengths": np.array([int(Fraction(v) * len(left)) for v in PREFIXES]),
        "row_ids": table["instant"].to_numpy()[held],
        "source_rows": np.flatnonzero(held),
    }
    check_arrays(
        public,
        "99a97f71b2378cd2f58fa7ce0bbfd4ed271ea2a0ce8468568c39927233014ecb",
        "Bike masks and prefixes",
    )
    supports = public_supports(left, right, score, masks)
    definition = {
        "positive_cutoff": cutoff,
        "months": months.astype(str).tolist(),
        "prefix_lengths": public["prefix_lengths"].tolist(),
        "anchor_score": slots[anchor]["score"],
        "policies": [dict(policy=i, **slots[k]) for i, k in enumerate(first)],
    }
    return public, supports, definition


def load(archive):
    public, supports, definition = fit_public(archive)
    observed = csv_columns(archive, "hour.csv", usecols=["cnt"])["cnt"].to_numpy()
    labels = (observed[public["source_rows"]] >= definition["positive_cutoff"]).astype(
        np.uint8
    )
    keys = public["x"]
    require(
        len(labels) == 4376
        and labels.sum() == 1948
        and definition["positive_cutoff"] == 243,
        "The chronological Bike split or cutoff differs from the frozen protocol.",
    )
    raw = {
        "x": keys,
        "labels": labels,
        "row_ids": public["row_ids"],
        "left_counts": np.bincount(
            keys[labels == 1, 0], minlength=int(keys[:, 0].max()) + 1
        ),
        "right_counts": np.bincount(
            keys[labels == 1, 1], minlength=int(keys[:, 1].max()) + 1
        ),
    }
    panels = {}
    for panel, grid in (("learned", PRIMARY), ("operating", OPERATING)):
        tasks = []
        for index, size in enumerate(public["prefix_lengths"]):
            seen = np.zeros(len(labels), dtype=bool)
            seen[public["prefix_order"][:size]] = True
            tasks.append((index, public["predictions"], seen, grid))
        panels[panel] = [(raw, tasks)]
    tasks, certificates = controls(raw, supports)
    panels["diagnostic"] = [(raw, tasks)]
    return panels, definition, certificates


def operating_values(raw, tasks, report):
    """Check every role-eligible comparison, including those omitted by first-refutation stopping."""
    from countviews.flow import Pair, lp

    cells = {(cell["task"], cell["rate_index"]): cell for cell in report["cells"]}
    total, flow_attained, distinct = 0, 0, 0
    exceptions = {}
    for task, predictions, seen, grid in tasks:
        known = seen & (raw["labels"] == 1)
        residual = np.flatnonzero(~seen)
        masks = predictions.astype(np.int64)
        a = masks[known].sum(axis=0)
        margins = [
            margin - np.bincount(raw["x"][known, j], minlength=len(margin))
            for j, margin in enumerate((raw["left_counts"], raw["right_counts"]))
        ]
        cache = {}
        for i in range(len(grid)):
            cell = cells[task, i]
            for q in cell["robust"]:
                for p in cell["possible"]:
                    if p == q:
                        continue
                    total += 1
                    if (p, q) not in cache:
                        pair = Pair.create(
                            np.c_[
                                raw["x"][residual],
                                masks[residual, p],
                                masks[residual, q],
                            ],
                            *margins,
                        )
                        gain, rival, _ = pair.lex_flow()
                        cache[p, q] = (pair, gain + int(a[p] - a[q]), rival + int(a[p]))
                    pair, upper, tps = cache[p, q]
                    gate = cell["tau"][p]
                    if tps >= gate:
                        flow_attained += 1
                        continue
                    key = task, p, q, gate
                    if key not in exceptions:
                        x, bound = lp(pair, gate - int(a[p]))
                        y = np.rint(x).astype(np.int64)
                        require(
                            pair.feasible(y, gate - int(a[p])),
                            "An exceptional value has no integral LP lift.",
                        )
                        rows = np.sort(
                            np.r_[
                                np.flatnonzero(known),
                                residual[pair.lift(y, gate - int(a[p]))],
                            ]
                        )
                        rival, incumbent = masks[rows][:, [p, q]].sum(axis=0)
                        gain = int(rival - incumbent)
                        for j, margin in enumerate(
                            (raw["left_counts"], raw["right_counts"])
                        ):
                            require(
                                np.array_equal(
                                    np.bincount(
                                        raw["x"][rows, j], minlength=len(margin)
                                    ),
                                    margin,
                                ),
                                "A value witness misses a released margin.",
                            )
                        require(
                            rival >= gate and gain == bound + int(a[p] - a[q]),
                            "The integral labeling does not attain the conditional LP bound.",
                        )
                        exceptions[key] = {
                            "task": task,
                            "paid": int(seen.sum()),
                            "p": p,
                            "q": q,
                            "gate": gate,
                            "unconditional": upper,
                            "conditional": gain,
                            "rate_indices": [],
                            "positive_row_ids": raw["row_ids"][rows].tolist(),
                        }
                    exceptions[key]["rate_indices"].append(i)
        distinct += len(cache)
    require(
        (total, flow_attained, distinct, len(exceptions)) == (7196, 7192, 858, 1),
        "The operating-grid pair population changed.",
    )
    special = next(iter(exceptions.values()))
    require(
        (special["unconditional"], special["conditional"]) == (-514, -515),
        "The conditional value differs from the published result.",
    )
    return {
        "eligible": total,
        "distinct_prefix_pairs": distinct,
        "flow_attained": flow_attained,
        **special,
    }
