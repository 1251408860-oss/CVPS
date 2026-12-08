"""Build the weekly Seoul release and verify its menus by enumerating compatible labels."""

from fractions import Fraction
from itertools import combinations, product
from math import ceil, floor

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .sources import check_arrays, csv_columns, require

TARGET = "Rented Bike Count"
HOURS = (7, 8, 9, 17, 18, 19)
SIZES = (6, 10, 14)
MODELS = (
    "calendar_weather_logistic",
    "calendar_weather_extra_trees",
    "weather_logistic",
)
GRID = [
    [str(Fraction(t, 10)), str(Fraction(f, 20)), str(Fraction(h, 10))]
    for t, f, h in product((5, 7, 9), (2, 3, 4, 5, 6, 8), (0, 1))
]


def peak_labels(counts, ids):
    selected = np.zeros(len(ids), dtype=np.int8)
    selected[np.lexsort((ids, -counts))[:10]] = 1
    return selected


def fit_public(archive):
    data = csv_columns(
        archive, "SeoulBikeData.csv", encoding="latin1", usecols=lambda c: c != TARGET
    )
    dates = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    hours = data["Hour"].to_numpy()
    stamps = dates + pd.to_timedelta(hours, unit="h")
    require(
        stamps.is_monotonic_increasing and stamps.is_unique,
        "The Seoul hourly row order changed.",
    )
    weekdays = dates.dt.weekday.to_numpy()
    mondays = dates - pd.to_timedelta(weekdays, unit="D")
    kept = (weekdays < 5) & np.isin(hours, HOURS)
    cutoff = pd.Timestamp("2018-09-01")
    train, test = [], []
    for monday in sorted(mondays[kept].unique()):
        ids = np.flatnonzero(kept & (mondays == monday).to_numpy())
        if len(ids) == 30:
            if dates.iloc[ids[-1]] < cutoff:
                train.append(ids)
            elif dates.iloc[ids[0]] >= cutoff:
                test.append(ids)
    require(
        len(train) == 39 and len(test) == 13,
        "Expected 39 fitting weeks and 13 evaluation weeks.",
    )
    early = int((dates < cutoff).sum())
    demand = csv_columns(
        archive, "SeoulBikeData.csv", encoding="latin1", usecols=[TARGET], nrows=early
    )
    counts = demand[TARGET].to_numpy()
    fit_ids, test_ids = np.concatenate(train), np.stack(test)
    require(
        fit_ids.max() < early <= test_ids.min(),
        "The chronological fit and test intervals overlap.",
    )
    labels = np.concatenate([peak_labels(counts[ids], ids) for ids in train])
    fields = [
        c
        for c in data
        if c.startswith(
            (
                "Temperature",
                "Humidity",
                "Wind",
                "Visibility",
                "Dew",
                "Solar",
                "Rainfall",
                "Snowfall",
            )
        )
    ]
    require(len(fields) == 8, "Expected eight weather fields.")
    weather = data[fields].to_numpy(dtype=float)
    rich = np.column_stack(
        (
            np.eye(7)[weekdays],
            np.eye(24)[hours],
            data["Holiday"] == "Holiday",
            data["Functioning Day"] == "Yes",
            weather,
        )
    )
    models = [
        (
            rich,
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, max_iter=2000, random_state=1729),
            ),
        ),
        (
            rich,
            ExtraTreesClassifier(
                n_estimators=96,
                max_depth=8,
                min_samples_leaf=4,
                random_state=1729,
                n_jobs=1,
            ),
        ),
        (
            weather,
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1, max_iter=2000, random_state=1729),
            ),
        ),
    ]
    scores = []
    with threadpool_limits(limits=1):
        for features, model in models:
            model.fit(features[fit_ids], labels)
            scores.append(
                model.predict_proba(features[test_ids.ravel()])[:, 1].reshape(
                    test_ids.shape
                )
            )
    masks, orders = [], []
    for i, ids in enumerate(test_ids):
        policies = []
        for family, values in enumerate(scores):
            ranked = np.lexsort((ids, -values[i]))
            if family == 0:
                orders.append(ranked)
            for size in SIZES:
                flags = np.zeros(30, dtype=np.int8)
                flags[ranked[:size]] = 1
                policies.append(flags)
        masks.append(np.column_stack(policies))
    public = {
        "masks": np.stack(masks),
        "orders": np.stack(orders),
        "rows": test_ids,
        "weekdays": weekdays[test_ids],
        "hours": np.searchsorted(HOURS, hours[test_ids]),
    }
    check_arrays(
        public,
        "25c40c413a1d8875db00fdcd8c44f782da00a93d7ee246747c3dd4c09aed4dbb",
        "Seoul masks and prefixes",
    )
    return public, [dates.iloc[ids[0]].date().isoformat() for ids in test]


def load(archive):
    public, weeks = fit_public(archive)
    demand = csv_columns(
        archive, "SeoulBikeData.csv", encoding="latin1", usecols=[TARGET]
    )[TARGET].to_numpy()
    panels = []
    for i, (monday, ids) in enumerate(zip(weeks, public["rows"], strict=True)):
        labels = peak_labels(demand[ids], ids)
        keys = np.column_stack((public["weekdays"][i], public["hours"][i]))
        require(
            np.array_equal(keys, list(product(range(5), range(6)))),
            "Incomplete weekly release.",
        )
        raw = {
            "x": keys,
            "labels": labels,
            "row_ids": ids,
            "left_counts": labels.reshape(5, 6).sum(axis=1),
            "right_counts": labels.reshape(5, 6).sum(axis=0),
        }
        tasks = []
        for count in (0, 10, 20):
            seen = np.zeros(30, dtype=bool)
            seen[public["orders"][i, :count]] = True
            tasks.append((f"{monday}:{count}", public["masks"][i], seen, GRID))
        panels.append((raw, tasks))
    policies = [
        {"policy": i, "score": model, "top": size}
        for i, (model, size) in enumerate(product(MODELS, SIZES))
    ]
    return panels, {
        "policies": policies,
        "test_mondays": weeks,
        "disclosure_prefixes": [0, 10, 20],
    }


def enumerate_labels(raw):
    """Enumerate 5 by 6 binary matrices using their weekday and clock-hour totals."""
    choices = [list(combinations(range(6), int(n))) for n in raw["left_counts"]]
    remaining = raw["right_counts"].copy()
    matrix = np.zeros((5, 6), dtype=np.int8)
    worlds = []

    def extend(day):
        if day == 5:
            require(
                not remaining.any(),
                "Enumeration returned a labeling with the wrong margins.",
            )
            worlds.append(matrix.flatten())
            return
        forced = set(np.flatnonzero(remaining == 5 - day))
        for pick in choices[day]:
            if forced.issubset(pick) and all(remaining[hour] > 0 for hour in pick):
                cols = list(pick)
                matrix[day, cols] = 1
                remaining[cols] -= 1
                extend(day + 1)
                remaining[cols] += 1
                matrix[day, cols] = 0

    extend(0)
    worlds = np.array(worlds)
    require(
        np.any(np.all(worlds == raw["labels"], axis=1)),
        "Observed labeling is absent from its fiber.",
    )
    return worlds


def verify_menus(panels, reports):
    """Independently evaluate the same-label risk and regret predicate in every world."""
    weekly = {}
    for (raw, tasks), report in zip(panels, reports, strict=True):
        worlds = enumerate_labels(raw)
        cells = {(cell["task"], cell["rate_index"]): cell for cell in report["cells"]}
        monday = tasks[0][0].split(":")[0]
        weekly[monday] = [
            raw["row_ids"][world.astype(bool)].tolist() for world in worlds
        ]
        for task, flags, seen, grid in tasks:
            feasible = worlds[np.all(worlds[:, seen] == raw["labels"][seen], axis=1)]
            tps = feasible.astype(np.int64) @ flags
            for index, rate in enumerate(grid):
                gamma, epsilon, eta = map(Fraction, rate)
                tau = np.maximum(
                    ceil(10 * gamma), flags.sum(axis=0) - floor(20 * epsilon)
                )
                qualified = tps >= tau
                robust = np.where(np.all(qualified, axis=0))[0]
                possible = np.where(np.any(qualified, axis=0))[0]
                h = floor(10 * eta)
                winners = [
                    int(q)
                    for q in robust
                    if not np.any(qualified & (tps > tps[:, q, None] + h))
                ]
                status = "Q" if winners else "Pending" if len(possible) else "I"
                cell = cells[task, index]
                require(
                    cell["robust"] == robust.tolist()
                    and cell["possible"] == possible.tolist()
                    and cell["answers"]["complete"]
                    == {"state": status, "certain": winners, "undecided": []},
                    f"Enumeration disagrees at {task}, risk setting {index}.",
                )
    require(
        {day: len(v) for day, v in weekly.items() if len(v) != 1} == {"2018-09-03": 2},
        "Unexpected ambiguous week in Seoul.",
    )
    return weekly
