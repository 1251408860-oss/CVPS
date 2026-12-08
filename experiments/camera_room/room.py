"""Rebuild the frozen Room test rows, disclosure order and residual supports."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .support import remaining_support

ROOM_URL = (
    "https://archive.ics.uci.edu/static/public/864/room%2Boccupancy%2Bestimation.zip"
)
ROOM_SHA256 = "a0db79ee96ea297c22458ac77a28fba20d41246e75d24b2655ca3ab624cc08fd"
ORDER_SHA256 = "2b085d43c799d8e1676110e22952c2cf405c626891445bbdea0bda8e253319c7"
FEATURES = [f"S{i}_{kind}" for kind in ("Temp", "Light", "Sound") for i in range(1, 5)]
FEATURES += ["S5_CO2", "S6_PIR", "S7_PIR"]
TARGET = "Room_Occupancy_Count"
PREFIXES = (0, 58, 294, 588, 1472, 2944, 4416, 5299)


def room_inputs(path):
    if path is None:
        try:
            with urlopen(ROOM_URL, timeout=45) as response:
                data = response.read()
        except URLError as error:
            raise OSError(
                "UCI download failed. Supply the original archive with --room-zip."
            ) from error
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != ROOM_SHA256:
        raise ValueError("Room archive differs from the registered UCI release")

    with ZipFile(BytesIO(data)) as archive:
        member = "Occupancy_Estimation.csv"
        with archive.open(member) as source:
            table = pd.read_csv(source, usecols=["Date", "Time", *FEATURES])
        stamps = pd.to_datetime(
            table["Date"] + " " + table["Time"], format="%Y/%m/%d %H:%M:%S"
        )
        if not stamps.is_monotonic_increasing or not stamps.is_unique:
            raise ValueError("Room rows must have unique, increasing timestamps")

        _, dates = np.unique(
            stamps.to_numpy(dtype="datetime64[D]"), return_inverse=True
        )
        fit, held = dates == 0, dates >= 2
        with archive.open(member) as source:
            fit_labels = (
                pd.read_csv(source, usecols=[TARGET], nrows=int(fit.sum()))[
                    TARGET
                ].to_numpy()
                > 0
            )
        # The calibration protocol selected the logistic score as the disclosure anchor.
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, solver="lbfgs", max_iter=2000, random_state=1729),
        )
        features = table[FEATURES].to_numpy()
        with threadpool_limits(limits=1):
            model.fit(features[fit], fit_labels)
            score = model.decision_function(features[held])
        order = np.lexsort((np.flatnonzero(held), -score))
        if sha256(order.astype("<i8").tobytes()).hexdigest() != ORDER_SHA256:
            raise ValueError(
                "The refitted disclosure order differs from the registered permutation"
            )

        _, shift = np.unique(stamps.dt.hour.to_numpy()[held] // 4, return_inverse=True)
        groups = np.column_stack((dates[held] - 2, shift))
        with archive.open(member) as source:
            counts = pd.read_csv(source, usecols=[TARGET])[TARGET].to_numpy()
    return groups, (counts[held] > 0).astype(np.int64), order


def replay_room(path=None):
    groups, labels, order = room_inputs(path)
    left = np.bincount(groups[:, 0], weights=labels).astype(np.int64)
    right = np.bincount(groups[:, 1], weights=labels).astype(np.int64)
    records = []
    for prefix in PREFIXES:
        seen = np.zeros(len(labels), dtype=bool)
        seen[order[:prefix]] = True
        records.append(
            {
                "prefix": prefix,
                **remaining_support(groups, left, right, seen, labels[seen]),
            }
        )
    return {
        "summary": {
            "rows": len(labels),
            "prefixes": len(records),
            "forests": sum(item["cycle_rank"] == 0 for item in records),
            "circumference_histogram": dict(
                Counter(item["circumference"] for item in records)
            ),
        },
        "prefixes": records,
    }
