"""Obtain the two UCI archives and check the frozen experimental inputs."""

import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCES = {
    "bike": (
        "uci275.zip",
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
    "seoul": (
        "uci560.zip",
        "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip",
        "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    require(
        actual == expected,
        f"SHA-256 mismatch for {path.name}: {actual}. Expected {expected}.",
    )


def dataset(name, directory):
    filename, url, digest = SOURCES[name]
    directory = Path(directory)
    path = directory / filename
    if path.is_file():
        verify_archive(path, digest)
        return path

    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=directory, prefix=filename + ".", delete=False
    ) as output:
        temporary = Path(output.name)
    try:
        with urlopen(url, timeout=60) as remote, temporary.open("wb") as output:
            copyfileobj(remote, output)
        verify_archive(temporary, digest)
        temporary.replace(path)
    except URLError as error:
        raise OSError(
            f"Could not fetch {url}. For offline use place the official ZIP at {path}."
        ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return path


def csv_columns(path, member, **options):
    with ZipFile(path) as archive, archive.open(member) as source:
        return pd.read_csv(source, **options)


def json_digest(value):
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def check_arrays(arrays, expected, label):
    """Hash names, shapes and values independent of ZIP metadata or native endianness."""
    digest = hashlib.sha256()
    for name, values in sorted(arrays.items()):
        data = np.ascontiguousarray(values, dtype="<i8")
        shape = ",".join(map(str, data.shape))
        digest.update(f"{name}:{shape};".encode("ascii"))
        digest.update(data.tobytes())
    require(
        digest.hexdigest() == expected, f"{label} differs from the frozen study inputs."
    )
