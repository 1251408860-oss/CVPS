"""Replay Snapshot Serengeti comparisons and the Room support check."""

import argparse
import json
from pathlib import Path

from .camera import replay_camera
from .room import replay_room


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("camera", "room", "all"), default="all")
    parser.add_argument(
        "--room-zip", type=Path, help="Use a local copy of the official UCI 864 ZIP."
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the per-prefix decisions and cycle witnesses as JSON.",
    )
    args = parser.parse_args()
    report = {}
    if args.dataset in ("camera", "all"):
        report["camera"] = replay_camera()
    if args.dataset in ("room", "all"):
        report["room"] = replay_room(args.room_zip)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: run["summary"] for name, run in report.items()}, indent=2))


if __name__ == "__main__":
    main()
