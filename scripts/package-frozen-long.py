"""Convert the pinned BTC long freeze or replay its portable package on the isolated prefix."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from btc_select_studies.long_desktop_package import convert_frozen_long, replay_frozen_package  # noqa: E402
from btc_select_studies.trend_state.data import isolated, sha256  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("convert", "replay"):
        command = sub.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument(
            "--input", type=Path, required=name == "replay", help="Stage-1 research input directory",
        )
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = isolated(args.output)
    if args.action == "convert":
        checksum = target.with_name(target.name + ".sha256")
        if checksum.exists():
            parser.error("Choose a new checksum file")
        convert_frozen_long(args.source, target, input_dir=args.input)
        with checksum.open("x", encoding="ascii") as handle:
            handle.write(f"{sha256(target)}  {target.name}\n")
    else:
        result = replay_frozen_package(args.source, args.input)
        target.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(target, index=False, mode="x")
        print(
            f"{len(result)} pre-seal decisions, {result.p_B.count()} scores, {result.alert_B55.sum()} B55 signals"
        )
    print(target)


if __name__ == "__main__":
    main()
