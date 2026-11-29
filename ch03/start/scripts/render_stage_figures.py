"""Render the architecture and loss figures for one chapter 3 stage."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    args = parser.parse_args()
    raise NotImplementedError(
        f"TODO 3.{args.stage}: stage figures are not implemented yet"
    )


if __name__ == "__main__":
    main()
