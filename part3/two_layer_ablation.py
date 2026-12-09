"""Paper-aligned CLI entry point for Section 3.4: Two-layer A (blocks 8 + 11) ablation.

Run ``python -m part3.two_layer_ablation --shots 4 --seeds 0 1 2`` from the project root.
Delegates to the core controlled two-layer descriptor implementation in ``part3.multilayer``.
"""

from __future__ import annotations

import argparse

from part3.multilayer import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"],
    )
    parser.add_argument("--shots", nargs="+", type=int, choices=(1, 2, 4, 8), default=[4])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0])
    args = parser.parse_args()
    run(args.categories, args.shots, args.seeds)


if __name__ == "__main__":
    main()