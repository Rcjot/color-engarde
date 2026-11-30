"""CLI entry point for the reusable FiveK trainer."""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="Train or run a FiveK conditioning experiment")
    parser.add_argument("--config", help="Experiment configuration JSON")
    args = parser.parse_args()
    raise SystemExit("Notebook 08 remains responsible for assembling loaders/model; use FiveKTrainer.fit()")


if __name__ == "__main__":
    main()
