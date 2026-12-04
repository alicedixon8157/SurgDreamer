import argparse
from pathlib import Path

from surgdreamer.evaluation.aggregate import aggregate_method, load_results


def parser() -> argparse.ArgumentParser:
    instance = argparse.ArgumentParser(prog="surgdreamer-evaluate")
    instance.add_argument("--results", type=Path, required=True)
    instance.add_argument("--method", required=True)
    instance.add_argument("--budget", type=int, required=True)
    return instance


def main() -> None:
    arguments = parser().parse_args()
    rows = load_results(arguments.results)
    summary = aggregate_method(rows, arguments.method, arguments.budget)
    print(f"{summary.iqm:.4f} [{summary.lower:.4f}, {summary.upper:.4f}]")


if __name__ == "__main__":
    main()
