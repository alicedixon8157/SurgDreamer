from dataclasses import dataclass
from pathlib import Path

import numpy as np

from surgdreamer.metrics.statistics import summarize
from surgdreamer.types import EvaluationSummary


@dataclass(frozen=True)
class RunResult:
    method: str
    task: str
    seed: int
    budget: int
    success: float


def load_results(path: Path) -> list[RunResult]:
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return [
        RunResult(
            method=str(row["method"]),
            task=str(row["task"]),
            seed=int(row["seed"]),
            budget=int(row["budget"]),
            success=float(row["success"]),
        )
        for row in np.atleast_1d(table)
    ]


def task_seed_matrix(results: list[RunResult], method: str, budget: int) -> np.ndarray:
    selected = [row for row in results if row.method == method and row.budget == budget]
    if not selected:
        raise ValueError(f"no results for method={method!r}, budget={budget}")
    tasks = sorted({row.task for row in selected})
    seeds = sorted({row.seed for row in selected})
    matrix = np.full((len(tasks), len(seeds)), np.nan)
    task_index = {task: index for index, task in enumerate(tasks)}
    seed_index = {seed: index for index, seed in enumerate(seeds)}
    for row in selected:
        if not np.isfinite(row.success) or not 0 <= row.success <= 1:
            raise ValueError("success must be finite and between 0 and 1")
        if not np.isnan(matrix[task_index[row.task], seed_index[row.seed]]):
            raise ValueError(f"duplicate task/seed result: {row.task}, {row.seed}")
        matrix[task_index[row.task], seed_index[row.seed]] = row.success
    if np.isnan(matrix).any():
        raise ValueError("result grid is incomplete")
    return matrix


def aggregate_method(
    results: list[RunResult],
    method: str,
    budget: int,
    bootstrap_samples: int = 50000,
) -> EvaluationSummary:
    matrix = task_seed_matrix(results, method, budget)
    thresholds = np.linspace(0.0, 1.0, 101)
    return summarize(matrix, thresholds, samples=bootstrap_samples)
