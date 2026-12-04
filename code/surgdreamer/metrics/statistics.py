import numpy as np
import torch

from surgdreamer.types import EvaluationSummary


def interquartile_mean(values: np.ndarray) -> float:
    flattened = np.sort(values.reshape(-1))
    if not flattened.size or not np.isfinite(flattened).all():
        raise ValueError("IQM requires nonempty finite values")
    # Integrate the empirical quantile function over [0.25, 0.75],
    # including fractional boundary observations when n is not divisible by 4.
    lower, upper = 0.25 * flattened.size, 0.75 * flattened.size
    ranks = np.arange(flattened.size)
    weights = np.maximum(0.0, np.minimum(ranks + 1, upper) - np.maximum(ranks, lower))
    return float(np.dot(flattened, weights) / weights.sum())


def stratified_bootstrap(
    values: np.ndarray,
    samples: int = 50000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    if values.ndim != 2:
        raise ValueError("values must have task and seed axes")
    if not values.size or not np.isfinite(values).all() or samples < 1 or not 0 < confidence < 1:
        raise ValueError("bootstrap requires finite nonempty data, samples > 0 and 0 < confidence < 1")
    generator = np.random.default_rng(seed)
    tasks, seeds = values.shape
    estimates = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selections = generator.integers(0, seeds, size=(tasks, seeds))
        sampled = values[np.arange(tasks)[:, None], selections]
        estimates[index] = interquartile_mean(sampled)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1.0 - tail))


def performance_profile(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.asarray([(values >= threshold).mean() for threshold in thresholds])


def summarize(
    values: np.ndarray,
    thresholds: np.ndarray,
    samples: int = 50000,
    seed: int = 0,
) -> EvaluationSummary:
    iqm = interquartile_mean(values)
    lower, upper = stratified_bootstrap(values, samples=samples, seed=seed)
    profiles = torch.from_numpy(performance_profile(values, thresholds))
    return EvaluationSummary(iqm, lower, upper, profiles)


def pearson_permutation_test(
    left: np.ndarray,
    right: np.ndarray,
    permutations: int = 100000,
    seed: int = 0,
) -> tuple[float, float]:
    correlation = float(np.corrcoef(left, right)[0, 1])
    generator = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(permutations):
        permuted = generator.permutation(right)
        candidate = float(np.corrcoef(left, permuted)[0, 1])
        exceedances += int(abs(candidate) >= abs(correlation))
    return correlation, (exceedances + 1.0) / (permutations + 1.0)
