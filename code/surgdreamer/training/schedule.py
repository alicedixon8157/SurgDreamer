import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup_factor(
    step: int,
    warmup_steps: int,
    total_steps: int,
    minimum_ratio: float,
) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return minimum_ratio + (1.0 - minimum_ratio) * cosine


def cosine_warmup_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    minimum_ratio: float,
) -> LambdaLR:
    return LambdaLR(
        optimizer,
        lambda step: cosine_warmup_factor(
            step,
            warmup_steps,
            total_steps,
            minimum_ratio,
        ),
    )
