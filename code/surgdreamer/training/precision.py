from contextlib import nullcontext
from typing import ContextManager

import torch


def autocast_context(device: torch.device, precision: str) -> ContextManager[object]:
    if device.type != "cuda":
        return nullcontext()
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def create_scaler(precision: str) -> torch.cuda.amp.GradScaler:
    return torch.cuda.amp.GradScaler(enabled=precision == "fp16")
