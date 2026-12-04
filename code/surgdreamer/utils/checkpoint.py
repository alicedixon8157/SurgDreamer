import os
import tempfile
from pathlib import Path
from typing import Any

import torch

from surgdreamer.utils.seed import capture_rng_state, restore_rng_state


def save_checkpoint(path: Path, payload: dict[str, Any], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(payload)
    state["seed"] = seed
    state["rng_state"] = capture_rng_state()
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".pt")
    os.close(handle)
    temporary_path = Path(temporary)
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    state = torch.load(path, map_location=device)
    restore_rng_state(state["rng_state"])
    return state
