from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import torch


@dataclass(frozen=True)
class SARRARP50Entry:
    identifier: str
    video: Path
    metadata: Path
    frames: int
    fps: float
    split: str


class SARRARP50Catalog:
    def __init__(self, root: Path) -> None:
        self.root = root

    def discover(self) -> list[SARRARP50Entry]:
        entries = []
        for metadata in sorted(self.root.rglob("*.h5")):
            video = metadata.with_suffix(".mp4")
            if not video.exists():
                continue
            with h5py.File(metadata, "r") as handle:
                frames = int(handle.attrs.get("frames", 0))
                fps = float(handle.attrs.get("fps", 30.0))
                split = str(handle.attrs.get("split", "train"))
            entries.append(
                SARRARP50Entry(
                    identifier=metadata.stem,
                    video=video,
                    metadata=metadata,
                    frames=frames,
                    fps=fps,
                    split=split,
                )
            )
        return entries

    def validate(self, entries: list[SARRARP50Entry]) -> list[str]:
        failures = []
        identifiers = set()
        for entry in entries:
            if entry.identifier in identifiers:
                failures.append(f"duplicate identifier: {entry.identifier}")
            identifiers.add(entry.identifier)
            if entry.frames < 2:
                failures.append(f"insufficient frames: {entry.identifier}")
            if entry.fps <= 0.0:
                failures.append(f"invalid fps: {entry.identifier}")
            if not entry.video.is_file():
                failures.append(f"missing video: {entry.identifier}")
        return failures

    def split(self, entries: list[SARRARP50Entry], name: str) -> list[SARRARP50Entry]:
        return [entry for entry in entries if entry.split == name]

    def frame_count(self, entries: list[SARRARP50Entry]) -> int:
        return sum(entry.frames for entry in entries)

    def duration_hours(self, entries: list[SARRARP50Entry]) -> float:
        return sum(entry.frames / entry.fps for entry in entries) / 3600.0


def read_actions(path: Path, key: str = "actions") -> torch.Tensor:
    with h5py.File(path, "r") as handle:
        array = np.asarray(handle[key])
    return torch.from_numpy(array).float()


def synchronized_windows(
    values: torch.Tensor,
    window: int,
    stride: int,
) -> Iterator[torch.Tensor]:
    if window < 2:
        raise ValueError("window must be at least two")
    if stride < 1:
        raise ValueError("stride must be positive")
    for start in range(0, values.shape[0] - window + 1, stride):
        yield values[start : start + window]


def normalize_actions(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    center = values.mean(dim=0)
    scale = values.std(dim=0).clamp_min(1e-6)
    return (values - center) / scale, center, scale


def select_valid_actions(values: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(values).all(dim=-1)
    bounded = values.abs().amax(dim=-1) < 1e6
    return values[finite & bounded]
