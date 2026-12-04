from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import resize

from surgdreamer.types import FramePair, VideoRecord


def decode_frames(path: Path, indices: set[int]) -> dict[int, torch.Tensor]:
    output = {}
    with av.open(str(path)) as container:
        for position, frame in enumerate(container.decode(video=0)):
            if position in indices:
                array = frame.to_ndarray(format="rgb24")
                output[position] = torch.from_numpy(np.asarray(array)).permute(2, 0, 1)
            if position > max(indices):
                break
    return output


class SurgicalPairDataset(Dataset[FramePair]):
    def __init__(
        self,
        records: list[VideoRecord],
        image_size: int,
        stride: int,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.stride = stride
        self.index = [
            (record_index, frame)
            for record_index, record in enumerate(records)
            for frame in range(record.start, record.stop - stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> FramePair:
        record_index, position = self.index[index]
        record = self.records[record_index]
        decoded = decode_frames(record.path, {position, position + self.stride})
        current = resize(decoded[position], [self.image_size, self.image_size], antialias=True)
        following = resize(
            decoded[position + self.stride],
            [self.image_size, self.image_size],
            antialias=True,
        )
        current = current.float().div(255.0)
        following = following.float().div(255.0)
        validity = torch.ones(1, self.image_size, self.image_size)
        return FramePair(current, following, validity)
