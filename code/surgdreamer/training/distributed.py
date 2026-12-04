import os
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.distributed as distributed
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def initialize_distributed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not distributed.is_initialized():
        distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def wrap_distributed(
    module: nn.Module,
    local_rank: int,
    world_size: int,
) -> nn.Module:
    if world_size == 1:
        return module
    return DistributedDataParallel(
        module,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        static_graph=True,
    )


def reduce_mean(value: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return value
    result = value.detach().clone()
    distributed.all_reduce(result, op=distributed.ReduceOp.SUM)
    return result / world_size


def barrier() -> None:
    if distributed.is_initialized():
        distributed.barrier()


def finalize_distributed() -> None:
    if distributed.is_initialized():
        distributed.destroy_process_group()


@contextmanager
def rank_zero_first(rank: int) -> Iterator[None]:
    if rank != 0:
        barrier()
    yield
    if rank == 0:
        barrier()
