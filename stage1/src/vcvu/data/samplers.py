"""Custom samplers for large-scale datasets."""

from __future__ import annotations

from typing import Iterator, Optional
import math
import random

import torch.distributed as dist
from torch.utils.data import Sampler


class AffineDistributedSampler(Sampler[int]):
    """
    A memory-efficient alternative to torch's DistributedSampler.

    - Avoids `randperm(len(dataset))` / `list(range(len(dataset)))` allocations
    - Uses an affine permutation `f(i) = (a*i + b) % N` (when shuffle=True) where gcd(a, N)=1
    - Supports DDP via `num_replicas`/`rank` and padding to `total_size`
    """

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        if num_replicas is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
            else:
                num_replicas = 1
        if rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0

        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(
                f"Invalid rank={self.rank}, num_replicas={self.num_replicas}"
            )

        dataset_len = len(self.dataset)
        if self.drop_last and dataset_len % self.num_replicas != 0:
            self.num_samples = dataset_len // self.num_replicas
        else:
            self.num_samples = int(math.ceil(dataset_len / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        dataset_len = len(self.dataset)
        if dataset_len <= 0:
            return iter(())

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            if dataset_len == 1:
                a = 1
                b = 0
            else:
                while True:
                    a = rng.randrange(1, dataset_len)
                    if math.gcd(a, dataset_len) == 1:
                        break
                b = rng.randrange(0, dataset_len)

            def permute(k: int) -> int:
                return (a * k + b) % dataset_len

        else:

            def permute(k: int) -> int:
                return k

        def iterator() -> Iterator[int]:
            for pos in range(self.rank, self.total_size, self.num_replicas):
                yield permute(pos % dataset_len)

        return iterator()

