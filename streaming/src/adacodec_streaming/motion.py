"""C++ motion estimation with a numerically matched Torch reference backend."""
from collections import OrderedDict
import hashlib
import importlib

import numpy as np


class MotionEstimator:
    def __init__(self, backend="auto", device="cpu", workers=8, cache_size=32,
                 block_size=16, me_range=32):
        if workers <= 0 or cache_size < 0:
            raise ValueError("workers must be positive and cache_size nonnegative")
        self.workers, self.cache_size = workers, cache_size
        self.block_size, self.me_range = block_size, me_range
        self.device = device
        self.cache = OrderedDict()
        self.module = None
        if backend in ("auto", "cpp"):
            try:
                self.module = importlib.import_module("adacodec_me")
            except ImportError:
                if backend == "cpp":
                    raise RuntimeError("Build the C++ addon in cpp/ or select --me-backend torch") from None
        self.backend = "cpp" if self.module is not None else "torch"
        if backend not in ("auto", "cpp", "torch"):
            raise ValueError(f"Unknown ME backend: {backend}")

    @staticmethod
    def _validate(previous, current):
        if (not isinstance(previous, np.ndarray) or not isinstance(current, np.ndarray)
                or previous.dtype != np.uint8 or current.dtype != np.uint8
                or previous.shape != current.shape or previous.ndim != 3
                or previous.shape[-1] != 3 or min(previous.shape[:2]) <= 0):
            raise ValueError("ME requires matching nonempty uint8 RGB arrays [H,W,3]")

    def __call__(self, previous, current):
        self._validate(previous, current)
        digest = hashlib.blake2s(digest_size=16)
        digest.update(str(previous.shape).encode())
        digest.update(np.ascontiguousarray(previous).tobytes())
        digest.update(np.ascontiguousarray(current).tobytes())
        key = digest.digest()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.module is not None:
            result = self.module.estimate(previous, current, self.block_size, self.me_range, self.workers)
        else:
            from adacodec_vl.gop_encode import gop_encode
            height, width = previous.shape[:2]
            pad = ((0, (-height) % self.block_size), (0, (-width) % self.block_size), (0, 0))
            a, b = np.pad(previous, pad, mode="edge"), np.pad(current, pad, mode="edge")
            encoded = gop_encode(a, b, device=self.device, block_size=self.block_size, me_range=self.me_range)
            result = {"inter_cost": encoded["inter_cost"],
                      "residual": encoded["residual"][:, :height, :width].cpu().numpy(),
                      "mv": encoded["mv"][:, :height, :width].cpu().numpy()}
        if self.cache_size:
            self.cache[key] = result
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return result
