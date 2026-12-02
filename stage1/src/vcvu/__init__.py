"""
VCVU - Video Compression Visual Understanding

A research project for training residual encoders for video understanding.
"""

__version__ = "0.1.0"

from . import models
from . import data
from . import losses
from . import training
from . import utils

__all__ = [
    "__version__",
    "models",
    "data",
    "losses",
    "training",
    "utils",
]
