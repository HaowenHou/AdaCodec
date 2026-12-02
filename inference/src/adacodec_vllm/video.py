"""Fixed-FPS decoding of the complete clip, without a preliminary frame cap."""

from dataclasses import dataclass
import math
from pathlib import Path

import av
import cv2
import numpy as np


@dataclass
class SampledVideo:
    frames: list[np.ndarray]
    timestamps: list[float]
    duration: float


class VideoReader:
    """Reopenable frame stream for GOP analysis and selected-GOP materialization."""

    def __init__(self, path, *, fps=2.0, image_size=512):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        if image_size <= 0 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.fps = float(fps)
        self.image_size = image_size
        self.duration = None

    def __iter__(self):
        with av.open(str(self.path)) as container:
            if not container.streams.video:
                raise ValueError("Input contains no video stream")
            stream = container.streams.video[0]
            rate = float(stream.average_rate or 0)
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration
                else (
                    float(container.duration / av.time_base)
                    if container.duration
                    else None
                )
            )
            if duration is not None and duration > 0:
                self.duration = duration
            origin, last_time, next_target = None, None, 0.0
            for index, frame in enumerate(container.decode(stream)):
                if frame.time is None and rate <= 0:
                    raise ValueError("Cannot determine source frame timestamps")
                timestamp = (
                    float(frame.time) if frame.time is not None else index / rate
                )
                origin = timestamp if origin is None else origin
                timestamp -= origin
                last_time = timestamp
                if timestamp + 1e-8 < next_target:
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                rgb = cv2.resize(
                    rgb,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                # Keep the source PTS; never spread a fixed frame count over the clip.
                next_target = (math.floor((timestamp + 1e-8) * self.fps) + 1) / self.fps
                yield timestamp, np.ascontiguousarray(rgb)
            if last_time is None:
                raise ValueError("No RGB frames could be decoded")
            if self.duration is None:
                self.duration = last_time + (1 / rate if rate > 0 else 1 / self.fps)


def load_video(path, *, fps=2.0, image_size=512):
    """Materialize a complete FPS stream; use process_video for bounded-memory input."""
    reader = VideoReader(path, fps=fps, image_size=image_size)
    samples = list(reader)
    return SampledVideo(
        [rgb for _, rgb in samples], [t for t, _ in samples], reader.duration
    )
