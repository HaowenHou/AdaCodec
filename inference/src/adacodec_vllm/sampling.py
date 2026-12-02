"""Whole-GOP selection along the video timeline under token budgets."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class FrameRef:
    index: int
    timestamp: float
    kind: str
    position: int


@dataclass(frozen=True)
class GOP:
    index: int
    frames: tuple[FrameRef, ...]

    @property
    def timestamp(self):
        return self.frames[0].timestamp


@dataclass(frozen=True)
class GOPAnalysis:
    gops: tuple[GOP, ...]
    frame_count: int


@dataclass(frozen=True)
class GOPSelection:
    indices: tuple[int, ...]
    visual_tokens: int
    prompt_tokens: int


def analyze_gops(frames, estimate, *, threshold, min_p, max_p, force_all_i=False):
    """Scan every FPS-sampled frame; retain metadata and one previous RGB frame."""
    gops, current = [], []
    previous = None
    previous_time = -1.0
    p_count = 0
    count = 0
    for index, (timestamp, rgb) in enumerate(frames):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp < previous_time:
            raise ValueError(
                "Frame timestamps must be finite, non-negative, and ordered"
            )
        is_i = previous is None or force_all_i or max_p == 0
        if not is_i:
            cost = float(estimate(previous, rgb, index)["inter_cost"])
            if not math.isfinite(cost):
                raise ValueError("Motion-estimation cost must be finite")
            is_i = (cost > threshold and p_count >= min_p) or p_count >= max_p
        if is_i:
            if current:
                gops.append(GOP(len(gops), tuple(current)))
            current = [FrameRef(index, timestamp, "I", 0)]
            p_count = 0
        else:
            current.append(FrameRef(index, timestamp, "P", p_count))
            p_count += 1
        previous, previous_time = rgb, timestamp
        count += 1
    if not current:
        raise ValueError("Video contains no sampled RGB frames")
    gops.append(GOP(len(gops), tuple(current)))
    return GOPAnalysis(tuple(gops), count)


def _uniform_indices(total, keep):
    indices = ((np.arange(keep, dtype=np.float64) + 0.5) * total / keep).astype(
        np.int64
    )
    return indices.clip(0, total - 1).tolist()


def timestamp_uniform_indices(timestamps, keep):
    """Keep the first GOP, and both endpoints when keeping two or more GOPs."""
    times = np.asarray(timestamps, dtype=np.float64)
    total = len(times)
    if not 1 <= keep <= total:
        raise ValueError("GOP count must be between one and the number of candidates")
    if not np.isfinite(times).all() or (np.diff(times) < 0).any():
        raise ValueError("GOP timestamps must be finite and ordered")
    if keep == total:
        return tuple(range(total))
    if keep == 1:
        return (0,)
    if keep == 2:
        return (0, total - 1)
    middle_times = times[1:-1]
    if times[-1] <= times[0]:
        middle = _uniform_indices(total - 2, keep - 2)
    else:
        targets = np.linspace(times[0], times[-1], keep, dtype=np.float64)[1:-1]
        middle, previous = [], -1
        for position, target in enumerate(targets):
            remaining = len(targets) - position
            low, high = previous + 1, len(middle_times) - remaining
            window = middle_times[low : high + 1]
            insert = int(np.searchsorted(window, target, side="left"))
            candidates = []
            if insert < len(window):
                candidates.append(low + insert)
            if insert > 0:
                candidates.append(low + insert - 1)
            best = min(
                candidates, key=lambda i: (abs(float(middle_times[i] - target)), i)
            )
            middle.append(best)
            previous = best
    return (0, *(index + 1 for index in middle), total - 1)


def select_gops(
    gops,
    visual_costs,
    prompt_costs,
    *,
    visual_budget,
    prompt_budget,
    base_prompt_tokens=0,
):
    """Enumerate candidate GOP counts and maximize the expanded prompt within both budgets.

    Candidate sets are not nested and their costs need not be monotonic. Equal
    prompt lengths prefer more GOPs. No frame inside a chosen GOP is removed.
    """
    total = len(gops)
    if not total or len(visual_costs) != total or len(prompt_costs) != total:
        raise ValueError("Each candidate GOP needs a visual and prompt token cost")
    if (
        min(visual_costs) <= 0
        or min(prompt_costs) <= 0
        or min(visual_budget, prompt_budget) <= 0
    ):
        raise ValueError("Token costs and budgets must be positive")
    full_visual = sum(visual_costs)
    full_prompt = base_prompt_tokens + sum(prompt_costs)
    if full_visual <= visual_budget and full_prompt <= prompt_budget:
        return GOPSelection(tuple(range(total)), full_visual, full_prompt)
    best = None
    upper = min(total, visual_budget // min(visual_costs))
    timestamps = [gop.timestamp for gop in gops]
    for keep in range(1, upper + 1):
        indices = timestamp_uniform_indices(timestamps, keep)
        visual = sum(visual_costs[index] for index in indices)
        if visual > visual_budget:
            continue
        prompt = base_prompt_tokens + sum(prompt_costs[index] for index in indices)
        if prompt <= prompt_budget and (
            best is None or (prompt, keep) > (best.prompt_tokens, len(best.indices))
        ):
            best = GOPSelection(indices, visual, prompt)
    if best is None:
        raise ValueError(
            "Cannot fit a complete GOP within the visual/prompt token budgets; "
            "increase the budget or reduce input resolution/FPS"
        )
    return best
