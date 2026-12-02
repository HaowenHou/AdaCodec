"""Full-stream adaptive GOP construction followed by token-budget GOP selection."""

from dataclasses import dataclass
from itertools import chain
import math
from uuid import uuid4

import numpy as np
import torch

from .gop_encode import MAX_P, MIN_P, PCOST_THRESHOLD, gop_encode
from .sampling import analyze_gops, select_gops


@dataclass
class ProcessedInput:
    prompt_token_ids: list[int]
    multi_modal_data: dict
    multi_modal_uuids: dict
    plan: str
    n_i: int
    n_p: int
    candidate_frames: int
    candidate_gops: int
    selected_gop_indices: tuple[int, ...]
    frame_indices: tuple[int, ...]
    timestamps: tuple[float, ...]
    visual_tokens: int
    prompt_tokens: int
    visual_token_budget: int
    prompt_token_budget: int
    duration_seconds: float | None


class AdaCodecProcessor:
    def __init__(
        self,
        tokenizer,
        *,
        fps=2.0,
        session_id=None,
        pcost_threshold=PCOST_THRESHOLD,
        max_p=MAX_P,
        min_p=MIN_P,
        num_latent_tokens=64,
        spatial_merge_size=2,
        patch_size=16,
        image_size=512,
        add_timestamps=True,
        gop_encode_device="cpu",
    ):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not 0 <= min_p <= max_p <= 16:
            raise ValueError("Require 0 <= min_p <= max_p <= 16")
        side = math.isqrt(num_latent_tokens)
        if (
            spatial_merge_size <= 0
            or side * side != num_latent_tokens
            or side % spatial_merge_size
        ):
            raise ValueError(
                "Residual latent grid must be square and divisible by spatial_merge_size"
            )
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        self.tokenizer, self.fps = tokenizer, float(fps)
        self.session_id = session_id or "adacodec"
        self.pcost_threshold, self.max_p, self.min_p = pcost_threshold, max_p, min_p
        self.add_timestamps, self.gop_encode_device = add_timestamps, gop_encode_device
        self.grid_side, self.image_size = side, image_size
        self.patch_size, self.merge_size = patch_size, spatial_merge_size
        self.p_tokens = num_latent_tokens // spatial_merge_size**2
        names = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
        ids = [tokenizer.convert_tokens_to_ids(name) for name in names]
        if any(
            value is None or value == getattr(tokenizer, "unk_token_id", None)
            for value in ids
        ):
            raise ValueError("Tokenizer is missing required Qwen3-VL vision tokens")
        self.vision_start, self.vision_end, self.image_pad, self.video_pad = ids

    def _validated_frames(self, frames):
        shape = None
        factor = self.patch_size * self.merge_size
        for timestamp, frame in frames:
            frame = np.asarray(frame)
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                raise ValueError("Supply uint8 RGB frames with shape [H,W,3]")
            if (
                frame.shape[0] % 16
                or frame.shape[1] % 16
                or frame.shape[0] % factor
                or frame.shape[1] % factor
            ):
                raise ValueError(
                    "Frame dimensions must be divisible by the codec block and patch-merge sizes"
                )
            if shape is not None and frame.shape != shape:
                raise ValueError("Frame shapes must agree")
            shape = frame.shape
            yield float(timestamp), np.ascontiguousarray(frame)

    def _p_item(self, estimate, position):
        residual = torch.as_tensor(estimate["residual"]).detach().cpu().float()
        motion = torch.as_tensor(estimate["mv"]).detach().cpu().float()
        if (
            residual.ndim != 3
            or residual.shape[0] != 3
            or motion.shape != (2, *residual.shape[-2:])
        ):
            raise ValueError(
                "Precomputed residual/MV must have shapes [3,H,W] and [2,H,W]"
            )
        return {
            "pixel_values_videos": torch.cat((residual, motion), dim=0).unsqueeze(0),
            "video_grid_thw": torch.tensor(
                [[1, self.grid_side, self.grid_side]], dtype=torch.long
            ),
            "adacodec_residual": torch.tensor([1], dtype=torch.long),
            "adacodec_time_indices": torch.tensor([position], dtype=torch.long),
        }

    def _chat_parts(self, query, system):
        marker = f"<ADACODEC_FRAMES_{uuid4().hex}>"
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": marker + "\n" + query})
        text = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        if text.count(marker) != 1:
            raise ValueError("Chat template must preserve the user content")
        before, after = text.split(marker)
        return (
            self.tokenizer.encode(before, add_special_tokens=False),
            self.tokenizer.encode(after, add_special_tokens=False),
        )

    def _prepare(
        self,
        frame_factory,
        query,
        *,
        system,
        precomputed,
        force_all_i,
        max_visual_tokens,
        max_prompt_tokens,
        duration,
    ):
        if max_prompt_tokens <= 0 or (
            max_visual_tokens is not None and max_visual_tokens <= 0
        ):
            raise ValueError("Token budgets must be positive")
        prompt_budget = int(max_prompt_tokens)
        visual_budget = min(
            int(max_visual_tokens) if max_visual_tokens is not None else prompt_budget,
            prompt_budget,
        )

        def estimate(previous, current, index):
            result = (
                precomputed[index]
                if precomputed is not None
                else gop_encode(
                    previous,
                    current,
                    device=self.gop_encode_device,
                )
            )
            if result is None:
                raise ValueError("A motion estimate is required after the first frame")
            return result

        stream = iter(self._validated_frames(frame_factory()))
        first = next(stream, None)
        if first is None:
            raise ValueError("Supply at least one sampled RGB frame")
        height, width = first[1].shape[:2]
        image_tokens = (height // self.patch_size // self.merge_size) * (
            width // self.patch_size // self.merge_size
        )
        analysis = analyze_gops(
            chain((first,), stream),
            estimate,
            threshold=self.pcost_threshold,
            min_p=self.min_p,
            max_p=self.max_p,
            force_all_i=force_all_i,
        )
        prefix, suffix = self._chat_parts(query, system)
        time_tokens = {
            frame.index: self.tokenizer.encode(
                f"<{frame.timestamp:.1f} seconds>", add_special_tokens=False
            )
            if self.add_timestamps
            else []
            for gop in analysis.gops
            for frame in gop.frames
        }
        visual_costs = [
            image_tokens + (len(gop.frames) - 1) * self.p_tokens
            for gop in analysis.gops
        ]
        prompt_costs = [
            sum(
                (image_tokens if frame.kind == "I" else self.p_tokens)
                + 2
                + len(time_tokens[frame.index])
                for frame in gop.frames
            )
            for gop in analysis.gops
        ]
        selection = select_gops(
            analysis.gops,
            visual_costs,
            prompt_costs,
            visual_budget=visual_budget,
            prompt_budget=prompt_budget,
            base_prompt_tokens=len(prefix) + len(suffix),
        )
        selected = tuple(
            frame
            for index in selection.indices
            for frame in analysis.gops[index].frames
        )
        prompt_ids = list(prefix)
        for frame in selected:
            pad = self.image_pad if frame.kind == "I" else self.video_pad
            prompt_ids += time_tokens[frame.index] + [
                self.vision_start,
                pad,
                self.vision_end,
            ]
        prompt_ids += suffix
        assert (
            len(prompt_ids) + selection.visual_tokens - len(selected)
            == selection.prompt_tokens
        )

        # Decode again only to materialize chosen GOPs. Never re-decide I/P boundaries.
        request_id = f"{self.session_id}:{uuid4().hex}"
        refs = {frame.index: frame for frame in selected}
        images, videos, image_uuids, video_uuids = [], [], [], []
        previous_index, previous_rgb, used = None, None, 0
        for index, (timestamp, rgb) in enumerate(
            self._validated_frames(frame_factory())
        ):
            frame = refs.get(index)
            if frame is None:
                continue
            if not math.isclose(timestamp, frame.timestamp, abs_tol=1e-6):
                raise ValueError(
                    "Video sampling changed between GOP analysis and materialization"
                )
            if frame.kind == "I":
                images.append(rgb)
                image_uuids.append(f"{request_id}:i:{index}")
            else:
                if previous_index != index - 1:
                    raise ValueError(
                        "A selected P-frame is missing its original predecessor"
                    )
                videos.append(
                    self._p_item(estimate(previous_rgb, rgb, index), frame.position)
                )
                video_uuids.append(f"{request_id}:p:{index}:{frame.position}")
            previous_index, previous_rgb = index, rgb
            used += 1
            if used == len(selected):
                break
        if used != len(selected):
            raise ValueError("Selected frames could not be decoded on the second pass")
        data, uuids = {}, {}
        if images:
            data["image"], uuids["image"] = images, image_uuids
        if videos:
            data["video"], uuids["video"] = videos, tuple(video_uuids)
        return ProcessedInput(
            prompt_ids,
            data,
            uuids,
            "".join(frame.kind for frame in selected),
            len(images),
            len(videos),
            analysis.frame_count,
            len(analysis.gops),
            selection.indices,
            tuple(frame.index for frame in selected),
            tuple(frame.timestamp for frame in selected),
            selection.visual_tokens,
            selection.prompt_tokens,
            visual_budget,
            prompt_budget,
            duration(),
        )

    def process(
        self,
        frames_u8,
        query,
        *,
        system=None,
        timestamps=None,
        force_all_i=False,
        precomputed=None,
        max_visual_tokens=None,
        max_prompt_tokens=16128,
    ):
        """Process a complete, already FPS-sampled frame sequence."""
        frames = list(frames_u8)
        times = (
            [i / self.fps for i in range(len(frames))]
            if timestamps is None
            else list(timestamps)
        )
        if len(times) != len(frames):
            raise ValueError("Supply one timestamp per frame")
        if precomputed is not None and len(precomputed) != len(frames):
            raise ValueError("Precomputed inputs must align one-to-one with frames")
        return self._prepare(
            lambda: zip(times, frames),
            query,
            system=system,
            precomputed=precomputed,
            force_all_i=force_all_i,
            max_visual_tokens=max_visual_tokens,
            max_prompt_tokens=max_prompt_tokens,
            duration=lambda: None,
        )

    def process_video(
        self,
        path,
        query,
        *,
        system=None,
        force_all_i=False,
        max_visual_tokens=None,
        max_prompt_tokens=16128,
    ):
        """Analyze the full FPS stream, select whole GOPs, then materialize selected inputs."""
        from .video import VideoReader

        reader = VideoReader(path, fps=self.fps, image_size=self.image_size)
        return self._prepare(
            lambda: iter(reader),
            query,
            system=system,
            precomputed=None,
            force_all_i=force_all_i,
            max_visual_tokens=max_visual_tokens,
            max_prompt_tokens=max_prompt_tokens,
            duration=lambda: reader.duration,
        )
