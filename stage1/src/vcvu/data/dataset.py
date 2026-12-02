"""Dataset interfaces for residual video encoding training."""

from typing import Optional, Callable, Dict, Any, List, Tuple
from pathlib import Path
import json
import struct
import random
import multiprocessing as mp
import hashlib
import os
import time
import math
from datetime import datetime, timezone

import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import cv2
from loguru import logger


def discover_dataset_sources(
    parent_roots: List[str],
    video_roots: Dict[str, str],
    dataset_index_filename: str = "dataset_index.json",
) -> List[Dict[str, str]]:
    """
    Discover dataset sources by scanning parent directories.

    A "source" is a directory that contains `dataset_index_filename`.
    For each parent root:
    - Include the parent itself if it contains `dataset_index_filename`
    - Include any first-level subdirectory that contains `dataset_index_filename`

    Source naming:
    - If source is the parent itself: `{parent_name}`
    - If source is a child directory: `{parent_name}/{child_name}`

    video_root resolving:
    - Prefer exact match by source name
    - Fallback to parent name; for child sources, if `<parent_video_root>/<child_name>`
      exists, use that child path automatically.
    """
    if not parent_roots:
        raise ValueError("parent_roots must be a non-empty list")
    if not dataset_index_filename or str(dataset_index_filename).strip() == "":
        raise ValueError("dataset_index_filename must be a non-empty string")
    if not video_roots:
        raise ValueError("video_roots must be a non-empty mapping")

    sources: List[Dict[str, str]] = []
    seen_names: set[str] = set()

    for parent_root in parent_roots:
        parent_path = Path(parent_root)
        if not parent_path.exists():
            raise FileNotFoundError(f"Parent root does not exist: {parent_path}")
        if not parent_path.is_dir():
            raise NotADirectoryError(f"Parent root is not a directory: {parent_path}")

        candidates: List[Path] = []
        if (parent_path / dataset_index_filename).is_file():
            candidates.append(parent_path)

        for child in sorted(parent_path.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            if (child / dataset_index_filename).is_file():
                candidates.append(child)

        for dataset_dir in candidates:
            if dataset_dir == parent_path:
                source_name = parent_path.name
                parent_key = parent_path.name
            else:
                source_name = f"{parent_path.name}/{dataset_dir.name}"
                parent_key = parent_path.name

            if source_name in seen_names:
                raise ValueError(f"Duplicate source name discovered: {source_name}")
            seen_names.add(source_name)

            video_root = video_roots.get(source_name, None)
            if video_root is None:
                video_root = video_roots.get(parent_key, None)
                if video_root is not None and dataset_dir != parent_path:
                    # For shard-style layouts, allow parent-level video_root mapping
                    # and automatically append child shard dir when it exists.
                    child_video_root = Path(str(video_root)) / dataset_dir.name
                    if child_video_root.is_dir():
                        video_root = str(child_video_root)
            if video_root is None:
                raise ValueError(
                    "Missing video_root mapping for source. "
                    f"source={source_name} expected_key={source_name} "
                    f"or_parent_key={parent_key}"
                )

            dataset_index_path = dataset_dir / dataset_index_filename
            sources.append(
                {
                    "name": source_name,
                    "gop_data_root": str(dataset_dir),
                    "video_root": str(video_root),
                    "dataset_index_path": str(dataset_index_path),
                }
            )

    sources.sort(key=lambda s: s["name"])
    if not sources:
        raise ValueError(
            "No dataset sources discovered. "
            "Expected dataset_index.json under parent roots or their first-level subdirs."
        )

    return sources


def _default_cache_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "outputs" / "cache"


def _make_cache_key_digest(key_info: Dict[str, Any]) -> str:
    raw = json.dumps(key_info, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _serialize_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    serialized = []
    for sample in samples:
        item = dict(sample)
        tar_file = item.get("tar_file", None)
        if tar_file is not None:
            item["tar_file"] = str(tar_file)
        video_path = item.get("video_path", None)
        if video_path is not None:
            item["video_path"] = str(video_path)
        serialized.append(item)
    return serialized


def _deserialize_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deserialized = []
    for sample in samples:
        item = dict(sample)
        if "tar_file" in item:
            item["tar_file"] = Path(item["tar_file"])
        if "video_path" in item:
            item["video_path"] = Path(item["video_path"])
        deserialized.append(item)
    return deserialized


DATASET_CACHE_VERSION = 2


class CurriculumState:
    """Shared curriculum state for DataLoader workers."""

    def __init__(self, enabled: bool, max_residual_frames: int):
        self.enabled = mp.Value("i", 1 if enabled else 0)
        self.max_residual_frames = mp.Value("i", max_residual_frames)
        self.short_max = mp.Value("i", max_residual_frames)
        self.short_prob = mp.Value("d", 1.0)
        self.force_num_residual_frames = mp.Value("i", 0)
        self.lock = mp.Lock()

    def update(
        self,
        enabled: Optional[bool] = None,
        max_residual_frames: Optional[int] = None,
        short_max: Optional[int] = None,
        short_prob: Optional[float] = None,
        force_num_residual_frames: Optional[int] = None,
    ) -> None:
        with self.lock:
            if enabled is not None:
                self.enabled.value = 1 if enabled else 0
            if max_residual_frames is not None:
                self.max_residual_frames.value = max_residual_frames
            if short_max is not None:
                self.short_max.value = short_max
            if short_prob is not None:
                self.short_prob.value = float(short_prob)
            if force_num_residual_frames is not None:
                self.force_num_residual_frames.value = force_num_residual_frames


def _sample_curriculum_length(max_len: int, state: Optional[CurriculumState]) -> int:
    if max_len <= 1:
        return max(1, max_len)

    if state is None or state.enabled.value == 0:
        return random.randint(1, max_len)

    force_len = state.force_num_residual_frames.value
    if force_len > 0:
        return max(1, min(force_len, max_len))

    state_max = state.max_residual_frames.value
    if state_max > 0:
        max_len = min(max_len, state_max)
    max_len = max(1, max_len)

    short_max = max(0, min(state.short_max.value, max_len))
    short_prob = max(0.0, min(1.0, float(state.short_prob.value)))

    if short_max <= 0:
        short_prob = 0.0

    if short_prob >= 1.0 or short_max >= max_len:
        return random.randint(1, max_len)
    if short_prob <= 0.0:
        long_min = min(short_max + 1, max_len)
        if long_min > max_len:
            return random.randint(1, max_len)
        return random.randint(long_min, max_len)

    if random.random() < short_prob:
        return random.randint(1, max(1, short_max))

    long_min = min(short_max + 1, max_len)
    if long_min > max_len:
        return random.randint(1, max_len)
    return random.randint(long_min, max_len)


def _parse_video_index_worker(
    args: Tuple[str, str, bool, int, bool],
) -> Dict[str, List[int]]:
    (
        index_file,
        reference_frame_mode,
        curriculum_enabled,
        max_residual_frames,
        eval_first_ref_only,
    ) = args

    gop_i_frame_offsets: List[int] = []
    gop_i_frame_sizes: List[int] = []
    gop_p_frame_counts: List[int] = []
    gop_sample_counts: List[int] = []

    p_frame_frame_indices: List[int] = []
    p_frame_mv_offsets: List[int] = []
    p_frame_mv_sizes: List[int] = []
    p_frame_res_offsets: List[int] = []
    p_frame_res_sizes: List[int] = []

    with open(index_file, "r") as f:
        for line_idx, line in enumerate(f):
            if line_idx == 0:
                continue

            gop_entry = json.loads(line)
            if gop_entry.get("type") != "gop":
                continue

            p_frames = gop_entry.get("p_frames", [])
            if not p_frames:
                continue

            num_p_frames = len(p_frames)
            if reference_frame_mode == "i_frame":
                sample_count = 1
            else:
                if curriculum_enabled:
                    max_ref_pos = num_p_frames - 1
                else:
                    max_ref_pos = num_p_frames - max_residual_frames
                if max_ref_pos < 0:
                    continue
                sample_count = 1 if eval_first_ref_only else max_ref_pos + 1

            gop_i_frame_offsets.append(int(gop_entry["i_frame_offset"]))
            gop_i_frame_sizes.append(int(gop_entry["i_frame_size"]))
            gop_p_frame_counts.append(int(num_p_frames))
            gop_sample_counts.append(int(sample_count))

            for p_frame in p_frames:
                p_frame_frame_indices.append(int(p_frame["frame_idx"]))
                p_frame_mv_offsets.append(int(p_frame["mv_offset"]))
                p_frame_mv_sizes.append(int(p_frame["mv_size"]))
                p_frame_res_offsets.append(int(p_frame["res_offset"]))
                p_frame_res_sizes.append(int(p_frame["res_size"]))

    if sum(gop_p_frame_counts) != len(p_frame_frame_indices):
        raise ValueError(
            "Corrupted index parsing result: total p-frame count does not match "
            f"flattened p-frames for index_file={index_file}"
        )

    return {
        "gop_i_frame_offsets": gop_i_frame_offsets,
        "gop_i_frame_sizes": gop_i_frame_sizes,
        "gop_p_frame_counts": gop_p_frame_counts,
        "gop_sample_counts": gop_sample_counts,
        "p_frame_frame_indices": p_frame_frame_indices,
        "p_frame_mv_offsets": p_frame_mv_offsets,
        "p_frame_mv_sizes": p_frame_mv_sizes,
        "p_frame_res_offsets": p_frame_res_offsets,
        "p_frame_res_sizes": p_frame_res_sizes,
    }


class GOPResidualDataset(Dataset):
    """
    Dataset for GOP-based residual video encoding training.
    
    Loads data from tar archives with fast random access using offsets.
    Each sample consists of:
    - Reference frame (I-frame from GOP)
    - Target frame (randomly sampled P-frame from GOP, read from original video)
    - N residual frames between I-frame and target (MV + residual images)
    
    Data organization:
    - GOP data: tar files with index.jsonl files
    - Original videos: organized in subdirectories
    """

    def __init__(
        self,
        gop_data_root: Optional[str],
        video_root: Optional[str],
        dataset_index_path: Optional[str],
        max_residual_frames: int = 8,
        curriculum_enabled: bool = False,
        reference_frame_mode: str = "i_frame",
        transform: Optional[Callable] = None,
        image_size: int = 512,
        block_size: int = 16,
        split: str = "train",
        val_ratio: float = 0.1,
        seed: int = 42,
        eval_first_ref_only: bool = False,
        max_retries: int = 5,
        skip_on_error: bool = True,
        cache_enabled: bool = True,
        cache_dir: Optional[str] = None,
        cache_eval_first_ref_only: Optional[bool] = None,
        sources: Optional[List[Dict[str, str]]] = None,
        index_build_num_workers: int = 1,
        index_build_chunksize: int = 64,
        index_build_progress_interval: int = 10,
    ):
        """
        Initialize the dataset.

        Args:
            gop_data_root: Root directory containing tar files and indices
                (single-source mode; ignored if `sources` is provided)
            video_root: Root directory containing original video files
                (single-source mode; ignored if `sources` is provided)
            dataset_index_path: Path to dataset_index.json
                (single-source mode; ignored if `sources` is provided)
            max_residual_frames: Maximum number of residual frames to load
            curriculum_enabled: Whether to allow curriculum-driven sampling
            reference_frame_mode: "i_frame" or "sliding_window"
            transform: Optional transform to apply to images
            image_size: Expected image size
            block_size: Macroblock size (should match encoder params)
            split: "train" or "val"
            val_ratio: Ratio of validation data
            seed: Random seed for train/val split
            eval_first_ref_only: Use only the first reference frame per GOP for eval
            max_retries: Max retries with different samples on decode failure
            skip_on_error: Whether to skip bad samples instead of raising
            cache_enabled: Whether to enable dataset metadata cache
            cache_dir: Cache directory for dataset metadata
            cache_eval_first_ref_only: Eval-only reference frame flag used for cache
            sources: Optional list of multi-source configs, each containing:
                - name: Unique source name (used for video_id prefix if multiple sources)
                - gop_data_root: Directory containing tar/index files and dataset_index.json
                - video_root: Directory containing original video files
                - dataset_index_path: Path to dataset_index.json (defaults to gop_data_root/dataset_index.json)
            index_build_num_workers: Number of processes to parse per-video index files
                when building split metadata on cache miss.
            index_build_chunksize: Multiprocessing chunksize for index parsing tasks.
            index_build_progress_interval: Progress logging interval (in processed videos)
                while parsing split metadata.
        """
        super().__init__()

        self.max_residual_frames = max_residual_frames
        self.curriculum_enabled = curriculum_enabled
        self.curriculum_state = CurriculumState(
            enabled=curriculum_enabled,
            max_residual_frames=max_residual_frames,
        )
        self.reference_frame_mode = reference_frame_mode
        self.transform = transform
        self.image_size = image_size
        self.block_size = block_size
        self.split = split
        self.eval_first_ref_only = bool(eval_first_ref_only) and split == "val"
        self.max_retries = max_retries
        self.skip_on_error = skip_on_error
        self.index_build_num_workers = int(index_build_num_workers)
        self.index_build_chunksize = int(index_build_chunksize)
        self.index_build_progress_interval = int(index_build_progress_interval)
        self._sources: List[Dict[str, Any]] = []
        self._prefix_video_id = False

        if self.index_build_num_workers <= 0:
            raise ValueError(
                f"index_build_num_workers must be > 0, got {self.index_build_num_workers}"
            )
        if self.index_build_chunksize <= 0:
            raise ValueError(
                f"index_build_chunksize must be > 0, got {self.index_build_chunksize}"
            )
        if self.index_build_progress_interval <= 0:
            raise ValueError(
                "index_build_progress_interval must be > 0, got "
                f"{self.index_build_progress_interval}"
            )

        self.videos: List[Dict[str, Any]] = []
        self._video_tar_files: List[Path] = []
        self._video_paths: List[Path] = []
        self._video_widths = np.zeros((0,), dtype=np.int32)
        self._video_heights = np.zeros((0,), dtype=np.int32)

        self._gop_video_indices = np.zeros((0,), dtype=np.int32)
        self._gop_i_frame_offsets = np.zeros((0,), dtype=np.int64)
        self._gop_i_frame_sizes = np.zeros((0,), dtype=np.int32)
        self._gop_p_frame_starts = np.zeros((0,), dtype=np.int64)
        self._gop_p_frame_counts = np.zeros((0,), dtype=np.int32)
        self._gop_prefix_sums = np.zeros((1,), dtype=np.int64)

        self._p_frame_frame_indices = np.zeros((0,), dtype=np.int32)
        self._p_frame_mv_offsets = np.zeros((0,), dtype=np.int64)
        self._p_frame_mv_sizes = np.zeros((0,), dtype=np.int32)
        self._p_frame_res_offsets = np.zeros((0,), dtype=np.int64)
        self._p_frame_res_sizes = np.zeros((0,), dtype=np.int32)

        self._total_samples = 0

        valid_modes = {"i_frame", "sliding_window"}
        if self.reference_frame_mode not in valid_modes:
            raise ValueError(
                "reference_frame_mode must be one of "
                f"{sorted(valid_modes)}, got {self.reference_frame_mode}"
            )

        cache_eval_first_ref_only = (
            bool(eval_first_ref_only)
            if cache_eval_first_ref_only is None
            else bool(cache_eval_first_ref_only)
        )

        normalized_sources = self._normalize_sources(
            gop_data_root=gop_data_root,
            video_root=video_root,
            dataset_index_path=dataset_index_path,
            sources=sources,
        )
        self._sources = normalized_sources
        self._prefix_video_id = len(normalized_sources) > 1

        self.gop_data_root = normalized_sources[0]["gop_data_root"]
        self.video_root = normalized_sources[0]["video_root"]

        cache_hit = False
        cache_key_info: Optional[Dict[str, Any]] = None
        cache_path: Optional[Path] = None
        lock_path: Optional[Path] = None

        is_distributed = (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        )
        rank = dist.get_rank() if is_distributed else 0

        if cache_enabled:
            cache_key_info = self._build_cache_key_info(
                sources=normalized_sources,
                val_ratio=val_ratio,
                seed=seed,
                cache_eval_first_ref_only=cache_eval_first_ref_only,
            )
            cache_root = Path(cache_dir) if cache_dir else _default_cache_dir()
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_key = _make_cache_key_digest(cache_key_info)
            cache_stem = (
                "multi"
                if len(normalized_sources) > 1
                else normalized_sources[0]["dataset_index_path"].stem
            )
            cache_path = cache_root / f"{cache_stem}_{cache_key}.pt"
            lock_path = cache_path.with_name(cache_path.name + ".lock")

            cache_hit = self._try_load_cache(
                cache_path,
                cache_key_info,
                split,
                log_errors=True,
            )

            if not cache_hit:
                if is_distributed and rank != 0:
                    self._wait_for_cache_ready(
                        cache_path,
                        cache_key_info,
                        split,
                        timeout_sec=3600.0,
                        poll_interval_sec=2.0,
                    )
                    cache_hit = True
                else:
                    while True:
                        if self._try_acquire_cache_lock(lock_path):
                            try:
                                cache_hit = self._try_load_cache(
                                    cache_path,
                                    cache_key_info,
                                    split,
                                    log_errors=False,
                                )
                                if cache_hit:
                                    break
                                splits = self._build_splits(
                                    sources=normalized_sources,
                                    val_ratio=val_ratio,
                                    seed=seed,
                                    cache_eval_first_ref_only=cache_eval_first_ref_only,
                                )
                                if split not in splits:
                                    raise ValueError(f"Unknown split: {split}")
                                self._apply_split_data(splits[split])

                                cache_payload = {
                                    "meta": {
                                        "version": DATASET_CACHE_VERSION,
                                        "key": cache_key_info,
                                        "created_at": datetime.now(timezone.utc).isoformat(),
                                    },
                                    "splits": splits,
                                }
                                tmp_path = cache_path.with_suffix(
                                    f"{cache_path.suffix}.tmp.{os.getpid()}"
                                )
                                torch.save(cache_payload, tmp_path)
                                os.replace(tmp_path, cache_path)
                                logger.info(f"Dataset cache saved: {cache_path}")
                                cache_hit = True
                            finally:
                                self._release_cache_lock(lock_path)
                            break

                        cache_hit = self._wait_for_cache(
                            cache_path,
                            lock_path,
                            cache_key_info,
                            split,
                            timeout_sec=3600.0,
                            poll_interval_sec=2.0,
                        )
                        if cache_hit:
                            break

        if not cache_hit:
            splits = self._build_splits(
                sources=normalized_sources,
                val_ratio=val_ratio,
                seed=seed,
                cache_eval_first_ref_only=cache_eval_first_ref_only,
            )
            if split not in splits:
                raise ValueError(f"Unknown split: {split}")
            self._apply_split_data(splits[split])

        self._log_multisource_split_stats(
            split=split,
            cache_hit=cache_hit,
        )
        
        logger.info(
            f"GOPResidualDataset [{split}]: "
            f"{len(self)} samples from {len(self.videos)} videos, "
            f"max_residual_frames={max_residual_frames}, "
            f"reference_frame_mode={self.reference_frame_mode}, "
            f"curriculum_enabled={curriculum_enabled}, "
            f"eval_first_ref_only={self.eval_first_ref_only}, "
            f"max_retries={max_retries}, skip_on_error={skip_on_error}"
        )

    def _normalize_sources(
        self,
        gop_data_root: Optional[str],
        video_root: Optional[str],
        dataset_index_path: Optional[str],
        sources: Optional[List[Dict[str, str]]],
    ) -> List[Dict[str, Any]]:
        if sources is None:
            if (
                gop_data_root is None
                or video_root is None
                or dataset_index_path is None
            ):
                raise ValueError(
                    "gop_data_root, video_root, and dataset_index_path must be provided "
                    "when sources is None"
                )
            return [
                {
                    "name": Path(gop_data_root).name,
                    "gop_data_root": Path(gop_data_root),
                    "video_root": Path(video_root),
                    "dataset_index_path": Path(dataset_index_path),
                }
            ]

        if not sources:
            raise ValueError("sources must be a non-empty list when provided")

        normalized_sources: List[Dict[str, Any]] = []
        seen_names: set[str] = set()
        for source in sources:
            name = source.get("name", None)
            if name is None or str(name).strip() == "":
                raise ValueError("Each source must have a non-empty 'name'")
            name = str(name)
            if name in seen_names:
                raise ValueError(f"Duplicate source name in sources: {name}")
            seen_names.add(name)

            gop_root_value = source.get("gop_data_root", None)
            if gop_root_value is None or str(gop_root_value).strip() == "":
                raise ValueError(f"Source {name} missing 'gop_data_root'")
            video_root_value = source.get("video_root", None)
            if video_root_value is None or str(video_root_value).strip() == "":
                raise ValueError(f"Source {name} missing 'video_root'")

            gop_root_path = Path(str(gop_root_value))
            video_root_path = Path(str(video_root_value))
            dataset_index_value = source.get("dataset_index_path", None)
            if dataset_index_value is None or str(dataset_index_value).strip() == "":
                dataset_index = gop_root_path / "dataset_index.json"
            else:
                dataset_index = Path(str(dataset_index_value))

            normalized_sources.append(
                {
                    "name": name,
                    "gop_data_root": gop_root_path,
                    "video_root": video_root_path,
                    "dataset_index_path": dataset_index,
                }
            )

        normalized_sources.sort(key=lambda s: s["name"])
        return normalized_sources

    def _build_cache_key_info(
        self,
        sources: List[Dict[str, Any]],
        val_ratio: float,
        seed: int,
        cache_eval_first_ref_only: bool,
    ) -> Dict[str, Any]:
        source_infos = []
        for source in sources:
            dataset_index_path = Path(source["dataset_index_path"])
            stat = dataset_index_path.stat()
            source_infos.append(
                {
                    "name": str(source["name"]),
                    "dataset_index_path": str(dataset_index_path.resolve()),
                    "dataset_index_mtime_ns": stat.st_mtime_ns,
                    "dataset_index_size": stat.st_size,
                    "gop_data_root": str(Path(source["gop_data_root"]).resolve()),
                    "video_root": str(Path(source["video_root"]).resolve()),
                }
            )
        source_infos.sort(key=lambda s: s["name"])

        return {
            "version": DATASET_CACHE_VERSION,
            "sources": source_infos,
            "reference_frame_mode": self.reference_frame_mode,
            "max_residual_frames": self.max_residual_frames,
            "curriculum_enabled": self.curriculum_enabled,
            "val_ratio": float(val_ratio),
            "seed": int(seed),
            "eval_first_ref_only": bool(cache_eval_first_ref_only),
        }

    def _build_splits(
        self,
        sources: List[Dict[str, Any]],
        val_ratio: float,
        seed: int,
        cache_eval_first_ref_only: bool,
    ) -> Dict[str, Dict[str, Any]]:
        all_videos: List[Dict[str, Any]] = []

        for source_idx, source in enumerate(sources):
            dataset_index_path = Path(source["dataset_index_path"])
            with open(dataset_index_path, "r") as f:
                dataset_index = json.load(f)

            videos = dataset_index["videos"]
            if len(sources) > 1:
                logger.info(
                    "Loaded dataset source "
                    f"[{source_idx + 1}/{len(sources)}]: "
                    f"name={source['name']} videos={len(videos)} "
                    f"gop_data_root={source['gop_data_root']} "
                    f"dataset_index_path={dataset_index_path} "
                    f"video_root={source['video_root']}"
                )
            for video_info in videos:
                original_video_id = video_info["video_id"]
                if self._prefix_video_id:
                    video_id = f"{source['name']}/{original_video_id}"
                else:
                    video_id = original_video_id

                relative_path = video_info["relative_path"]
                tar_file = Path(source["gop_data_root"]) / video_info["tar_file"]
                index_file = Path(source["gop_data_root"]) / video_info["index_file"]
                video_path = Path(source["video_root"]) / relative_path

                all_videos.append(
                    {
                        "video_id": str(video_id),
                        "relative_path": str(relative_path),
                        "tar_file": str(tar_file),
                        "index_file": str(index_file),
                        "video_path": str(video_path),
                        "width": int(video_info["width"]),
                        "height": int(video_info["height"]),
                    }
                )

        random.seed(seed)
        indices = list(range(len(all_videos)))
        random.shuffle(indices)

        val_size = int(len(indices) * val_ratio)
        split_videos: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
        for pos, video_idx in enumerate(indices):
            split_name = "val" if pos < val_size else "train"
            split_videos[split_name].append(all_videos[video_idx])

        splits = {
            "train": self._build_split_index(
                split_videos=split_videos["train"],
                split_name="train",
                cache_eval_first_ref_only=cache_eval_first_ref_only,
            ),
            "val": self._build_split_index(
                split_videos=split_videos["val"],
                split_name="val",
                cache_eval_first_ref_only=cache_eval_first_ref_only,
            ),
        }
        return splits

    def _log_multisource_split_stats(self, *, split: str, cache_hit: bool) -> None:
        if not self._prefix_video_id:
            return
        if not self._sources:
            return

        source_names = [str(source["name"]) for source in self._sources]
        source_name_to_idx = {name: idx for idx, name in enumerate(source_names)}
        match_names = sorted(source_names, key=len, reverse=True)

        video_source_indices = np.full((len(self.videos),), -1, dtype=np.int32)
        for video_idx, video_info in enumerate(self.videos):
            video_id = str(video_info.get("video_id", ""))
            matched = None
            for name in match_names:
                if video_id.startswith(f"{name}/"):
                    matched = name
                    break
            if matched is None:
                raise ValueError(
                    "Failed to infer source from video_id in multi-source mode: "
                    f"video_id={video_id} sources={source_names}"
                )
            video_source_indices[video_idx] = int(source_name_to_idx[matched])

        source_video_counts = np.zeros((len(source_names),), dtype=np.int64)
        np.add.at(source_video_counts, video_source_indices, 1)

        source_sample_counts = np.zeros((len(source_names),), dtype=np.int64)
        if len(self.videos) > 0 and self._gop_video_indices.size > 0 and self._gop_prefix_sums.size > 1:
            gop_sample_counts = np.diff(self._gop_prefix_sums.astype(np.int64))
            video_sample_counts = np.zeros((len(self.videos),), dtype=np.int64)
            np.add.at(video_sample_counts, self._gop_video_indices, gop_sample_counts)
            np.add.at(source_sample_counts, video_source_indices, video_sample_counts)

        logger.info(
            f"Multi-source split breakdown [{split}] (cache_hit={cache_hit}): "
            f"sources={len(source_names)}"
        )
        for idx, name in enumerate(source_names):
            logger.info(
                f"Source [{idx + 1}/{len(source_names)}] {name}: "
                f"videos={int(source_video_counts[idx])} "
                f"samples={int(source_sample_counts[idx])}"
            )

    def _build_split_index(
        self,
        split_videos: List[Dict[str, Any]],
        split_name: str,
        cache_eval_first_ref_only: bool,
    ) -> Dict[str, Any]:
        eval_first_ref_only = split_name == "val" and bool(cache_eval_first_ref_only)

        gop_video_indices: List[int] = []
        gop_i_frame_offsets: List[int] = []
        gop_i_frame_sizes: List[int] = []
        gop_p_frame_starts: List[int] = []
        gop_p_frame_counts: List[int] = []
        gop_sample_counts: List[int] = []

        p_frame_frame_indices: List[int] = []
        p_frame_mv_offsets: List[int] = []
        p_frame_mv_sizes: List[int] = []
        p_frame_res_offsets: List[int] = []
        p_frame_res_sizes: List[int] = []
        total_videos = len(split_videos)
        start_time = time.time()
        processed_videos = 0

        def _append_video_result(video_idx: int, parsed: Dict[str, List[int]]) -> None:
            local_gop_i_offsets = parsed["gop_i_frame_offsets"]
            local_gop_i_sizes = parsed["gop_i_frame_sizes"]
            local_gop_p_counts = parsed["gop_p_frame_counts"]
            local_gop_sample_counts = parsed["gop_sample_counts"]

            local_p_frame_indices = parsed["p_frame_frame_indices"]
            local_p_mv_offsets = parsed["p_frame_mv_offsets"]
            local_p_mv_sizes = parsed["p_frame_mv_sizes"]
            local_p_res_offsets = parsed["p_frame_res_offsets"]
            local_p_res_sizes = parsed["p_frame_res_sizes"]

            if not (
                len(local_gop_i_offsets)
                == len(local_gop_i_sizes)
                == len(local_gop_p_counts)
                == len(local_gop_sample_counts)
            ):
                raise ValueError(
                    "Corrupted index parsing result: inconsistent GOP list lengths "
                    f"for split={split_name} video_idx={video_idx}"
                )

            if not (
                len(local_p_frame_indices)
                == len(local_p_mv_offsets)
                == len(local_p_mv_sizes)
                == len(local_p_res_offsets)
                == len(local_p_res_sizes)
            ):
                raise ValueError(
                    "Corrupted index parsing result: inconsistent P-frame list lengths "
                    f"for split={split_name} video_idx={video_idx}"
                )

            expected_p_count = int(sum(local_gop_p_counts))
            if expected_p_count != len(local_p_frame_indices):
                raise ValueError(
                    "Corrupted index parsing result: GOP P-frame counts do not match "
                    f"flattened P-frames for split={split_name} video_idx={video_idx}"
                )

            base_p_start = len(p_frame_frame_indices)
            consumed_local_p = 0
            for gop_idx in range(len(local_gop_i_offsets)):
                local_p_count = int(local_gop_p_counts[gop_idx])
                gop_video_indices.append(video_idx)
                gop_i_frame_offsets.append(int(local_gop_i_offsets[gop_idx]))
                gop_i_frame_sizes.append(int(local_gop_i_sizes[gop_idx]))
                gop_p_frame_starts.append(base_p_start + consumed_local_p)
                gop_p_frame_counts.append(local_p_count)
                gop_sample_counts.append(int(local_gop_sample_counts[gop_idx]))
                consumed_local_p += local_p_count

            p_frame_frame_indices.extend(int(v) for v in local_p_frame_indices)
            p_frame_mv_offsets.extend(int(v) for v in local_p_mv_offsets)
            p_frame_mv_sizes.extend(int(v) for v in local_p_mv_sizes)
            p_frame_res_offsets.extend(int(v) for v in local_p_res_offsets)
            p_frame_res_sizes.extend(int(v) for v in local_p_res_sizes)

        worker_args = [
            (
                str(video_info["index_file"]),
                str(self.reference_frame_mode),
                bool(self.curriculum_enabled),
                int(self.max_residual_frames),
                bool(eval_first_ref_only),
            )
            for video_info in split_videos
        ]

        if self.index_build_num_workers > 1 and total_videos > 0:
            logger.info(
                "Building split index in multiprocessing mode: "
                f"split={split_name} videos={total_videos} "
                f"workers={self.index_build_num_workers} "
                f"chunksize={self.index_build_chunksize}"
            )
            with mp.Pool(processes=self.index_build_num_workers) as pool:
                for video_idx, parsed in enumerate(
                    pool.imap(
                        _parse_video_index_worker,
                        worker_args,
                        chunksize=self.index_build_chunksize,
                    )
                ):
                    _append_video_result(video_idx, parsed)
                    processed_videos += 1
                    self._log_split_build_progress(
                        split_name=split_name,
                        processed=processed_videos,
                        total=total_videos,
                        start_time=start_time,
                    )
        else:
            if total_videos > 0:
                logger.info(
                    "Building split index in single-process mode: "
                    f"split={split_name} videos={total_videos}"
                )
            for video_idx, args in enumerate(worker_args):
                parsed = _parse_video_index_worker(args)
                _append_video_result(video_idx, parsed)
                processed_videos += 1
                self._log_split_build_progress(
                    split_name=split_name,
                    processed=processed_videos,
                    total=total_videos,
                    start_time=start_time,
                )

        prefix_sums = np.zeros((len(gop_sample_counts) + 1,), dtype=np.int64)
        if gop_sample_counts:
            prefix_sums[1:] = np.cumsum(
                np.asarray(gop_sample_counts, dtype=np.int64),
                dtype=np.int64,
            )

        return {
            "videos": split_videos,
            "gop_video_indices": np.asarray(gop_video_indices, dtype=np.int32),
            "gop_i_frame_offsets": np.asarray(gop_i_frame_offsets, dtype=np.int64),
            "gop_i_frame_sizes": np.asarray(gop_i_frame_sizes, dtype=np.int32),
            "gop_p_frame_starts": np.asarray(gop_p_frame_starts, dtype=np.int64),
            "gop_p_frame_counts": np.asarray(gop_p_frame_counts, dtype=np.int32),
            "gop_prefix_sums": prefix_sums,
            "p_frame_frame_indices": np.asarray(p_frame_frame_indices, dtype=np.int32),
            "p_frame_mv_offsets": np.asarray(p_frame_mv_offsets, dtype=np.int64),
            "p_frame_mv_sizes": np.asarray(p_frame_mv_sizes, dtype=np.int32),
            "p_frame_res_offsets": np.asarray(p_frame_res_offsets, dtype=np.int64),
            "p_frame_res_sizes": np.asarray(p_frame_res_sizes, dtype=np.int32),
        }

    def _log_split_build_progress(
        self,
        *,
        split_name: str,
        processed: int,
        total: int,
        start_time: float,
    ) -> None:
        if total <= 0:
            return
        if processed < total and processed % self.index_build_progress_interval != 0:
            return

        elapsed = time.time() - start_time
        rate = (processed / elapsed) if elapsed > 0 else 0.0
        remaining = total - processed
        eta = (remaining / rate) if rate > 0 else math.inf
        eta_text = f"{eta:.1f}s" if math.isfinite(eta) else "inf"
        logger.info(
            "Split index build progress: "
            f"split={split_name} processed={processed}/{total} "
            f"elapsed={elapsed:.1f}s ETA={eta_text}"
        )

    def _apply_split_data(self, split_data: Dict[str, Any]) -> None:
        self.videos = split_data.get("videos", [])
        self._video_tar_files = [Path(v["tar_file"]) for v in self.videos]
        self._video_paths = [Path(v["video_path"]) for v in self.videos]
        self._video_widths = np.asarray(
            [int(v["width"]) for v in self.videos],
            dtype=np.int32,
        )
        self._video_heights = np.asarray(
            [int(v["height"]) for v in self.videos],
            dtype=np.int32,
        )

        self._gop_video_indices = np.asarray(
            split_data.get("gop_video_indices", []),
            dtype=np.int32,
        )
        self._gop_i_frame_offsets = np.asarray(
            split_data.get("gop_i_frame_offsets", []),
            dtype=np.int64,
        )
        self._gop_i_frame_sizes = np.asarray(
            split_data.get("gop_i_frame_sizes", []),
            dtype=np.int32,
        )
        self._gop_p_frame_starts = np.asarray(
            split_data.get("gop_p_frame_starts", []),
            dtype=np.int64,
        )
        self._gop_p_frame_counts = np.asarray(
            split_data.get("gop_p_frame_counts", []),
            dtype=np.int32,
        )
        self._gop_prefix_sums = np.asarray(
            split_data.get("gop_prefix_sums", [0]),
            dtype=np.int64,
        )

        self._p_frame_frame_indices = np.asarray(
            split_data.get("p_frame_frame_indices", []),
            dtype=np.int32,
        )
        self._p_frame_mv_offsets = np.asarray(
            split_data.get("p_frame_mv_offsets", []),
            dtype=np.int64,
        )
        self._p_frame_mv_sizes = np.asarray(
            split_data.get("p_frame_mv_sizes", []),
            dtype=np.int32,
        )
        self._p_frame_res_offsets = np.asarray(
            split_data.get("p_frame_res_offsets", []),
            dtype=np.int64,
        )
        self._p_frame_res_sizes = np.asarray(
            split_data.get("p_frame_res_sizes", []),
            dtype=np.int32,
        )

        self._total_samples = int(self._gop_prefix_sums[-1]) if self._gop_prefix_sums.size else 0

    def _locate_gop_and_offset(self, idx: int) -> Tuple[int, int]:
        gop_idx = int(np.searchsorted(self._gop_prefix_sums, idx, side="right") - 1)
        within = int(idx - int(self._gop_prefix_sums[gop_idx]))
        return gop_idx, within

    def _try_load_cache(
        self,
        cache_path: Path,
        cache_key_info: Dict[str, Any],
        split: str,
        *,
        log_errors: bool,
    ) -> bool:
        if not cache_path.exists():
            return False
        try:
            try:
                cache_data = torch.load(
                    cache_path,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                cache_data = torch.load(cache_path, map_location="cpu")
        except Exception as exc:
            if log_errors:
                logger.warning(
                    f"Failed to read dataset cache: {cache_path} error={exc}"
                )
            return False

        meta = cache_data.get("meta", {})
        if meta.get("version") != DATASET_CACHE_VERSION or meta.get("key") != cache_key_info:
            return False

        split_data = cache_data.get("splits", {}).get(split, None)
        if not split_data:
            return False

        self._apply_split_data(split_data)
        logger.info(
            f"Dataset cache hit: {cache_path} split={split} samples={len(self)}"
        )
        return True

    def _try_acquire_cache_lock(self, lock_path: Path) -> bool:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()}\n")
        return True

    def _release_cache_lock(self, lock_path: Path) -> None:
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            return

    def _wait_for_cache(
        self,
        cache_path: Path,
        lock_path: Path,
        cache_key_info: Dict[str, Any],
        split: str,
        timeout_sec: float,
        poll_interval_sec: float,
    ) -> bool:
        start_time = time.time()
        while True:
            if self._try_load_cache(
                cache_path,
                cache_key_info,
                split,
                log_errors=False,
            ):
                return True
            if not lock_path.exists():
                return False
            if time.time() - start_time > timeout_sec:
                raise RuntimeError(
                    "Timeout waiting for dataset cache lock: "
                    f"lock={lock_path} cache={cache_path}"
                )
            time.sleep(poll_interval_sec)

    def _wait_for_cache_ready(
        self,
        cache_path: Path,
        cache_key_info: Dict[str, Any],
        split: str,
        timeout_sec: float,
        poll_interval_sec: float,
    ) -> None:
        start_time = time.time()
        while True:
            if self._try_load_cache(
                cache_path,
                cache_key_info,
                split,
                log_errors=False,
            ):
                return
            if time.time() - start_time > timeout_sec:
                raise RuntimeError(
                    "Timeout waiting for dataset cache to be built by rank0: "
                    f"cache={cache_path} split={split}"
                )
            time.sleep(poll_interval_sec)

    def __len__(self) -> int:
        return self._total_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a sample.

        Returns:
            Dictionary containing:
            - ref_frame: I-frame (3, H, W)
            - target_frame: Randomly sampled P-frame (3, H, W)
            - residual_frames: All residual frames from first P-frame to target (N, 5, H, W)
                              [R, G, B, MV_X, MV_Y] for each frame, where N <= max_residual_frames
            - time_indices: Time indices for residual frames (N,)
        """
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            if self._total_samples <= 0:
                raise RuntimeError("Dataset is empty")
            sample_idx = (
                idx if attempt == 0 else random.randint(0, self._total_samples - 1)
            )
            gop_idx, within_gop = self._locate_gop_and_offset(sample_idx)
            try:
                return self._load_sample(
                    gop_idx,
                    within_gop,
                    sample_idx=sample_idx,
                    requested_idx=idx,
                    attempt=attempt,
                )
            except Exception as exc:
                last_exc = exc
                video_idx = (
                    int(self._gop_video_indices[gop_idx])
                    if 0 <= gop_idx < int(self._gop_video_indices.size)
                    else -1
                )
                video_path = (
                    self._video_paths[video_idx]
                    if 0 <= video_idx < len(self._video_paths)
                    else "unknown"
                )
                logger.warning(
                    "Failed to load sample, retrying: "
                    f"idx={sample_idx} attempt={attempt + 1}/"
                    f"{self.max_retries + 1} video={video_path} error={exc}"
                )
                if not self.skip_on_error:
                    raise

        raise RuntimeError(
            f"Exceeded max_retries={self.max_retries} for dataset sample"
        ) from last_exc

    def set_curriculum(
        self,
        enabled: Optional[bool] = None,
        max_residual_frames: Optional[int] = None,
        short_max: Optional[int] = None,
        short_prob: Optional[float] = None,
        force_num_residual_frames: Optional[int] = None,
    ) -> None:
        self.curriculum_state.update(
            enabled=enabled,
            max_residual_frames=max_residual_frames,
            short_max=short_max,
            short_prob=short_prob,
            force_num_residual_frames=force_num_residual_frames,
        )

    def clear_forced_length(self) -> None:
        self.curriculum_state.update(force_num_residual_frames=0)

    def _load_sample(
        self,
        gop_idx: int,
        within_gop: int,
        *,
        sample_idx: int,
        requested_idx: int,
        attempt: int,
    ) -> Dict[str, Any]:
        """Load a single sample; raise on any decode errors."""
        video_idx = int(self._gop_video_indices[gop_idx])
        tar_file = self._video_tar_files[video_idx]
        video_path = self._video_paths[video_idx]
        width = int(self._video_widths[video_idx])
        height = int(self._video_heights[video_idx])
        video_id = (
            self.videos[video_idx].get("video_id", None)
            if 0 <= video_idx < len(self.videos)
            and isinstance(self.videos[video_idx], dict)
            else None
        )

        i_frame_offset = int(self._gop_i_frame_offsets[gop_idx])
        i_frame_size = int(self._gop_i_frame_sizes[gop_idx])
        p_start = int(self._gop_p_frame_starts[gop_idx])
        num_p_frames = int(self._gop_p_frame_counts[gop_idx])

        meta: Dict[str, Any] = {
            "split": str(self.split),
            "dataset_idx": int(sample_idx),
            "requested_idx": int(requested_idx),
            "attempt": int(attempt),
            "video_idx": int(video_idx),
            "video_id": str(video_id) if video_id is not None else None,
            "video_path": str(video_path),
            "tar_file": str(tar_file),
            "gop_idx": int(gop_idx),
            "within_gop": int(within_gop),
            "reference_frame_mode": str(self.reference_frame_mode),
            "num_p_frames": int(num_p_frames),
        }

        if self.reference_frame_mode == "i_frame":
            # Randomly select a target P-frame from all available P-frames
            max_len = min(num_p_frames, self.max_residual_frames)
            target_len = _sample_curriculum_length(max_len, self.curriculum_state)
            target_p_idx = target_len - 1

            # Load I-frame (reference frame)
            ref_frame = self._load_i_frame(tar_file, i_frame_offset, i_frame_size)
            residual_start_idx = 0
            num_loaded_frames = target_len
            meta.update(
                {
                    "target_len": int(target_len),
                    "target_p_idx": int(target_p_idx),
                    "residual_start_idx": int(residual_start_idx),
                    "num_loaded_frames": int(num_loaded_frames),
                }
            )
        else:
            ref_pos = 0 if self.eval_first_ref_only else within_gop
            if self.curriculum_enabled:
                max_ref_pos = num_p_frames - 1
            else:
                max_ref_pos = num_p_frames - self.max_residual_frames
            if ref_pos < 0 or ref_pos > max_ref_pos:
                raise ValueError(
                    f"Invalid ref_pos={ref_pos} for GOP with {num_p_frames} P frames"
                )
            max_len = min(self.max_residual_frames, num_p_frames - ref_pos)
            if max_len <= 0:
                raise ValueError(
                    f"Invalid max_len={max_len} for ref_pos={ref_pos} "
                    f"with {num_p_frames} P frames"
                )
            target_offset = _sample_curriculum_length(max_len, self.curriculum_state)
            target_pos = ref_pos + target_offset
            if target_pos > num_p_frames:
                raise ValueError(
                    f"Invalid target_pos={target_pos} for ref_pos={ref_pos} "
                    f"with {num_p_frames} P frames"
                )
            target_p_idx = target_pos - 1

            if ref_pos == 0:
                ref_frame = self._load_i_frame(
                    tar_file,
                    i_frame_offset,
                    i_frame_size,
                )
                meta["ref_is_i_frame"] = True
            else:
                ref_frame_idx = int(
                    self._p_frame_frame_indices[p_start + ref_pos - 1]
                )
                ref_frame = self._load_video_frame(video_path, ref_frame_idx)
                meta["ref_is_i_frame"] = False
                meta["ref_frame_idx"] = int(ref_frame_idx)

            residual_start_idx = ref_pos
            num_loaded_frames = target_offset
            meta.update(
                {
                    "ref_pos": int(ref_pos),
                    "target_offset": int(target_offset),
                    "target_pos": int(target_pos),
                    "target_p_idx": int(target_p_idx),
                    "residual_start_idx": int(residual_start_idx),
                    "num_loaded_frames": int(num_loaded_frames),
                }
            )

        # Load target P-frame from original video
        target_frame_idx = int(self._p_frame_frame_indices[p_start + target_p_idx])
        target_frame = self._load_video_frame(video_path, target_frame_idx)
        meta["target_frame_idx"] = int(target_frame_idx)

        # Load all residual frames in order (no gaps)
        meta["residual_frame_indices"] = [
            int(self._p_frame_frame_indices[p_start + p_idx])
            for p_idx in range(residual_start_idx, target_p_idx + 1)
        ]
        residual_frames = []
        for p_idx in range(residual_start_idx, target_p_idx + 1):
            pf_pos = p_start + p_idx
            mv_offset = int(self._p_frame_mv_offsets[pf_pos])
            mv_size = int(self._p_frame_mv_sizes[pf_pos])
            res_offset = int(self._p_frame_res_offsets[pf_pos])
            res_size = int(self._p_frame_res_sizes[pf_pos])

            mv = self._load_motion_vector(
                tar_file,
                mv_offset,
                mv_size,
                width,
                height,
            )
            res_image = self._load_residual(tar_file, res_offset, res_size)

            # Combine into 5-channel representation: [R, G, B, MV_X, MV_Y]
            residual_frame = self._combine_residual_mv(res_image, mv)
            residual_frames.append(residual_frame)

        # Stack residual frames
        residual_frames = torch.stack(residual_frames, dim=0)

        # Time indices (0-based, relative positions in the sequence)
        time_indices = torch.arange(
            num_loaded_frames,
            dtype=torch.long
        )

        # Resize to expected image_size if needed
        if ref_frame.shape[1] != self.image_size or ref_frame.shape[2] != self.image_size:
            ref_frame = self._resize_frame(ref_frame, self.image_size)
            target_frame = self._resize_frame(target_frame, self.image_size)
            # Resize each residual frame
            residual_frames_resized = []
            for i in range(residual_frames.shape[0]):
                residual_frames_resized.append(
                    self._resize_frame(residual_frames[i], self.image_size)
                )
            residual_frames = torch.stack(residual_frames_resized, dim=0)

        # Apply transforms if provided
        if self.transform is not None:
            ref_frame, target_frame, residual_frames = self.transform(
                ref_frame, target_frame, residual_frames
            )

        return {
            "ref_frame": ref_frame,
            "target_frame": target_frame,
            "residual_frames": residual_frames,
            "time_indices": time_indices,
            "meta": meta,
        }

    def _resize_frame(self, frame: torch.Tensor, size: int) -> torch.Tensor:
        """
        Resize frame to square size.
        
        Args:
            frame: (C, H, W) tensor
            size: Target size (will be square)
        
        Returns:
            Resized frame (C, size, size)
        """
        # Add batch dimension
        frame = frame.unsqueeze(0)
        
        # Resize using bilinear interpolation
        frame = F.interpolate(
            frame,
            size=(size, size),
            mode='bilinear',
            align_corners=False
        )
        
        # Remove batch dimension
        frame = frame.squeeze(0)
        
        return frame

    def _load_i_frame(
        self, tar_path: Path, i_frame_offset: int, i_frame_size: int
    ) -> torch.Tensor:
        """Load I-frame from tar file."""
        with open(tar_path, "rb") as f:
            f.seek(i_frame_offset)
            i_frame_bytes = f.read(i_frame_size)
        
        # Decode JPEG
        img = cv2.imdecode(
            np.frombuffer(i_frame_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )
        if img is None:
            raise ValueError(f"Failed to decode I-frame from {tar_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor and normalize to [-1, 1]
        # Following SigLIP preprocessing: (x / 255 - 0.5) / 0.5
        tensor = torch.from_numpy(img).float()
        tensor = (tensor / 255.0 - 0.5) / 0.5  # [0, 255] -> [-1, 1]
        tensor = tensor.permute(2, 0, 1)  # HWC -> CHW
        
        return tensor

    def _load_video_frame(self, video_path: Path, frame_idx: int) -> torch.Tensor:
        """Load a specific frame from original video."""
        import av

        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream found: {video_path}")

            stream = container.streams.video[0]
            rate = stream.average_rate or stream.base_rate or stream.guessed_rate
            time_base = stream.time_base
            start_pts = int(stream.start_time or 0)

            rgb_frame = None
            if rate is not None and time_base is not None and float(rate) > 0.0:
                target_pts = int(frame_idx / float(rate) / float(time_base)) + start_pts
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)

                for av_frame in container.decode(stream):
                    if av_frame.pts is None:
                        continue
                    idx_est = int(
                        round(
                            (av_frame.pts - start_pts)
                            * float(time_base)
                            * float(rate)
                        )
                    )
                    if idx_est < frame_idx:
                        continue
                    bgr = av_frame.to_ndarray(format="bgr24")
                    rgb_frame = bgr[..., ::-1].copy()
                    break
            else:
                for i, av_frame in enumerate(container.decode(stream)):
                    if i == frame_idx:
                        bgr = av_frame.to_ndarray(format="bgr24")
                        rgb_frame = bgr[..., ::-1].copy()
                        break

            if rgb_frame is None:
                raise ValueError(
                    f"Failed to read frame: {video_path} (frame_idx={frame_idx})"
                )
        
        # Convert to tensor and normalize to [-1, 1]
        # Following SigLIP preprocessing: (x / 255 - 0.5) / 0.5
        tensor = torch.from_numpy(rgb_frame).float()
        tensor = (tensor / 255.0 - 0.5) / 0.5  # [0, 255] -> [-1, 1]
        tensor = tensor.permute(2, 0, 1)  # HWC -> CHW
        
        return tensor

    def _load_motion_vector(
        self,
        tar_path: Path,
        mv_offset: int,
        mv_size: int,
        width: int,
        height: int,
    ) -> torch.Tensor:
        """Load motion vectors from tar file."""
        with open(tar_path, "rb") as f:
            f.seek(mv_offset)
            mv_bytes = f.read(mv_size)
        
        # Decode motion vectors (int16 pairs)
        mb_width = (width + self.block_size - 1) // self.block_size
        mb_height = (height + self.block_size - 1) // self.block_size
        num_mbs = mb_width * mb_height
        
        mvs = []
        for i in range(num_mbs):
            mv_x, mv_y = struct.unpack('hh', mv_bytes[i*4:(i+1)*4])
            mvs.append([mv_x, mv_y])
        
        mvs = np.array(mvs, dtype=np.float32)
        
        # Reshape to grid
        mvs = mvs.reshape(mb_height, mb_width, 2)
        
        # Upsample to full resolution
        mvs_upsampled = np.zeros((height, width, 2), dtype=np.float32)
        for mb_y in range(mb_height):
            for mb_x in range(mb_width):
                y_start = mb_y * self.block_size
                x_start = mb_x * self.block_size
                y_end = min(y_start + self.block_size, height)
                x_end = min(x_start + self.block_size, width)
                
                mvs_upsampled[y_start:y_end, x_start:x_end] = mvs[mb_y, mb_x]
        
        # Convert to tensor and permute to CHW
        mv_tensor = torch.from_numpy(mvs_upsampled).permute(2, 0, 1)
        
        # Normalize to [-1, 1] range (assuming max motion is +/- 32 pixels)
        mv_tensor = mv_tensor / 32.0
        mv_tensor = torch.clamp(mv_tensor, -1.0, 1.0)
        
        return mv_tensor

    def _load_residual(self, tar_path: Path, res_offset: int, res_size: int) -> torch.Tensor:
        """Load residual image from tar file."""
        with open(tar_path, "rb") as f:
            f.seek(res_offset)
            res_bytes = f.read(res_size)
        
        # Decode JPEG
        res_img = cv2.imdecode(
            np.frombuffer(res_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )
        if res_img is None:
            raise ValueError(f"Failed to decode residual from {tar_path}")
        res_img = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)
        
        # Convert from uint8 [0, 255] back to int16 [-255, 255]
        residual_int16 = (res_img.astype(np.float32) * 2.0 - 255.0)
        
        # Normalize to [-1, 1] for training
        residual_normalized = residual_int16 / 255.0
        
        # Convert to tensor
        tensor = torch.from_numpy(residual_normalized).float()
        tensor = tensor.permute(2, 0, 1)  # HWC -> CHW
        
        return tensor

    def _combine_residual_mv(
        self,
        residual: torch.Tensor,
        motion_vector: torch.Tensor
    ) -> torch.Tensor:
        """
        Combine residual image and motion vectors into 5-channel tensor.
        
        Args:
            residual: (3, H, W) RGB residual
            motion_vector: (2, H, W) motion vectors
        
        Returns:
            (5, H, W) combined tensor [R, G, B, MV_X, MV_Y]
        """
        return torch.cat([residual, motion_vector], dim=0)


class DummyResidualDataset(Dataset):
    """
    Dummy dataset for testing and sanity checks.

    Generates random tensors with the correct shapes and variable lengths.
    """

    def __init__(
        self,
        num_samples: int = 100,
        max_residual_frames: int = 8,
        image_size: int = 512,
        channels: int = 3,
        use_motion_vectors: bool = False,
        variable_length: bool = True,
        curriculum_enabled: bool = False,
    ):
        """
        Initialize dummy dataset.

        Args:
            num_samples: Number of samples in dataset
            max_residual_frames: Maximum number of residual frames per sample
            image_size: Image size (H = W)
            channels: Number of channels
            use_motion_vectors: Whether to include MV
            variable_length: Whether to generate variable-length sequences
            curriculum_enabled: Whether to allow curriculum-driven sampling
        """
        super().__init__()

        self.num_samples = num_samples
        self.max_residual_frames = max_residual_frames
        self.image_size = image_size
        self.channels = channels
        self.use_motion_vectors = use_motion_vectors
        self.variable_length = variable_length
        self.curriculum_state = CurriculumState(
            enabled=curriculum_enabled,
            max_residual_frames=max_residual_frames,
        )

        logger.info(
            f"DummyResidualDataset: {num_samples} samples, "
            f"size={image_size}, max_residuals={max_residual_frames}, "
            f"variable_length={variable_length}, curriculum_enabled={curriculum_enabled}"
        )

    def set_curriculum(
        self,
        enabled: Optional[bool] = None,
        max_residual_frames: Optional[int] = None,
        short_max: Optional[int] = None,
        short_prob: Optional[float] = None,
        force_num_residual_frames: Optional[int] = None,
    ) -> None:
        self.curriculum_state.update(
            enabled=enabled,
            max_residual_frames=max_residual_frames,
            short_max=short_max,
            short_prob=short_prob,
            force_num_residual_frames=force_num_residual_frames,
        )

    def clear_forced_length(self) -> None:
        self.curriculum_state.update(force_num_residual_frames=0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate random sample with potentially variable length."""
        # Set seed for reproducibility (same idx -> same sample)
        gen = torch.Generator().manual_seed(idx)

        ref_frame = torch.rand(
            self.channels, self.image_size, self.image_size, generator=gen
        )
        target_frame = torch.rand(
            self.channels, self.image_size, self.image_size, generator=gen
        )
        
        # Determine number of residual frames for this sample
        if self.curriculum_state.enabled.value == 1:
            num_residual_frames = _sample_curriculum_length(
                self.max_residual_frames,
                self.curriculum_state,
            )
        elif self.variable_length:
            # Generate variable lengths from 1 to max_residual_frames
            num_residual_frames = (idx % self.max_residual_frames) + 1
        else:
            num_residual_frames = self.max_residual_frames
        
        # For residual frames: 5 channels if using MV, else 3
        residual_channels = 5 if self.use_motion_vectors else 3
        residual_frames = torch.rand(
            num_residual_frames,
            residual_channels,
            self.image_size,
            self.image_size,
            generator=gen,
        )

        time_indices = torch.arange(num_residual_frames)

        output = {
            "ref_frame": ref_frame,
            "target_frame": target_frame,
            "residual_frames": residual_frames,
            "time_indices": time_indices,
        }

        return output


class OverfitDataset(Dataset):
    """
    Dataset that returns the same sample repeatedly.

    Useful for overfitting sanity checks.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        sample_idx: int = 0,
        virtual_size: int = 1000,
    ):
        """
        Initialize overfit dataset.

        Args:
            base_dataset: Base dataset to sample from
            sample_idx: Index of sample to return
            virtual_size: Virtual size of dataset
        """
        super().__init__()

        self.sample = base_dataset[sample_idx]
        self.virtual_size = virtual_size

        logger.info(
            f"OverfitDataset: repeating sample {sample_idx}, "
            f"virtual_size={virtual_size}"
        )

    def __len__(self) -> int:
        return self.virtual_size

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.sample
