"""Portable input validation for the public Stage1 training entry point."""
import json
from pathlib import Path

from omegaconf import DictConfig
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue

from vcvu.data.dataset import discover_dataset_sources


def resolve_sources(data_cfg: DictConfig) -> list[dict[str, str]]:
    """Resolve explicitly configured GOP/video pairs, including shard layouts."""
    sources = []
    seen = set()
    for item in data_cfg.sources:
        if not item.get("gop_root") or not item.get("video_root"):
            raise ValueError("Each data.sources entry needs a gop_root and video_root")
        root = Path(str(item.gop_root)).expanduser().resolve()
        video = Path(str(item.video_root)).expanduser().resolve()
        if not video.is_dir():
            raise FileNotFoundError(f"Video root does not exist: {video}")
        found = discover_dataset_sources([str(root)], {root.name: str(video)})
        for source in found:
            if source["name"] in seen:
                raise ValueError(f"Duplicate source name: {source['name']}; use distinct parent directory names")
            seen.add(source["name"])
        sources.extend(found)
    if not sources:
        raise ValueError("Configure at least one data.sources entry")
    return sorted(sources, key=lambda x: x["name"])


def validate_training_config(cfg: DictConfig) -> None:
    """Check local inputs before initializing distributed workers or the model."""
    try:
        teacher = Path(str(cfg.model.encoder.name)).expanduser()
    except (InterpolationToMissingValueError, MissingMandatoryValue) as exc:
        raise ValueError("Set paths.teacher_model to a local Qwen3-VL checkpoint directory") from exc
    config_path = teacher / "config.json"
    index_path = teacher / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(f"Teacher needs config.json and model.safetensors.index.json: {teacher}")
    config = json.loads(config_path.read_text())
    if "vision_config" not in config:
        raise ValueError(f"Teacher config has no vision_config: {config_path}")
    index = json.loads(index_path.read_text())
    weights = index.get("weight_map", {})
    visual = {key: value for key, value in weights.items() if key.startswith("model.visual.")}
    if not visual:
        raise ValueError("Teacher index must contain model.visual.* weights")
    missing = [name for name in sorted(set(visual.values())) if not (teacher / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing teacher weight shards: {missing}")
    if cfg.data.dataset.type == "gop_residual" and cfg.data.get("sources", None):
        resolve_sources(cfg.data)
