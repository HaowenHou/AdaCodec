from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from vcvu.utils.config import resolve_sources, validate_training_config

ROOT = Path(__file__).resolve().parents[1]


def test_teacher_path_is_required():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config")
    with pytest.raises(ValueError, match="Set paths.teacher_model"):
        validate_training_config(cfg)


def test_source_discovery_and_teacher_validation(tiny_config, tmp_path):
    gop = tmp_path / "gop" / "shard_000"
    gop.mkdir(parents=True)
    (gop / "dataset_index.json").write_text('{"videos": []}')
    video = tmp_path / "rgb"
    video.mkdir()
    tiny_config.data.dataset.type = "gop_residual"
    tiny_config.paths.gop_root = str(gop.parent)
    tiny_config.paths.video_root = str(video)
    validate_training_config(tiny_config)
    sources = resolve_sources(tiny_config.data)
    assert len(sources) == 1
    assert sources[0]["name"] == "gop/shard_000"
    assert Path(sources[0]["video_root"]) == video
    (Path(tiny_config.paths.teacher_model) / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="Missing teacher weight shards"):
        validate_training_config(tiny_config)


