#!/usr/bin/env python3
"""Validate the training inputs without loading model weights or starting training."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hydra
from omegaconf import DictConfig

from vcvu.utils.config import resolve_sources, validate_training_config


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    validate_training_config(cfg)
    sources = resolve_sources(cfg.data) if cfg.data.dataset.type == "gop_residual" else []
    print(json.dumps({"status": "ok", "teacher": cfg.model.encoder.name,
                      "dataset_sources": len(sources), "output_dir": cfg.output_dir}, indent=2))


if __name__ == "__main__":
    main()
