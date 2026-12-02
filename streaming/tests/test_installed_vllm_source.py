"""Optional source-level check against the actual installed vLLM distribution."""
import ast
import importlib.metadata as metadata
import os
from pathlib import Path

import pytest

from adacodec_streaming.cache_patch import GUARD
from adacodec_streaming.compatibility import matches_version


def test_installed_vllm_cache_guard_and_base_api():
    explicit = os.environ.get("ADACODEC_TEST_VLLM_ROOT")
    if explicit:
        root = Path(explicit)
        infos = list(root.parent.glob("vllm-*.dist-info"))
        if len(infos) != 1:
            pytest.skip("A unique source distribution metadata directory was not found")
        distribution = metadata.PathDistribution(infos[0])
    else:
        try:
            distribution = metadata.distribution("vllm")
        except metadata.PackageNotFoundError:
            pytest.skip("Pinned vLLM is not installed in this CPU test environment")
        root = Path(distribution.locate_file("vllm"))
    if not matches_version(distribution.version, "0.22.0"):
        pytest.skip("This source contract is for vLLM 0.22.0")
    processor = (root / "multimodal/processing/processor.py").read_text()
    assert GUARD in processor
    tree = ast.parse((root / "model_executor/models/qwen3_vl.py").read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for name in ("Qwen3VLProcessingInfo", "Qwen3VLDummyInputsBuilder", "Qwen3VLMultiModalProcessor",
                 "Qwen3VLForConditionalGeneration"):
        assert name in classes
    methods = {node.name for node in classes["Qwen3VLForConditionalGeneration"].body
               if isinstance(node, ast.FunctionDef)}
    assert {"_parse_and_validate_video_input", "_process_video_input", "load_weights"} <= methods
