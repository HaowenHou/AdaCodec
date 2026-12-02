from types import SimpleNamespace
from types import ModuleType
import sys
import pytest

from adacodec_streaming.cache_patch import prepare_patch
from adacodec_streaming.compatibility import matches_version, require_vllm_version


class ReferenceProcessor:
    def _cached_apply_hf_processor(self, inputs, timing_ctx):
        cache = self.cache
        _, passthrough_data = self._get_hf_mm_data(inputs.mm_data_items)
        if cache is None or passthrough_data:
            return self._apply_hf_processor(inputs, timing_ctx)
        return "cached"


def test_patch_changes_only_passthrough_cache_bypass():
    original = ReferenceProcessor._cached_apply_hf_processor
    patched = prepare_patch(original, globals())
    processor = ReferenceProcessor()
    processor.cache = {}
    processor._get_hf_mm_data = lambda items: ({}, {"video": "data"})
    processor._apply_hf_processor = lambda *args: "full"
    inputs = SimpleNamespace(mm_data_items={})
    assert original(processor, inputs, None) == "full"
    assert patched(processor, inputs, None) == "cached"
    processor.cache = None
    assert patched(processor, inputs, None) == "full"
    assert ReferenceProcessor._cached_apply_hf_processor is original


def test_patch_rejects_source_drift_without_changing_original():
    def different(self, inputs, timing_ctx):
        return "unchanged"
    with pytest.raises(RuntimeError, match="source does not match"):
        prepare_patch(different, globals())
    assert different(None, None, None) == "unchanged"


def test_version_boundary():
    assert matches_version("0.22.0+cu129", "0.22.0")
    assert matches_version("2.11.0+cu129", "2.11.0")
    for value in ("0.23.0", "0.22.0rc1", "0.22.0.post1", None, "unknown"):
        assert not matches_version(value, "0.22.0")
        if value is not None:
            with pytest.raises(RuntimeError):
                require_vllm_version(value)


def test_apply_is_idempotent_and_restore_is_process_local(monkeypatch):
    from adacodec_streaming import cache_patch
    chain = ("vllm", "vllm.multimodal", "vllm.multimodal.processing", "vllm.multimodal.processing.processor")
    modules = {}
    for name in chain:
        module = ModuleType(name)
        module.__path__ = []
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, module)
    processor_module = modules[chain[-1]]
    processor_module.BaseMultiModalProcessor = ReferenceProcessor
    monkeypatch.setattr(cache_patch, "require_vllm_version", lambda: "0.22.0")
    original = ReferenceProcessor._cached_apply_hf_processor
    try:
        assert cache_patch.apply_cache_patch() == "applied"
        patched = ReferenceProcessor._cached_apply_hf_processor
        assert patched is not original
        assert cache_patch.apply_cache_patch() == "already-applied"
        assert ReferenceProcessor._cached_apply_hf_processor is patched
        assert cache_patch.restore_cache_patch() == "restored"
        assert ReferenceProcessor._cached_apply_hf_processor is original
    finally:
        ReferenceProcessor._cached_apply_hf_processor = original
