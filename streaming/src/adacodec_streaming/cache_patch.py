"""Opt-in, in-memory vLLM 0.22.0 passthrough multimodal-cache correction.

No installed library file is written. Disabling this patch keeps vLLM's normal
passthrough behavior, which can rebuild old P-frame processor inputs on each turn.
"""
import inspect
import textwrap
from .compatibility import require_vllm_version

TAG = "_adacodec_passthrough_cache_patch"
GUARD = "        _, passthrough_data = self._get_hf_mm_data(inputs.mm_data_items)\n        if cache is None or passthrough_data:"
REPLACEMENT = "        if cache is None:"


def prepare_patch(function, namespace):
    """Validate and compile the replacement before changing any class attribute."""
    if function.__code__.co_freevars:
        raise RuntimeError("Cache method has closure variables; this vLLM source is unsupported")
    source = inspect.getsource(function)
    if source.count(GUARD) != 1:
        raise RuntimeError("vLLM 0.22.0 cache source does not match the expected passthrough guard; "
                           "no patch was applied. Inspect the installation or use --cache-patch off.")
    changed = source.replace(GUARD, REPLACEMENT, 1)
    compiled = {}
    exec(compile(textwrap.dedent(changed), inspect.getsourcefile(function) or "<cache-patch>", "exec"),
         namespace, compiled)
    result = compiled[function.__name__]
    setattr(result, TAG, function)
    return result


def apply_cache_patch():
    require_vllm_version()
    import vllm.multimodal.processing.processor as module
    cls = module.BaseMultiModalProcessor
    original = cls._cached_apply_hf_processor
    if getattr(original, TAG, None) is not None:
        return "already-applied"
    replacement = prepare_patch(original, vars(module))
    cls._cached_apply_hf_processor = replacement
    return "applied"


def restore_cache_patch():
    """Restore the original method in this process only; service restart also removes it."""
    import vllm.multimodal.processing.processor as module
    current = module.BaseMultiModalProcessor._cached_apply_hf_processor
    original = getattr(current, TAG, None)
    if original is None:
        return "not-applied"
    module.BaseMultiModalProcessor._cached_apply_hf_processor = original
    return "restored"
