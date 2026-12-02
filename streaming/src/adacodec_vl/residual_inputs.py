"""AdaCodec-specific multimodal fields; no vLLM base model is vendored here."""
from collections.abc import Mapping
import torch

ADACODEC_RESIDUAL_KEYS = {
    "pixel_values_videos", "video_grid_thw", "adacodec_residual", "adacodec_time_indices",
}

def _adacodec_residual_field_factory(spatial_merge_size: int):
    """Field config for the custom 5-channel P-frame dict.

    All four fields are per-item batched (one element along dim 0 per
    P-frame video item), matching frame-mode (one video item per P-frame).
    """

    from vllm.multimodal.inputs import MultiModalFieldConfig

    def _factory(hf_inputs: Mapping[str, torch.Tensor]):
        return dict(
            pixel_values_videos=MultiModalFieldConfig.batched("video"),
            video_grid_thw=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            adacodec_residual=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            adacodec_time_indices=MultiModalFieldConfig.batched(
                "video", keep_on_cpu=True
            ),
        )

    return _factory

def _is_adacodec_residual_video(data: object) -> bool:
    """True iff `data` is (a list of) our custom residual P-frame dict(s)."""
    if isinstance(data, dict):
        return "adacodec_residual" in data
    if isinstance(data, (list, tuple)) and len(data) > 0:
        return all(isinstance(d, dict) and "adacodec_residual" in d for d in data)
    return False

def _merge_adacodec_residual_items(
    data: "dict | list | tuple",
) -> dict:
    """Collect per-frame dicts for DictEmbeddingItems WITHOUT the O(N) big cat.

    The expensive field (pixel_values_videos, 5MB/frame) is returned as a python
    LIST of per-item [5,512,512] tensors: `MultiModalBatchedField.build_elems`
    iterates whatever the field value is and `transformers.BatchFeature` preserves
    a list of tensors, so it yields the SAME N elems as a dim-0 cat — but skips
    re-copying every old frame each turn (the parse cost, BEFORE the mm cache; the
    model-facing [n,5,512,512] is rebuilt only for SCHEDULED/new items by the
    batched field's _reduce_data torch.stack). The 3 tiny fields stay cat'd tensors
    (video_grid_thw MUST be a tensor: the stock _qwen2vl_field_config does
    video_grid_thw.prod(-1)). Round-trips for BOTH the builder's first-parse dicts
    ([1,5,512,512]/[[1,8,8]]/[1]/[p]) and the mm-cache re-parse get()-dicts
    ([5,512,512]/[3]/scalar/scalar).
    """
    items = [data] if isinstance(data, dict) else list(data)

    # pixel_values_videos is the only big field (5MB/frame). Return it as a LIST of
    # per-item [5,512,512] elems (NO concat): build_elems iterates it and BatchFeature
    # preserves a list of tensors, so it round-trips byte-identically while skipping the
    # O(N) re-copy of every old frame each turn (the parse cost we're fixing).
    def _list_pix() -> list:
        out = []
        for it in items:
            t = it["pixel_values_videos"]
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t)
            while t.dim() > 3 and t.shape[0] == 1:   # [1,5,H,W] (first parse) -> [5,H,W]
                t = t.squeeze(0)
            out.append(t)
        return out

    # The 3 tiny fields STAY cat'd tensors. video_grid_thw MUST be a tensor because the
    # stock _qwen2vl_field_config does video_grid_thw.prod(-1) (qwen2_vl.py); residual /
    # time are negligible to cat. unsqueeze restores the leading axis for the cache
    # re-parse path (get()-dicts arrive with it stripped).
    _ndim = {"video_grid_thw": 2, "adacodec_residual": 1, "adacodec_time_indices": 1}

    def _cat(key: str) -> torch.Tensor:
        nd = _ndim[key]
        parts = []
        for it in items:
            t = it[key]
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t)
            while t.dim() < nd:
                t = t.unsqueeze(0)
            parts.append(t)
        return torch.cat(parts, dim=0)

    return {
        "pixel_values_videos": _list_pix(),
        "video_grid_thw": _cat("video_grid_thw"),
        "adacodec_residual": _cat("adacodec_residual"),
        "adacodec_time_indices": _cat("adacodec_time_indices"),
    }
