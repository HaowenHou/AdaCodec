import torch

from adacodec_vl.residual_inputs import _merge_adacodec_residual_items


def test_first_parse_and_cache_reparse_have_identical_fields_without_copying_pixels():
    pixels = [torch.randn(1, 5, 32, 32) for _ in range(3)]
    first = [{"pixel_values_videos": pix, "video_grid_thw": torch.tensor([[1, 8, 8]]),
              "adacodec_residual": torch.tensor([1]), "adacodec_time_indices": torch.tensor([i])}
             for i, pix in enumerate(pixels)]
    cached = [{key: value.squeeze(0) for key, value in item.items()} for item in first]
    a, b = _merge_adacodec_residual_items(first), _merge_adacodec_residual_items(cached)
    for key in ("video_grid_thw", "adacodec_residual", "adacodec_time_indices"):
        assert torch.equal(a[key], b[key])
    for original, x, y in zip(pixels, a["pixel_values_videos"], b["pixel_values_videos"]):
        assert x.data_ptr() == original.data_ptr() == y.data_ptr()
        assert x.shape == (5, 32, 32)
