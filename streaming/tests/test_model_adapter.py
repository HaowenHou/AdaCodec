"""Exercise the adapter's actual methods on CPU without initializing a vLLM engine."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from adacodec_vl.p_tokenizer import PTokenizer

MODEL_SOURCE = Path(__file__).resolve().parents[1] / "src/adacodec_vl/modeling_adacodec.py"


def adapter_method(name, **namespace):
    tree = ast.parse(MODEL_SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaCodecForConditionalGeneration")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    values = {"torch": torch, **namespace}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(MODEL_SOURCE), "exec"), values)
    return values[name]


def test_native_p_tokenizer_and_adapter_deepstack_output():
    config = SimpleNamespace(
        vision_config={"hidden_size": 32, "depth": 4, "num_heads": 4, "intermediate_size": 64,
                       "patch_size": 16, "temporal_patch_size": 2, "num_position_embeddings": 16,
                       "out_hidden_size": 64, "spatial_merge_size": 2, "deepstack_visual_indexes": [1, 2, 3]},
        p_tokenizer={"num_latent_tokens": 4, "image_size": 32, "in_channels": 5,
                     "compressor_type": "append", "attn_implementation": "eager",
                     "masked_attn_implementation": "eager", "time_embedding": {"max_seq_len": 16}},
    )
    model = PTokenizer.from_config(config).eval()
    pixels = torch.randn(3, 5, 32, 32)
    encode = adapter_method("_encode_adacodec_residual_video")
    parts = encode(SimpleNamespace(p_tokenizer=model), {
        "pixel_values_videos": pixels, "adacodec_time_indices": torch.tensor([0, 4, 15]),
    })
    assert len(parts) == 3
    assert all(part.shape == (1, 256) and torch.isfinite(part).all() for part in parts)
    with pytest.raises(ValueError, match="time-index count"):
        encode(SimpleNamespace(p_tokenizer=model), {
            "pixel_values_videos": pixels, "adacodec_time_indices": torch.tensor([0]),
        })


def test_native_weight_routing_is_strict_and_does_not_accept_raw_legacy_keys():
    observed = []

    class Loader:
        def __init__(self, *args, **kwargs):
            pass

        def load_weights(self, weights, **kwargs):
            items = list(weights)
            observed.extend(items)
            return {key for key, value in items}

    load = adapter_method("load_weights", AutoWeightsLoader=Loader, Iterable=list)
    tokenizer = torch.nn.Linear(2, 2)
    weight, bias = torch.randn(2, 2), torch.randn(2)
    owner = SimpleNamespace(p_tokenizer=tokenizer, hf_to_vllm_mapper=None)
    loaded = load(owner, iter([("model.p_tokenizer.weight", weight),
                              ("model.p_tokenizer.bias", bias), ("model.visual.test", torch.ones(1))]))
    assert torch.equal(tokenizer.weight, weight) and torch.equal(tokenizer.bias, bias)
    assert "p_tokenizer.weight" in loaded and len(observed) == 1
    with pytest.raises(ValueError, match="Legacy Stage2 checkpoint"):
        load(owner, iter([("model.vcvu_vlm.weight", weight)]))
    with pytest.raises(RuntimeError):
        load(owner, iter([("model.p_tokenizer.weight", weight)]))


def test_adapter_does_not_vendor_vllm_base_models():
    root = MODEL_SOURCE.parents[2]
    assert not (root / "vllm").exists()
    assert not (root / "src/vllm").exists()
    tree = ast.parse(MODEL_SOURCE.read_text())
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    assert classes == ["AdaCodecMultiModalDataParser", "AdaCodecProcessingInfo",
                       "AdaCodecMultiModalProcessor", "AdaCodecForConditionalGeneration"]
    assert len(MODEL_SOURCE.read_text().splitlines()) < 500


def test_prompt_updates_use_codec_ids_and_keep_the_stock_video_fallback():
    tree = ast.parse(MODEL_SOURCE.read_text())
    processor = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                     and node.name == "AdaCodecMultiModalProcessor")
    method = next(node for node in processor.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_get_prompt_updates")

    class StockProcessor:
        def _get_prompt_updates(self, *args):
            return [SimpleNamespace(modality="image", replacement=lambda i: [12]),
                    SimpleNamespace(modality="video", replacement=lambda i: f"stock-video-{i}")]

    class Details:
        @staticmethod
        def select_token_id(full, token_id):
            return SimpleNamespace(full=full, token_id=token_id)

    cls = ast.ClassDef(name="AdaCodecMultiModalProcessor", bases=processor.bases,
                       keywords=[], body=[method], decorator_list=[])
    namespace = {"base": SimpleNamespace(Qwen3VLMultiModalProcessor=StockProcessor),
                 "PromptReplacement": lambda **kwargs: SimpleNamespace(**kwargs),
                 "PromptUpdateDetails": Details}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(MODEL_SOURCE), "exec"), namespace)
    instance = namespace["AdaCodecMultiModalProcessor"]()
    config = SimpleNamespace(image_token_id=151671, video_token_id=151672,
                             vision_start_token_id=10, vision_end_token_id=11,
                             vision_config=SimpleNamespace(spatial_merge_size=2))
    instance.info = SimpleNamespace(get_hf_config=lambda: config,
                                     get_hf_processor=lambda **kwargs: SimpleNamespace(image_token="<|image_pad|>"))
    items = {"image": [{"image_grid_thw": SimpleNamespace(data=torch.tensor([1, 32, 32]))}],
             "video": [{"video_grid_thw": SimpleNamespace(data=torch.tensor([1, 8, 8])),
                        "adacodec_residual": SimpleNamespace(data=torch.tensor(1))},
                       {"video_grid_thw": SimpleNamespace(data=torch.tensor([1, 8, 8]))}]}
    image, video = instance._get_prompt_updates(None, {}, items)
    assert image.replacement(0) == [151671] * 256
    pframe = video.replacement(0)
    assert pframe.full == [10] + [151672] * 16 + [11]
    assert pframe.token_id == 151672
    assert video.replacement(1) == "stock-video-1"
