import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast


@pytest.fixture(autouse=True)
def small_cpu_thread_count():
    torch.set_num_threads(1)


@pytest.fixture
def tokenizer():
    names = [
        "[UNK]",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|adacodec_i_pad|>",
        "<|adacodec_p_pad|>",
    ]
    backend = Tokenizer(
        WordLevel({name: i for i, name in enumerate(names)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", additional_special_tokens=names[1:]
    )
    tok.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}"
        "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    return tok


@pytest.fixture
def released_checkpoint(tmp_path, tokenizer):
    path = tmp_path / "checkpoint-123000-adacodec"
    path.mkdir()
    config = {
        "model_type": "adacodec",
        "architectures": ["AdaCodecForConditionalGeneration"],
        "adacodec_i_token_id": 7,
        "adacodec_p_token_id": 8,
        "vision_start_token_id": 3,
        "vision_end_token_id": 4,
        "image_token_id": 7,
        "video_token_id": 8,
        "vision_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "depth": 4,
            "num_heads": 4,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "deepstack_visual_indexes": [1, 2, 3],
        },
        "p_tokenizer": {
            "num_latent_tokens": 4,
            "image_size": 32,
            "attn_implementation": "flash_attention_2",
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    tensors = {
        "model.p_tokenizer.time_embedding.embedding.weight": torch.arange(32.0).reshape(
            4, 8
        ),
        "model.language_model.norm.weight": torch.ones(8),
    }
    save_file(tensors, path / "model-00001-of-00001.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    key: "model-00001-of-00001.safetensors" for key in tensors
                },
            }
        )
    )
    tokenizer.save_pretrained(path)
    (path / "added_tokens.json").write_text('{"<|adacodec_i_pad|>": 7}')
    return path
