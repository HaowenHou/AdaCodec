"""Native P-frame architecture defaults, independent of framework imports."""
DEFAULT_P_TOKENIZER = {
    "num_latent_tokens": 64, "image_size": 512, "in_channels": 5,
    "dropout": 0.0, "latent_pos_embed": False, "compressor_type": "append",
    "compressor_num_layers": 4, "compressor_num_heads": 16,
    "compressor_mlp_ratio": 4.0, "compressor_dropout": 0.1, "compressor_pre_norm": True,
    "time_embedding": {"type": "learnable", "max_seq_len": 16},
    "attn_implementation": "flash_attention_2", "masked_attn_implementation": "eager",
}
