import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_flash_attn() -> None:
    import flash_attn.flash_attn_interface  # noqa: F401
    import flash_attn.bert_padding  # noqa: F401


def _validate_flash_attn_tensor(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be on CUDA for flash_attention_2, got device={tensor.device}.")
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"{name} must be float16/bfloat16 for flash_attention_2, got dtype={tensor.dtype}."
        )


def _build_cu_seqlens(length: int, batch_size: int, device: torch.device) -> torch.Tensor:
    if length < 0:
        raise ValueError(f"length must be >= 0, got {length}.")
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
    return torch.arange(0, (batch_size + 1) * length, step=length, device=device, dtype=torch.int32)


def _project_qkv(
    mha: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not mha.batch_first:
        raise ValueError("Only batch_first=True MultiheadAttention is supported.")
    if not mha._qkv_same_embed_dim:
        raise ValueError("Only _qkv_same_embed_dim=True MultiheadAttention is supported.")
    if mha.in_proj_weight is None:
        raise ValueError("Expected in_proj_weight to be set.")

    embed_dim = mha.embed_dim
    w_q, w_k, w_v = mha.in_proj_weight.chunk(3, dim=0)
    if mha.in_proj_bias is None:
        b_q = b_k = b_v = None
    else:
        b_q, b_k, b_v = mha.in_proj_bias.chunk(3, dim=0)

    q = F.linear(query, w_q, b_q)
    k = F.linear(key, w_k, b_k)
    v = F.linear(value, w_v, b_v)

    head_dim = mha.head_dim
    num_heads = mha.num_heads
    q = q.view(q.shape[0], q.shape[1], num_heads, head_dim)
    k = k.view(k.shape[0], k.shape[1], num_heads, head_dim)
    v = v.view(v.shape[0], v.shape[1], num_heads, head_dim)

    if q.shape[-1] * q.shape[-2] != embed_dim:
        raise ValueError("Invalid projected Q shape.")
    return q, k, v


def flash_attention_2(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float,
    softmax_scale: Optional[float],
    causal: bool,
) -> torch.Tensor:
    _require_flash_attn()
    from flash_attn.flash_attn_interface import flash_attn_func

    _validate_flash_attn_tensor("query", query)
    _validate_flash_attn_tensor("key", key)
    _validate_flash_attn_tensor("value", value)

    return flash_attn_func(
        query,
        key,
        value,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
    )


def flash_attention_2_varlen(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: Optional[float],
    causal: bool,
) -> torch.Tensor:
    _require_flash_attn()
    from flash_attn.flash_attn_interface import flash_attn_varlen_func

    _validate_flash_attn_tensor("query", query)
    _validate_flash_attn_tensor("key", key)
    _validate_flash_attn_tensor("value", value)

    if cu_seqlens_q.dtype != torch.int32:
        raise ValueError(f"cu_seqlens_q must be int32, got dtype={cu_seqlens_q.dtype}.")
    if cu_seqlens_k.dtype != torch.int32:
        raise ValueError(f"cu_seqlens_k must be int32, got dtype={cu_seqlens_k.dtype}.")
    if cu_seqlens_q.dim() != 1 or cu_seqlens_k.dim() != 1:
        raise ValueError("cu_seqlens_q/cu_seqlens_k must be 1D tensors.")
    if max_seqlen_q <= 0 or max_seqlen_k <= 0:
        raise ValueError(
            f"max_seqlen_q/max_seqlen_k must be > 0, got {max_seqlen_q}/{max_seqlen_k}."
        )

    return flash_attn_varlen_func(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
    )


def flash_attention_2_varlen_kv(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_padding_mask: torch.Tensor,
    dropout_p: float,
    softmax_scale: Optional[float],
    causal: bool,
) -> torch.Tensor:
    _require_flash_attn()
    from flash_attn.bert_padding import unpad_input
    from flash_attn.flash_attn_interface import flash_attn_varlen_func

    if key_padding_mask.dtype != torch.bool:
        raise ValueError("key_padding_mask must be a bool tensor (True=pad).")
    if key_padding_mask.dim() != 2:
        raise ValueError("key_padding_mask must have shape (B, S_k).")
    if key_padding_mask.shape[0] != query.shape[0]:
        raise ValueError("key_padding_mask batch size must match query batch size.")
    if key_padding_mask.shape[1] != key.shape[1]:
        raise ValueError("key_padding_mask length must match key/value length.")

    _validate_flash_attn_tensor("query", query)
    _validate_flash_attn_tensor("key", key)
    _validate_flash_attn_tensor("value", value)

    batch_size = query.shape[0]
    seqlen_q = query.shape[1]
    seqlen_k = key.shape[1]

    if seqlen_k == 0:
        return query.new_zeros(query.shape)

    attention_mask = ~key_padding_mask
    key_unpad, indices, cu_seqlens_k, max_seqlen_k, _ = unpad_input(key, attention_mask)
    value_unpad = value.reshape(batch_size * seqlen_k, value.shape[2], value.shape[3]).index_select(0, indices)

    query_flat = query.reshape(batch_size * seqlen_q, query.shape[2], query.shape[3])
    cu_seqlens_q = _build_cu_seqlens(seqlen_q, batch_size, query.device)

    out = flash_attn_varlen_func(
        query_flat,
        key_unpad,
        value_unpad,
        cu_seqlens_q,
        cu_seqlens_k,
        seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
    )

    return out.reshape(batch_size, seqlen_q, out.shape[1], out.shape[2])


def flash_attention_2_multihead_attention(
    mha: nn.MultiheadAttention,
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
        raise ValueError("query/key/value must have shape (B, S, D).")
    if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
        raise ValueError("query/key/value batch sizes must match.")
    if key.shape[1] != value.shape[1]:
        raise ValueError("key/value sequence lengths must match.")
    if query.shape[2] != mha.embed_dim or key.shape[2] != mha.embed_dim or value.shape[2] != mha.embed_dim:
        raise ValueError("query/key/value last dim must match mha.embed_dim.")

    q, k, v = _project_qkv(mha, query, key, value)

    dropout_p = float(mha.dropout) if mha.training else 0.0
    softmax_scale = 1.0 / math.sqrt(mha.head_dim)
    causal = False

    if key_padding_mask is None:
        attn_out = flash_attention_2(
            query=q,
            key=k,
            value=v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
    else:
        attn_out = flash_attention_2_varlen_kv(
            query=q,
            key=k,
            value=v,
            key_padding_mask=key_padding_mask,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )

    attn_out = attn_out.reshape(attn_out.shape[0], attn_out.shape[1], mha.embed_dim)
    return mha.out_proj(attn_out)


def flash_attention_2_multihead_self_attention_block_mask(
    mha: nn.MultiheadAttention,
    *,
    x: torch.Tensor,
    split_index: int,
    block: str,
    key_padding_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError("x must have shape (B, S, D).")
    if x.shape[2] != mha.embed_dim:
        raise ValueError("x last dim must match mha.embed_dim.")
    if split_index < 0 or split_index > x.shape[1]:
        raise ValueError(f"Invalid split_index={split_index} for sequence length {x.shape[1]}.")
    if block not in ("prefix_cannot_see_suffix", "suffix_cannot_see_prefix"):
        raise ValueError(f"Unsupported block={block}.")

    q, k, v = _project_qkv(mha, x, x, x)

    dropout_p = float(mha.dropout) if mha.training else 0.0
    softmax_scale = 1.0 / math.sqrt(mha.head_dim)
    causal = False

    if key_padding_mask is not None:
        if key_padding_mask.dtype != torch.bool:
            raise ValueError("key_padding_mask must be a bool tensor (True=pad).")
        if key_padding_mask.shape[:2] != x.shape[:2]:
            raise ValueError("key_padding_mask must have shape (B, S).")

    q_prefix, q_suffix = q[:, :split_index], q[:, split_index:]
    k_prefix, k_suffix = k[:, :split_index], k[:, split_index:]
    v_prefix, v_suffix = v[:, :split_index], v[:, split_index:]

    if block == "prefix_cannot_see_suffix":
        prefix_out = (
            flash_attention_2(query=q_prefix, key=k_prefix, value=v_prefix, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
            if key_padding_mask is None
            else flash_attention_2_varlen_kv(
                query=q_prefix,
                key=k_prefix,
                value=v_prefix,
                key_padding_mask=key_padding_mask[:, :split_index],
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
            )
        )
        suffix_out = (
            flash_attention_2(query=q_suffix, key=k, value=v, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
            if key_padding_mask is None
            else flash_attention_2_varlen_kv(
                query=q_suffix,
                key=k,
                value=v,
                key_padding_mask=key_padding_mask,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
            )
        )
    else:
        prefix_out = (
            flash_attention_2(query=q_prefix, key=k, value=v, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
            if key_padding_mask is None
            else flash_attention_2_varlen_kv(
                query=q_prefix,
                key=k,
                value=v,
                key_padding_mask=key_padding_mask,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
            )
        )
        suffix_out = (
            flash_attention_2(query=q_suffix, key=k_suffix, value=v_suffix, dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal)
            if key_padding_mask is None
            else flash_attention_2_varlen_kv(
                query=q_suffix,
                key=k_suffix,
                value=v_suffix,
                key_padding_mask=key_padding_mask[:, split_index:],
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
            )
        )

    attn_out = torch.cat([prefix_out, suffix_out], dim=1)
    attn_out = attn_out.reshape(attn_out.shape[0], attn_out.shape[1], mha.embed_dim)
    return mha.out_proj(attn_out)
