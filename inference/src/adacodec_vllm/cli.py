"""One-video inference example with optional preprocessing-only inspection."""

import argparse
import json
import os


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Answer a question about one video with AdaCodec/vLLM"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Released AdaCodec checkpoint directory (e.g. checkpoint-123000-adacodec) or HF model ID",
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--system", default=None)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument(
        "--max-visual-tokens",
        type=int,
        default=None,
        help="Visual-token budget after full-stream GOP construction",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=None,
        help="Optional prompt cap including text, timestamps, and vision tokens",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--p-attention", choices=("eager", "flash_attention_2"), default="eager"
    )
    parser.add_argument("--gop-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--force-all-i",
        action="store_true",
        help="Diagnostic mode without residual encoding",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preprocess only; no vLLM import or model allocation",
    )
    args = parser.parse_args(argv)
    if args.max_tokens <= 0 or args.max_model_len <= args.max_tokens:
        parser.error("Require 0 < max-tokens < max-model-len")
    if any(
        value is not None and value <= 0
        for value in (args.max_visual_tokens, args.max_prompt_tokens)
    ):
        parser.error("Token budgets must be positive")

    # Model inspection or optional CUDA preprocessing can initialize CUDA in the parent.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    from transformers import AutoTokenizer
    from .checkpoint import model_options
    from .plugin import register_hf_config
    from .processing_adacodec import AdaCodecProcessor

    register_hf_config()
    config, overrides = model_options(args.model, p_attention=args.p_attention)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    pt = config["p_tokenizer"]
    processor = AdaCodecProcessor(
        tokenizer,
        fps=args.fps,
        num_latent_tokens=int(pt["num_latent_tokens"]),
        spatial_merge_size=int(config["vision_config"]["spatial_merge_size"]),
        patch_size=int(config["vision_config"]["patch_size"]),
        image_size=int(pt["image_size"]),
        max_p=int(pt["time_embedding"]["max_seq_len"]),
        gop_encode_device=args.gop_device,
    )
    prompt_budget = min(
        args.max_prompt_tokens or (args.max_model_len - args.max_tokens),
        args.max_model_len - args.max_tokens,
    )
    prepared = processor.process_video(
        args.video,
        args.question,
        system=args.system,
        force_all_i=args.force_all_i,
        max_visual_tokens=args.max_visual_tokens,
        max_prompt_tokens=prompt_budget,
    )
    details = {
        "candidate_frames": prepared.candidate_frames,
        "candidate_gops": prepared.candidate_gops,
        "selected_frames": len(prepared.frame_indices),
        "selected_gops": len(prepared.selected_gop_indices),
        "selected_gop_indices": prepared.selected_gop_indices,
        "sampling_strategy": "uniform_timestamp_token_budget",
        "duration_seconds": round(prepared.duration_seconds, 2),
        "first_timestamp": round(prepared.timestamps[0], 2),
        "last_timestamp": round(prepared.timestamps[-1], 2),
        "i_frames": prepared.n_i,
        "p_frames": prepared.n_p,
        "plan": prepared.plan,
        "visual_tokens": prepared.visual_tokens,
        "visual_token_budget": prepared.visual_token_budget,
        "estimated_prompt_tokens": prepared.prompt_tokens,
        "prompt_token_budget": prepared.prompt_token_budget,
        "model": args.model,
    }
    if args.dry_run:
        print(json.dumps(details, indent=2))
        return 0

    from .plugin import register, require_supported_runtime

    require_supported_runtime()
    register()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Generation needs a CUDA-capable GPU; --dry-run works on CPU"
        )
    llm = LLM(
        model=args.model,
        hf_overrides=overrides,
        trust_remote_code=False,
        enable_mm_embeds=True,
        enforce_eager=True,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": prepared.n_i, "video": prepared.n_p},
    )
    request = TokensPrompt(
        prompt_token_ids=prepared.prompt_token_ids,
        multi_modal_data=prepared.multi_modal_data,
        multi_modal_uuids=prepared.multi_modal_uuids,
    )
    result = llm.generate(
        [request],
        SamplingParams(
            max_tokens=args.max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=20,
            presence_penalty=0.0,
            repetition_penalty=1.0,
        ),
    )
    print(result[0].outputs[0].text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
