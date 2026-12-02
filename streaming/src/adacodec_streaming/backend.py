"""The vLLM boundary is lazy so CPU request tests never initialize an engine."""
from dataclasses import dataclass
from math import isqrt

from .compatibility import require_serving_runtime


@dataclass
class ModelInfo:
    image_size: int = 512
    latent_grid: int = 8
    max_p: int = 16
    image_tokens: int = 256
    p_tokens: int = 16


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"
    cached_tokens: int | None = None


class VllmBackend:
    def __init__(self, settings):
        self.versions = require_serving_runtime()
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Serving requires a CUDA GPU; use the CPU tests to validate request construction")
        from adacodec_vl.vllm_plugin import register
        register()
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM
        config = AutoConfig.from_pretrained(settings.model, trust_remote_code=False)
        if config.model_type != "adacodec":
            raise ValueError("--model must be a native AdaCodec checkpoint with model_type=adacodec")
        pt, vision = config.p_tokenizer, config.vision_config
        if pt.get("compressor_type") != "append" or pt.get("masked_attn_implementation") not in ("eager", "auto"):
            raise ValueError("This release supports the trained append tokenizer with eager/auto masked attention")
        latent = int(pt["num_latent_tokens"])
        grid = isqrt(latent)
        image_size, patch, merge = int(pt["image_size"]), int(vision.patch_size), int(vision.spatial_merge_size)
        if grid * grid != latent or grid % merge or image_size % (patch * merge):
            raise ValueError("P-token and image grids must be square and divisible by the model's merger")
        if len(vision.deepstack_visual_indexes) != 3:
            raise ValueError("The native PTokenizer expects three DeepStack levels")
        self.info = ModelInfo(
            image_size=image_size, latent_grid=grid,
            max_p=int(pt["time_embedding"]["max_seq_len"]),
            image_tokens=(image_size // patch // merge) ** 2, p_tokens=latent // merge**2,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model, trust_remote_code=False)
        self.cache_patch_status = "off"
        if settings.cache_patch == "on":
            from .cache_patch import apply_cache_patch
            self.cache_patch_status = apply_cache_patch()
        self.llm = LLM(
            model=settings.model, trust_remote_code=False, dtype="bfloat16", tensor_parallel_size=1,
            max_model_len=settings.max_model_len, gpu_memory_utilization=settings.gpu_memory_utilization,
            enforce_eager=settings.enforce_eager, enable_mm_embeds=True, enable_prefix_caching=True,
            mm_processor_cache_gb=settings.mm_cache_gb,
            limit_mm_per_prompt={"image": settings.max_frames, "video": settings.max_frames},
        )

    def generate(self, request, sampling):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        result = self.llm.generate(
            TokensPrompt(prompt_token_ids=request.prompt_token_ids,
                         multi_modal_data=request.multi_modal_data,
                         multi_modal_uuids=request.multi_modal_uuids),
            SamplingParams(**sampling), use_tqdm=False,
        )[0]
        output = result.outputs[0]
        return Completion(output.text, len(result.prompt_token_ids), len(output.token_ids),
                          output.finish_reason or "stop", getattr(result, "num_cached_tokens", None))

    def close(self):
        engine = getattr(self.llm, "llm_engine", None)
        close = getattr(engine, "shutdown", None)
        if close is not None:
            close()
        else:
            core = getattr(engine, "engine_core", None)
            shutdown = getattr(core, "shutdown", None)
            if shutdown is not None:
                shutdown()
