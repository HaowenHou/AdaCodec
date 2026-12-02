# AdaCodec video inference with vLLM

A standalone, out-of-tree **reference adapter** for AdaCodec checkpoints. Install the package and pass a model and a video to the example. The package includes video sampling, GOP motion estimation, the P-frame encoder, and the vLLM registration/model adapter. It does not contain benchmark datasets, scoring code, task-pool runners, a vLLM checkout, or training code.

The adapter subclasses vLLM's Qwen3-VL implementation. The language model and I-frame tower come from the installed vLLM wheel; the added code handles five-channel P-frame inputs, DeepStack features, interleaved positions, and codec weights. Registration uses the [official general-plugin mechanism](https://docs.vllm.ai/en/latest/design/plugin_system/). No installed vLLM files are overwritten.

## Quick start

Use a separate Python 3.12 environment. The runtime extra pins **vLLM 0.22.0** and **Transformers 5.12.1**, the API versions this adapter targets. Install an appropriate vLLM wheel for your CUDA hardware.

```bash
conda create -n adacodec-inference python=3.12 -y
conda activate adacodec-inference

export INFERENCE_ROOT=/path/to/adacodec-github/inference
python -m pip install -e "${INFERENCE_ROOT}[runtime]"

adacodec-infer \
  --model /path/to/checkpoint-123000-adacodec \
  --video /path/to/video.mp4 \
  --question "Describe what happens in the video."
```

Equivalent Python entry point:

```bash
python "${INFERENCE_ROOT}/examples/generate.py" \
  --model /path/to/checkpoint-123000-adacodec \
  --video /path/to/video.mp4 \
  --question "What does the person do?"
```

For slow access to PyPI, select a package mirror with pip's `-i` option. Installing from wheels does not require cloning or rebuilding vLLM. The P-frame encoder defaults to the historical `eager` option, which uses PyTorch SDPA, so a separate `flash-attn` build is unnecessary. `--p-attention flash_attention_2` is available if a compatible FlashAttention 2 installation is already present.

## Released checkpoint

The release checkpoint is **`checkpoint-123000-adacodec`**. All examples in this document target that directory, or its Hugging Face model ID. It already contains:

- `model_type: adacodec` and `architectures: ["AdaCodecForConditionalGeneration"]`;
- the codec's `p_tokenizer` configuration and `adacodec_i_token_id` / `adacodec_p_token_id`;
- residual encoder weights under `model.p_tokenizer.*`.

This package accepts the released AdaCodec format only. Its configuration must declare the native architecture, frame token IDs, and P-frame encoder settings. Load this directory directly. The loader consumes native weight names unchanged and applies the selected attention backend in memory without modifying the checkpoint files. The reference CLI defaults to PyTorch SDPA (`--p-attention eager`), even if the saved configuration names FlashAttention 2.

Both local directories and Hugging Face model IDs are accepted. Keep this plugin installed on the inference host and use `trust_remote_code=False`.

## Full-video GOP sampling and token budgets

The preprocessing order is:

1. Decode the **complete video at the requested FPS**, normally 2 FPS, and resize RGB frames to the codec resolution, normally 512 × 512.
2. Estimate motion between adjacent frames of that full FPS stream and construct adaptive GOPs.
3. Select **complete GOPs**, uniformly along their I-frame timestamps, within both the visual-token budget and the complete prompt-token budget.
4. Materialize the selected I/P inputs while keeping their original timestamps, motion predecessors, and within-GOP P positions.

There is no preliminary fixed-frame-count thinning. GOP boundaries are decided before the budget selection and are not recomputed between selected GOPs.

The policy is `uniform_timestamp_token_budget`: the first GOP is retained; when keeping two or more GOPs, the last GOP is retained too. Interior GOPs are assigned to evenly spaced target times using monotonic nearest matches. Candidate GOP counts are enumerated exactly, because their token costs are not necessarily monotonic. The feasible candidate with the longest expanded prompt wins; equal lengths prefer more GOPs.

For the released 512 × 512 model, an I-frame costs 256 visual tokens and each P-frame costs 16. A GOP with `n` P-frames therefore costs `256 + 16*n`. Timestamp text, vision delimiters, the question, and system/chat-template text count toward the full prompt limit. The requested generation length is reserved from the model context before selection.

Defaults are 2 FPS, a 16,384-token context, and 256 generated tokens. `--max-visual-tokens` sets the visual limit. If omitted, the remaining prompt capacity is the upper bound. `--max-prompt-tokens` can additionally cap the complete prompt; the context minus `--max-tokens` always remains a hard limit.

```bash
adacodec-infer \
  --model /path/to/checkpoint-123000-adacodec \
  --video /path/to/video.mp4 \
  --question "Summarize the sequence of actions." \
  --fps 2 --max-visual-tokens 12000 --max-model-len 16384 --max-tokens 256
```

For a 64k context and explicit prompt/visual caps:

```bash
adacodec-infer \
  --model /path/to/checkpoint-123000-adacodec \
  --video /path/to/video.mp4 \
  --question "Describe the changes over time." \
  --fps 2 --max-visual-tokens 65000 --max-prompt-tokens 65000 \
  --max-model-len 65536 --max-tokens 500
```

If even the first complete GOP cannot fit, preprocessing raises an error instead of cutting its P-frame sequence. Selected frame counts depend on the I/P mix and GOP lengths, rather than a fixed frame cap.

`process_video` uses two passes. The first keeps GOP metadata and a previous RGB frame, rather than all decoded images/residual tensors. The second decodes the selected inputs and recomputes motion only for selected P-frames against their original adjacent predecessors. Memory for the final request still scales with the selected inputs. Residual encoding in the model is chunked (`p_tokenizer.residual_chunk_size`, default 64); chunking does not drop or resample frames.

The reference motion estimator is PyTorch-based, with no C++ extension build. CPU preprocessing is the default; `--gop-device cuda` moves motion estimation to CUDA. GOP defaults remain a cost threshold of 31,566,629, zero minimum P-frames, and at most 16 P-frames per GOP. This implements the GOP selection policy; exact reproduction of a particular input also requires its FPS, codec/JPEG preprocessing, and prompt settings.

The example prints the generated answer. Greedy decoding uses temperature 0, top-p 1, top-k 20, presence penalty 0, and repetition penalty 1. `--system` can supply a system message.

## Python API

```python
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from adacodec_vllm import AdaCodecProcessor, register
from adacodec_vllm.checkpoint import model_options

def main():
    model_path = "/path/to/checkpoint-123000-adacodec"
    register()
    config, overrides = model_options(model_path)
    pt = config["p_tokenizer"]
    processor = AdaCodecProcessor(
        AutoTokenizer.from_pretrained(model_path), fps=2,
        image_size=pt["image_size"], patch_size=config["vision_config"]["patch_size"],
        num_latent_tokens=pt["num_latent_tokens"],
        spatial_merge_size=config["vision_config"]["spatial_merge_size"],
        max_p=pt["time_embedding"]["max_seq_len"],
    )
    prepared = processor.process_video(
        "/path/to/video.mp4", "Describe this video.",
        max_visual_tokens=12000, max_prompt_tokens=16384 - 256,
    )
    llm = LLM(model=model_path, hf_overrides=overrides, trust_remote_code=False,
              enable_mm_embeds=True, enforce_eager=True, max_model_len=16384,
              limit_mm_per_prompt={"image": prepared.n_i, "video": prepared.n_p})
    request = TokensPrompt(prompt_token_ids=prepared.prompt_token_ids,
                           multi_modal_data=prepared.multi_modal_data,
                           multi_modal_uuids=prepared.multi_modal_uuids)
    answer = llm.generate([request], SamplingParams(max_tokens=256, temperature=0))[0]
    print(answer.outputs[0].text)

if __name__ == "__main__":
    main()
```

Use `spawn` for CUDA worker processes and keep application startup under the Python main guard, as above. The CLI sets `spawn` by default.

Use the codec's `num_latent_tokens`, merge size, and maximum GOP length when constructing a processor for a non-default configuration, as shown in the CLI implementation. The package keeps I/P feature order and the three DeepStack levels explicit. MM-cache UUIDs are unique for every processor call, preventing stale reuse across different videos. Reuse a prepared request only when its multimodal content is unchanged.

For an already decoded complete FPS stream, `process(frames, query, timestamps=..., max_visual_tokens=..., max_prompt_tokens=...)` applies the same GOP construction and selection. Its optional `precomputed=` argument accepts one motion-estimate dictionary per source frame (the first entry is unused), containing `inter_cost`, normalized `residual[3,H,W]`, and `mv[2,H,W]`. The estimates must correspond to adjacent frames before any GOP selection. `load_video` is a convenience for materializing all FPS frames in memory; use `process_video` for long clips.

## CPU checks and GPU smoke test

CPU preprocessing and unit tests can run without installing vLLM:

```bash
python -m pip install -e "${INFERENCE_ROOT}[dev]"
adacodec-infer \
  --model /path/to/checkpoint-123000-adacodec \
  --video /path/to/video.mp4 \
  --question "Describe this video." --dry-run
python -m pytest "${INFERENCE_ROOT}/tests" -q
```

`--dry-run` analyzes the full FPS stream and reports candidate/selected frame and GOP counts, selected GOP indices, visual-token use, and the complete prompt budget. It does not allocate model weights or import vLLM.

Generation needs a compatible CUDA GPU and sufficient memory for the complete model, KV cache, and visual activations. Tensor parallelism can be selected with `--tensor-parallel-size`; the reference P-frame encoder is replicated on each model rank. Use a GPU host to run the opt-in functional generation test:

```bash
ADACODEC_TEST_MODEL=/path/to/checkpoint-123000-adacodec \
python -m pytest "${INFERENCE_ROOT}/tests/test_gpu_smoke.py" -q
```

Validation completed on one NVIDIA H200 with Python 3.12.3, PyTorch 2.11.0+cu130, vLLM 0.22.0, and Transformers 5.12.1:

- All 16 CPU checks passed, covering native configuration, full-stream sampling beyond 64 frames, non-monotonic budget candidates, complete GOPs, original P positions, prompt limits, and chunked encoder outputs.
- The public MP4 CLI loaded `checkpoint-123000-adacodec` directly, constructed 6 GOPs from 102 frames sampled across a 51-second synthetic clip, selected 2 complete GOPs (34 frames: 2 I + 32 P) under a 1,024-visual-token cap, and generated an answer.
- That request used 1,330 prompt tokens, within the 4,064-token prompt capacity of a 4,096-token context with 32 tokens reserved for generation.
- All 355 residual encoder tensor names and shapes matched the reference encoder.
- The model loader reported about 18.07 GiB of model memory, before KV cache and workload-dependent activations.

These are functional checks using a synthetic clip, not throughput or benchmark accuracy measurements. The CLI uses `spawn` by default to avoid CUDA reinitialization in forked workers.

## Layout

```text
src/adacodec_vllm/
  plugin.py                    vLLM entry-point registration
  modeling_adacodec.py          incremental Qwen3-VL model/processor adapter
  multimodal.py                P-frame item and cache-reparse normalization
  configuration_adacodec.py     codec configuration
  checkpoint.py                released checkpoint configuration
  processing_adacodec.py        full-stream planning and selected I/P requests
  sampling.py                  time-uniform whole-GOP token-budget selection
  gop_encode.py                reference motion estimation and GOP decisions
  p_tokenizer/                 self-contained residual encoder
  video.py                     complete fixed-FPS video stream
  cli.py                       single-video inference example
examples/generate.py
tests/                         small functional checks, not benchmark evaluation
```

Model weights, videos, training code and evaluation infrastructure are supplied separately. The vLLM-derived code retains its license headers and the Apache-2.0 text in `third_party/LICENSE.vllm`.
