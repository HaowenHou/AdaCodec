# AdaCodec: A Predictive Visual Code for Video MLLMs

[Project page](https://haowenhou.github.io/AdaCodec-Page/) · [Model checkpoint](https://huggingface.co/haowenhou/AdaCodec)


🔥 <strong>AdaCodec is accepted by NeurIPS 2026 as Spotlight.</strong>

🔥 <strong>AdaCodec is used in <a href="https://joyai-vl-video-future-academy-jd.github.io/JoyAI-VL-Interaction/">JoyAI-VL-Interaction: Real-Time Vision-Language Interaction Intelligence</a>.</strong>


AdaCodec replaces the usual per-frame RGB interface of a video multimodal large language model (MLLM) with a predictive visual code. It encodes an adaptively selected reference frame as a full I-frame and represents predictable intermediate frames as compact motion-and-residual P-tokens. This removes repeated visual content before it enters the language-model context.

This repository contains the video preprocessor, Stage 1 P-tokenizer training code, offline vLLM inference, and an experimental streaming service. The released checkpoint is available as [`haowenhou/AdaCodec`](https://huggingface.co/haowenhou/AdaCodec).

## Repository layout


| Path                                  | Contents                                                                                                                 |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| [`preprocess/`](preprocess/README.md) | C++ video preprocessing, motion estimation, adaptive GOP construction, indexed tar output, and balanced batch scheduling |
| [`stage1/`](stage1/README.md)         | Stage 1 teacher-feature alignment for the P-tokenizer and auxiliary reconstruction module                                |
| [`inference/`](inference/README.md)   | Standalone out-of-tree vLLM adapter and single-video inference CLI                                                       |
| [`streaming/`](streaming/README.md)   | Incremental frame ingestion, a small chat service, and an external vLLM plugin                                           |

## Quick start: offline video inference

The reference inference adapter targets Python 3.12, vLLM 0.22.0, and Transformers 5.12.1. Install a vLLM/PyTorch wheel combination that matches the CUDA driver on the inference machine.

```bash
cd /absolute/path/to/AdaCodec
export ADACODEC_ROOT="$(pwd)"

conda create -n adacodec-inference python=3.12 -y
conda activate adacodec-inference
python -m pip install -e "${ADACODEC_ROOT}/inference[runtime]"
```

Run the released checkpoint directly from Hugging Face:

```bash
adacodec-infer \
  --model haowenhou/AdaCodec \
  --video /absolute/path/to/video.mp4 \
  --question "Describe what happens in the video."
```

The default path decodes the complete video at 2 FPS, constructs adaptive GOPs, and selects complete GOPs under both the visual-token and prompt-token budgets. It does not first reduce the video to a fixed frame count.

For an explicit 64k setup:

```bash
adacodec-infer \
  --model haowenhou/AdaCodec \
  --video /absolute/path/to/video.mp4 \
  --question "Describe the changes over time." \
  --fps 2 \
  --max-visual-tokens 65000 \
  --max-prompt-tokens 65000 \
  --max-model-len 65536 \
  --max-tokens 500
```

See [`inference/README.md`](inference/README.md) for the Python API, dry-run budget inspection, tensor parallelism, checkpoint validation, and GPU smoke tests.

## Video preprocessing

The preprocessor converts ordinary videos into the indexed GOP format consumed by Stage 1 and by a Stage 2 data plugin. It requires Linux, a C++17 compiler with OpenMP, FFmpeg/ffprobe, libjpeg, and OpenSSL/libcrypto.

```bash
cd /absolute/path/to/AdaCodec
export ADACODEC_ROOT="$(pwd)"

make -C "${ADACODEC_ROOT}/preprocess"
"${ADACODEC_ROOT}/preprocess/build/adacodec_preprocess" \
  --video /absolute/path/to/input.mp4 \
  --run-preprocess --preprocess-mode file \
  --fps 2 --width 512 --height 512 \
  --preprocess-output-dir /absolute/path/to/output/preprocessed \
  --output-dir /absolute/path/to/output/gop \
  --workers-list 8 --parallelism frame \
  --video-id-mode relpath_hash \
  --save-mode stream --stream-chunk-frames 2048 \
  --pcost-threshold 31566629 --min-p 0 --max-p 16
```

For a dataset-scale run, use the supplied job preparer and node runner. The production defaults are 16 lanes per machine, 8 motion-estimation workers per lane, `file` preprocessing, `stream` saving, and 2,048 frames per stream chunk. Each requested FPS is balanced independently by estimated frame count. See [`preprocess/README.md`](preprocess/README.md) for complete commands and the output schema.

## Stage 1 training

Stage 1 trains the P-tokenizer and its temporary reconstruction module against a frozen Qwen3-VL visual teacher. A local teacher checkpoint and preprocessed GOP/video pairs are required.

```bash
cd /absolute/path/to/AdaCodec
export ADACODEC_ROOT="$(pwd)"

conda create -n adacodec-stage1 python=3.12 -y
conda activate adacodec-stage1
python -m pip install -e "${ADACODEC_ROOT}/stage1[wandb]"

python "${ADACODEC_ROOT}/stage1/scripts/check_setup.py" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/preprocessed/fps_2/gop \
  paths.video_root=/absolute/path/to/preprocessed/fps_2/preprocessed

NPROC_PER_NODE=8 \
bash "${ADACODEC_ROOT}/stage1/scripts/train.sh" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/preprocessed/fps_2/gop \
  paths.video_root=/absolute/path/to/preprocessed/fps_2/preprocessed
```

See [`stage1/README.md`](stage1/README.md) for attention backends, multi-node launch, configuration, outputs, and data-format details.

## Stage 2 training

The exact Stage 2 training fork is not released because it is coupled to JD-internal tokenized datasets, path remapping, data balancing, fault-tolerant loading, and multi-node launch infrastructure. These system-specific parts are not required by the model itself. A clean port to upstream [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) can keep the AdaCodec changes in a small set of integration points.

### Required LLaMA-Factory changes

The file names below follow the upstream LLaMA-Factory layout. They describe the implementation used for the paper without depending on its internal data system.


| Area            | Typical upstream touch point                                             | Required change                                                                                                                                                                                                  |
| --------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arguments       | `src/llamafactory/hparams/model_args.py`                                 | Add the Stage 1 config/checkpoint paths, I/P token-budget settings, sampling policy, P-tokenizer chunk size, and visual-module freeze switches.                                                                  |
| Processor setup | `src/llamafactory/model/patcher.py`                                      | Attach the GOP sampling policy and token budgets to the multimodal processor; install the AdaCodec model patch after loading Qwen3-VL.                                                                           |
| Loading/export  | `src/llamafactory/model/loader.py` and the save path                     | Load the Stage 1 P-tokenizer weights without treating them as unexpected Qwen3-VL keys, and save them with the final Hugging Face checkpoint.                                                                    |
| Prompt template | `src/llamafactory/data/template.py`                                      | Register a Qwen3-VL template whose video placeholder expands to distinct I-frame and P-frame token blocks.                                                                                                       |
| Multimodal data | `src/llamafactory/data/mm_plugin.py`                                     | Read the`*.tar` plus `*_index.jsonl` GOP format, select complete GOPs under the prompt budget, decode I-frame JPEGs, and return flattened residual and motion tensors with GOP boundaries.                       |
| Batch collation | `src/llamafactory/data/collator.py`                                      | Preserve per-sample GOP boundaries and cumulative P-frame offsets when batching or packing samples.                                                                                                              |
| Model forward   | A focused module such as`src/llamafactory/model/model_utils/adacodec.py` | Run I-frames through the native Qwen3-VL visual tower, P-frames through the Stage 1 P-tokenizer, replace the corresponding special-token embeddings, and pass matching final and DeepStack features to Qwen3-VL. |

The released tokenizer retains the special-token names `<|vcvu_i_pad|>` and `<|vcvu_p_pad|>` for checkpoint compatibility. Resolve their IDs from the tokenizer rather than hard-coding them. In `haowenhou/AdaCodec`, their IDs are also stored as `adacodec_i_token_id` and `adacodec_p_token_id` in `config.json`.

The multimodal plugin should implement the same order as inference:

1. Read all candidate GOP metadata for the sample.
2. Apply `uniform_timestamp_token_budget`, retaining complete GOPs and their temporal order.
3. Expand each selected I-frame to 256 placeholders and each selected P-frame to 16 placeholders at 512 × 512 resolution.
4. Decode only the selected I-frame, residual, and motion payloads.
5. Return enough cumulative-length and GOP-pointer metadata for the collator to reconstruct each sample's I/P grouping.

In the model patch, discard the Stage 1 reconstruction module. The forward path is conceptually:

```python
i_features, i_deepstack = qwen3_vl.visual(i_frames)
p_features, p_deepstack = p_tokenizer(residual_rgb, motion_xy, p_positions)

inputs_embeds[i_token_mask] = i_features
inputs_embeds[p_token_mask] = p_features
outputs = qwen3_vl(
    inputs_embeds=inputs_embeds,
    deepstack_visual_embeds=merge_in_temporal_order(i_deepstack, p_deepstack),
    labels=labels,
)
```

The implementation must also preserve Qwen3-VL's native details:

- duplicate each single I/P input along the temporal axis for the Conv3D stem;
- apply the native 2 × 2 merger to both branches;
- provide P-branch features from the same three visual layers used by DeepStack;
- compute M-RoPE positions from the expanded I/P token sequence;
- keep I/P feature order identical to placeholder order after batching or packing.

## Evaluation protocol

The benchmark harness is not included. The paper uses the following decoding parameters:


| Parameter            | Value |
| -------------------- | ----: |
| `temperature`        |   0.0 |
| `top_p`              |   1.0 |
| `top_k`              |    20 |
| `presence_penalty`   |   0.0 |
| `repetition_penalty` |   1.0 |

The input sequence is:

```text
<|im_start|>user
{GOP_SEQUENCE}
{QUESTION_PROMPT}<|im_end|>
<|im_start|>assistant
```

`GOP_SEQUENCE` is the temporal concatenation of frame segments:

```text
<{timestamp:.1f} seconds><|vision_start|>{I_OR_P_FRAME_TOKENS}<|vision_end|>
```

For multiple-choice questions:

```text
Select the best answer to the following multiple-choice question based on the video.
Respond with only the letter of the correct option.
Question: {question} Possible answer choices:
{options}

The best answer is:
```

For open-ended and numerical questions:

```text
Answer the following question based on the video.
Question: {question}
The best answer is:
```

Use the same FPS, resolution, GOP threshold, prompt template, sampling policy, visual-token budget, and benchmark split when comparing results. A changed codec or FFmpeg path can alter pixels near the predictive-cost threshold and therefore change GOP boundaries.

## Streaming

The [`streaming/`](streaming/README.md) package demonstrates incremental frame ingestion and cache reuse with vLLM 0.22.0. It is separate from the paper's benchmark evaluation: the paper measures offline video inference and does not claim a streaming benchmark result.

## Citation

```bibtex
@inproceedings{hou2026adacodec,
  title     = {AdaCodec: A Predictive Visual Code for Video MLLMs},
  author    = {Haowen Hou and Zhen Huang and Zheming Liang and Qingyi Si and Chenglin Li and Shuai Dong and Kele Shao and Ruilin Li and Dianyi Wang and Nan Duan and Jiaqi Wang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

AdaCodec is built on Qwen3-VL, vLLM, LLaMA-Factory, and lmms-eval. The vLLM-derived adapter code keeps its original license headers; see [`inference/third_party/LICENSE.vllm`](inference/third_party/LICENSE.vllm) and [`streaming/licenses/vllm-APACHE-2.0.txt`](streaming/licenses/vllm-APACHE-2.0.txt).
