# AdaCodec streaming video inference

This directory packages AdaCodec's streaming video pipeline, a minimal chat service, and an external vLLM model plugin.

The service accepts a growing conversation of image frames. Within each session it decodes, estimates motion, and builds tensors only for new frames. Stable multimodal IDs and vLLM's processor/prefix caches allow reuse of prior inputs.

Video input is incremental. Text replies are complete JSON responses per turn; SSE token streaming is not implemented.

## Contents

```text
src/adacodec_streaming/   # sessions, request builder, motion backend, cache patch, service, CLI
src/adacodec_vl/          # config, native PTokenizer, thin external vLLM adapter/registration
cpp/                     # optional standalone C++ motion-estimation extension
scripts/                 # launch and cumulative-frame client
tests/                   # CPU checks and optional installed-vLLM source contract check
docs/                    # compatibility, cache patch, and protocol details
```

## Compatibility


| Component         | Serving reference                        |
| ----------------- | ---------------------------------------- |
| Python            | 3.12                                     |
| vLLM              | 0.22.0; historical wheel`0.22.0+cu129`   |
| PyTorch           | 2.11.0; historical wheel`2.11.0+cu129`   |
| Transformers      | 5.12.1                                   |
| FastAPI / Uvicorn | 0.136.3 / 0.49.0                         |
| Deployment        | Linux, one CUDA GPU, one service process |

These versions come from the original serving environment. Newer vLLM releases are not automatically supported.

## Installation

```bash
python3.12 -m venv /path/to/venvs/adacodec-streaming
source /path/to/venvs/adacodec-streaming/bin/activate
export STREAMING_ROOT=/path/to/adacodec-github/streaming
```

First install matching vLLM 0.22.0 and PyTorch 2.11.0 wheels for your CUDA/driver combination using the [official vLLM installation instructions](https://docs.vllm.ai/). The historical combination was **cu129 for both**. The Python package version pins do not choose a CUDA wheel variant or install a GPU driver. Once those wheels are installed:

```bash
python -m pip install -e "${STREAMING_ROOT}[serve]"
python -m adacodec_streaming check-env
```

The `serve` extra and `requirements-vllm022.txt` record the same Python version constraints. Compatible preinstalled local CUDA wheels satisfy these pins.

### Optional C++ motion estimation

For production, build the small C++ addon. It contains AdaCodec's motion kernel and a pybind11 wrapper.

Linux build requirements: a C++17 compiler with OpenMP, Python development headers, and pybind11. With the serving environment activated:

```bash
python -m pip install pybind11==3.0.4
bash "${STREAMING_ROOT}/scripts/build_me.sh" --no-build-isolation
python -c 'import adacodec_me; print(adacodec_me.__file__)'
```

`--me-backend auto` uses this addon when available and otherwise uses the included Torch reference implementation. `--me-backend cpp` requires the addon and fails explicitly if it is missing. The Torch backend is useful for portability/testing; select its device with `--me-device cpu` or an explicit CUDA device. P-frame encoding remains inside the vLLM model on its GPU in both cases.

## Start the service

```bash
CUDA_VISIBLE_DEVICES=0 bash "${STREAMING_ROOT}/scripts/serve.sh" \
  --model /path/to/models/adacodec-native \
  --host 127.0.0.1 --port 8000 \
  --cache-patch on --me-backend cpp \
  --max-model-len 16384 --gpu-memory-utilization 0.55
```

```bash
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/v1/models
```

## Send a cumulative-frame stream

```bash
python "${STREAMING_ROOT}/scripts/client.py" \
  --base-url http://127.0.0.1:8000 \
  --frames /path/to/ordered_jpeg_or_png_frames \
  --question "Describe important changes as new frames arrive." \
  --fps 4 --chunk-frames 32 --limit 64
```

Frame filenames must sort in time order. The client sends cumulative messages, includes assistant replies in later turns, and adds timestamps at `1/fps` intervals. It prints one JSON result per frame. `--realtime` adds a sleep between turns; inference/backpressure time is additional, so this is a simple demonstration rather than a real-time capture scheduler.

Clients may use `POST /v1/chat/completions` directly. Supply a distinct `session_id` or `x-streaming-session` header and cumulative `messages` containing base64 `image_url` parts. Keep already-sent frames and their data URLs unchanged to maximize reuse. The header takes precedence. Local file paths and remote image URLs are not accepted by this service. See [the protocol](docs/protocol.md) for an example body and limits.

Replies preserve special control tokens by default (`skip_special_tokens=false`), including `</silence>` and `</response>` when produced by the model. `stream=true` is rejected explicitly: incoming video is incremental, while outgoing text is returned as a complete JSON response.

## Cache behavior and patch switch

`--cache-patch on` applies the documented vLLM 0.22.0 passthrough-cache correction in memory **before** engine construction. It checks the installed version and exact expected guard, then replaces one method on the processor class. No installed Python source file is changed. Source drift is an error, not a silently skipped optimization.

To use the unmodified vLLM processor behavior, start a **new process** with:

```bash
CUDA_VISIBLE_DEVICES=0 bash "${STREAMING_ROOT}/scripts/serve.sh" \
  --model /path/to/models/adacodec-native \
  --cache-patch off --me-backend cpp
```

With the patch off, requests still use the same model inputs, but vLLM may rebuild/resend old passthrough processor items. The incremental application builder still avoids repeated frame decode/ME. Disabling the patch does not make other vLLM versions supported. Read [the patch description](docs/cache_patch.md) before changing the runtime.
