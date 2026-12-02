# AdaCodec Stage 1 training

This package trains AdaCodec's compact P-tokenizer with frozen visual supervision. Each sample contains a reference frame, a sequence of motion-and-residual P-frames, and a target frame. A frozen Qwen3-VL visual encoder supplies the reference and target features; the P-tokenizer and a temporary reconstruction module predict the target feature.

The training loss is the sum of L1 distance and cosine distance between the predicted and teacher target features. The auxiliary reconstruction module is used only during Stage 1 and is removed before Stage 2.

## Requirements

- Linux with one or more CUDA GPUs
- Python 3.12
- PyTorch 2.8.0
- A local Qwen3-VL teacher checkpoint containing `config.json`, `model.safetensors.index.json`, and all referenced `model.visual.*` weight shards
- GOP tar/index data and matching preprocessed RGB videos produced by [`../preprocess/`](../preprocess/README.md)

The default configuration uses FlashAttention 2. Install a build that matches the local PyTorch and CUDA versions. For a slower path without FlashAttention 2, pass `model.attn_implementation=eager` to the validation and training commands.

## Installation

```bash
cd /absolute/path/to/AdaCodec/stage1
export STAGE1_ROOT="$(pwd)"

conda create -n adacodec-stage1 python=3.12 -y
conda activate adacodec-stage1
python -m pip install -e "${STAGE1_ROOT}[wandb]"
```

The `wandb` extra is optional. Without it, keep `wandb.enabled=false`, which is the default. The `legacy-encoders` extra is needed only for the older Transformers/OpenCLIP branches; it is not needed for the default Qwen3-VL path.

## Prepare data

Use one FPS setting per GOP/video source pair. The RGB videos must be the same preprocessed videos used to compute the indexed residual and motion data.

For output produced by the sibling preprocessor, the paths are usually:

```text
/absolute/path/to/shared_output/fps_2/gop
/absolute/path/to/shared_output/fps_2/preprocessed
```

The GOP directory may be flat or sharded. Each source or immediate shard directory needs a `dataset_index.json`; every referenced tar file needs its matching `*_index.jsonl`. See [`docs/data_format.md`](docs/data_format.md) for the exact manifest, byte-offset index, payload normalization, and sharding rules.

## Validate inputs

Run the input check before model initialization:

```bash
python "${STAGE1_ROOT}/scripts/check_setup.py" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/shared_output/fps_2/gop \
  paths.video_root=/absolute/path/to/shared_output/fps_2/preprocessed
```

If FlashAttention 2 is unavailable:

```bash
python "${STAGE1_ROOT}/scripts/check_setup.py" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/shared_output/fps_2/gop \
  paths.video_root=/absolute/path/to/shared_output/fps_2/preprocessed \
  model.attn_implementation=eager
```

The check verifies the teacher's visual weight index, local shards, GOP manifests, matching video roots, and resolved output directory. It does not allocate the model or start distributed workers.

## Train

### One GPU

```bash
bash "${STAGE1_ROOT}/scripts/train.sh" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/shared_output/fps_2/gop \
  paths.video_root=/absolute/path/to/shared_output/fps_2/preprocessed
```

### One machine with multiple GPUs

```bash
NPROC_PER_NODE=8 \
RUN_ID=adacodec_stage1_8gpu \
bash "${STAGE1_ROOT}/scripts/train.sh" \
  paths.teacher_model=/absolute/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/path/to/shared_output/fps_2/gop \
  paths.video_root=/absolute/path/to/shared_output/fps_2/preprocessed
```

`NPROC_PER_NODE` controls the number of local torchrun workers. The configured `training.batch_size` is per process. Adjust `training.gradient_accumulation_steps` when matching a target global batch size:

```text
global batch = batch size per process × GPU count × gradient accumulation steps
```

### Multiple machines

Run the same command on every machine with a different `NODE_RANK`. Every machine must see the same teacher, data, cache, and output paths, and must use the same `RUN_ID` or `OUTPUT_DIR`.

```bash
NNODES=2 \
NODE_RANK=0 \
NPROC_PER_NODE=8 \
MASTER_ADDR=10.0.0.1 \
MASTER_PORT=29500 \
RUN_ID=adacodec_stage1_2node \
bash "${STAGE1_ROOT}/scripts/train.sh" \
  paths.teacher_model=/absolute/shared/path/to/qwen3-vl-8b \
  paths.gop_root=/absolute/shared/path/to/fps_2/gop \
  paths.video_root=/absolute/shared/path/to/fps_2/preprocessed \
  paths.cache_dir=/absolute/shared/path/to/stage1-cache
```

On the second machine, use the same command with `NODE_RANK=1`.
