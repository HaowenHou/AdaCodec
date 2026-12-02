# AdaCodec video preprocessing

This directory prepares video inputs for AdaCodec training and evaluation. The pipeline samples and resizes videos with FFmpeg, estimates motion between consecutive decoded frames, selects I/P frame groups, and writes motion vectors and residual images to indexed tar files.

## Build

Requirements on Linux:

- A C++17 compiler with OpenMP support, such as GCC/g++.
- `make`, libjpeg development headers, and OpenSSL/libcrypto development headers.
- `ffmpeg` and `ffprobe` available on `PATH`, with the `libx264` encoder.

For example, on Ubuntu/Debian, install the system dependencies using your configured package mirror:

```bash
sudo apt-get update
sudo apt-get install build-essential libjpeg-dev libssl-dev ffmpeg python3 python3-venv
```

Set the absolute path of this directory and build:

```bash
export PREPROCESS_ROOT=/path/to/adacodec-github/preprocess
make -C "${PREPROCESS_ROOT}"
"${PREPROCESS_ROOT}/build/adacodec_preprocess" --help
```

The default build uses `-O3 -std=c++17 -fopenmp` and links libjpeg and libcrypto. Use `NATIVE=1` to enable `-march=native` when building for the current CPU. `CXX`, `CPPFLAGS`, `CXXFLAGS`, `LDFLAGS`, `LDLIBS`, and `BUILD_DIR` can be overridden with make variables.

## Process one video

```bash
"${PREPROCESS_ROOT}/build/adacodec_preprocess" \
  --video /path/to/input.mp4 \
  --run-preprocess --preprocess-mode file \
  --fps 2 --width 512 --height 512 \
  --preprocess-output-dir /path/to/output/preprocessed \
  --output-dir /path/to/output/gop \
  --workers-list 8 --parallelism frame \
  --video-id-mode relpath_hash \
  --save-mode stream --stream-chunk-frames 2048 \
  --pcost-threshold 31566629 --min-p 0 --max-p 16
```

Use a new output directory for each run. The program refuses to overwrite existing preprocessed videos, tar/index files, dataset manifests, or preprocessing mapping records by default. The low-level `--overwrite-outputs` option is explicit and is not enabled by the batch runner.

## Prepare balanced batch jobs

Create a JSONL manifest. Each row contains a video path and, optionally, a path relative to its video root and a known duration:

```json
{"path":"/path/to/videos/clip_a.mp4","relative_path":"collection/clip_a.mp4","duration_seconds":12.5}
{"path":"/path/to/videos/clip_b.mov","relative_path":"collection/clip_b.mov"}
```

A plain list with one video path per line is also accepted. Relative input paths are resolved against `--video-root` when supplied, or otherwise against the manifest's directory. `--video-root` also derives `relative_path` when that field is omitted. With neither a root nor a relative path, the input basename is used.

Paths must identify existing files. Relative output paths must remain within the output tree. The preparer rejects different inputs whose paths would map to the same preprocessed MP4; identical duplicate rows are deduplicated. MP4 output replaces the original filename extension while preserving the relative directory structure.

```bash
python3 "${PREPROCESS_ROOT}/scripts/prepare_jobs.py" \
  --input /path/to/videos.jsonl \
  --output-dir /path/to/jobs \
  --nodes 1 --lanes 16 \
  --fps 2 4 8 16 \
  --probe-workers 64
```

Missing durations are obtained with parallel ffprobe processes; supplied durations must be actual finite positive video durations. They affect scheduling and progress estimates, while decoding determines the real output frame count.

**Every FPS level is balanced separately.** For a given FPS, the scheduler uses `ceil(duration × FPS)` as its estimated work, assigns longest jobs first across nodes, and then balances each node's work across its lanes. Videos remain whole; a very long video can therefore limit achievable balance. There is no mixed-FPS load balancing step. `jobs.json` records each lane's video count, total duration, estimated frames, and input list.

Job directories are created once and can be shared read-only by every worker node. Reusing an existing job directory is rejected.

## Run a node

Inspect commands first, without creating processing outputs:

```bash
python3 "${PREPROCESS_ROOT}/scripts/run_node.py" \
  --jobs /path/to/jobs/jobs.json \
  --node-rank 0 \
  --output-root /path/to/shared_output \
  --dry-run
```

Run the same command without `--dry-run`:

```bash
python3 "${PREPROCESS_ROOT}/scripts/run_node.py" \
  --jobs /path/to/jobs/jobs.json \
  --node-rank 0 \
  --output-root /path/to/shared_output
```

The shell wrapper accepts the same arguments:

```bash
PYTHON_BIN=python3 bash "${PREPROCESS_ROOT}/scripts/run_node.sh" \
  --jobs /path/to/jobs/jobs.json --node-rank 0 \
  --output-root /path/to/shared_output
```

For multi-node processing, prepare jobs with the desired `--nodes` count, then run one node command on each machine with ranks `0` through `nodes-1`. All machines need the same input paths, shared job files, and output root. No SSH or scheduler-specific launcher is embedded in the package.

Default production settings:


| Setting                            |       Value |
| ---------------------------------- | ----------: |
| Lanes per node                     |          16 |
| OpenMP ME workers per lane         |           8 |
| Preprocessing mode                 |      `file` |
| Saving mode                        |    `stream` |
| Streaming chunk                    | 2048 frames |
| Output frame dimensions            |  512 × 512 |
| Motion block size / search range   |     16 / 32 |
| PCost threshold                    |    31566629 |
| Minimum / maximum P frames per GOP |      0 / 16 |
| I-frame / residual JPEG quality    |     95 / 85 |

The preparer's `--lanes` and runner's `--workers-per-lane` allow other CPU allocations when needed. FPS levels are processed sequentially on each node; lanes within one FPS run concurrently. Empty lanes are skipped. `--fps 2 4` selects prepared levels without changing their partitioning.

The batch runner always requests `file` preprocessing and `stream` saving with a 2048-frame chunk. Streaming bounds the frame/motion working set by the chunk size and GOP state, rather than loading an entire long video into memory; total memory still scales with resolution, chunk size, and active lanes.

OpenMP limits apply to motion-estimation workers. FFmpeg threading is left at its historical default unless `--ffmpeg-threads N` is set. Changing FFmpeg/x264 threading or versions can change decoded pixels after re-encoding and may affect GOP decisions close to the threshold. Keep these settings fixed for comparisons requiring identical preprocessing.

## Output layout

```text
shared_output/
  fps_2/
    preprocessed/
      shard_000000/
        collection/clip_a.mp4
        preprocess_mapping.jsonl
    gop/
      shard_000000/
        clip_a-HASH.tar
        clip_a-HASH_index.jsonl
        dataset_index.json
    logs/
      node_000/
        commands.json
        lane_00.stdout.jsonl
        lane_00.stderr.log
        lane_00.bad.jsonl
        summary.json
  fps_4/
    ...
```

Shard IDs are unique across all nodes within one FPS. This produces a single GOP parent and matching preprocessed-video parent that Stage1 can discover directly. `lane_XX.bad.jsonl` is created when a skipped video is recorded; it need not exist for a successful lane.

Each node/FPS summary reports `complete`, `partial`, or `failed`. A rerun using the same node/FPS log directory is rejected. By default, a bad video fails its lane. With `--continue-on-error`, remaining videos are processed and skipped videos are recorded. The runner returns `0` for complete output, `1` for a failed lane, and `2` for partial output containing skipped videos. An interrupted run terminates the active C++/FFmpeg worker groups and returns `130`; partial files should not be treated as completed output.

## Use with Stage1

For the sibling [Stage1 package](../stage1/README.md), use:

```text
paths.gop_root=/path/to/shared_output/fps_2/gop
paths.video_root=/path/to/shared_output/fps_2/preprocessed
```
