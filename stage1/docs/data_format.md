# Stage1 GOP training data

Stage1 consumes precomputed GOP data and corresponding RGB videos. This directory provides the training reader, not a raw-video codec preprocessing pipeline.

## Directory layout

A flat source:

```text
gop_root/
  dataset_index.json
  clip_a.tar
  clip_a_index.jsonl
video_root/
  relative/path/clip_a.mp4
```

A sharded source can place the same files under immediate children such as `shard_000/`, `shard_001/`, and so on. Each child needs its own `dataset_index.json`. Pair each GOP root with its RGB `video_root` in `data.sources`. If an RGB root has a matching shard subdirectory, the reader uses that directory automatically; otherwise it uses the supplied root.

Use one FPS setting for the GOP source and its corresponding RGB videos. The data reader joins each video's `relative_path` with the resolved video root. The path must identify the same preprocessed video used to compute residuals and motion vectors, with consistent frame indices, resolution, and FPS.

## Dataset manifest

Minimal `dataset_index.json`:

```json
{
  "num_videos": 1,
  "videos": [
    {
      "video_id": "clip_a",
      "relative_path": "relative/path/clip_a.mp4",
      "tar_file": "clip_a.tar",
      "index_file": "clip_a_index.jsonl",
      "width": 512,
      "height": 512
    }
  ]
}
```

`tar_file` and `index_file` are relative to the directory containing the manifest, or absolute paths to existing files. The training reader requires the six per-video fields shown above. Additional preprocessing metadata can remain in the manifest.

## Per-video byte-offset index

The first line of `clip_a_index.jsonl` is a metadata object. The reader skips that first line. Subsequent GOP records have the following structure:

```json
{
  "type": "gop",
  "i_frame_offset": 512,
  "i_frame_size": 12345,
  "p_frames": [
    {
      "frame_idx": 1,
      "mv_offset": 13824,
      "mv_size": 4096,
      "res_offset": 18432,
      "res_size": 5000
    }
  ]
}
```

Offsets are byte offsets of payload data inside the tar file, not tar-header offsets. Sizes are exact payload sizes. The values above illustrate the schema; they are not offsets for a usable sample.

Payloads:

- I frames: JPEG images, decoded as RGB and normalized by `image / 127.5 - 1`.
- Residuals: JPEG-encoded residual images. The reader reverses the stored uint8 mapping with `(pixel * 2 - 255) / 255`.
- Motion vectors: signed int16 `(x, y)` pairs on a macroblock grid with `ceil(width / block_size) × ceil(height / block_size)` blocks. The historical reader uses native-endian int16 pairs; preprocessing should use the same little-endian format on the supported Linux machines. Vectors are expanded over their macroblocks, divided by 32, and clamped to [-1, 1].

Each residual input has five channels `[R, G, B, MV_X, MV_Y]`. Target frames are decoded from the RGB video using `frame_idx`. Sliding-window references can be I frames or decoded RGB P frames. The residual sequence includes the residual for the target frame.

## Split, curriculum, and cache

The reader discovers source names deterministically and splits by video using `seed=42`; the default validation fraction is 0.0005. The actual split and sample count depend on the supplied source manifests. Validation uses the first reference in each GOP and evaluates the configured residual sequence lengths. Training samples variable sequence lengths according to the L4/L8/L12/L16 curriculum.

The first run scans per-video indices and builds a metadata cache. The default cache directory is inside the run output directory and can be moved using `paths.cache_dir`. In a multi-node run, use the same inputs and shared cache directory on all nodes.

