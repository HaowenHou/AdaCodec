# GOP output format

## Preprocessing

With `--run-preprocess --preprocess-mode file`, FFmpeg samples the requested FPS and resizes to the fixed width/height with bicubic interpolation, setting square sample aspect ratio. The retained configuration writes H.264 MP4 with libx264, preset `medium`, CRF 20 and yuv420p pixels. Audio is removed when FPS sampling is enabled.

The C++ program decodes the resulting MP4 into RGB frames and constructs AdaCodec GOPs. Motion estimation operates on 16 × 16 macroblocks by default, using the preceding decoded frame as the prediction reference. Motion vectors and RGB residuals are retained for frames classified as P frames. I-frame selection uses the PCost threshold and the configured minimum/maximum P-frame constraints.

The first decoded frame is an I frame. Indices are zero-based in the **preprocessed** video. The output preserves the relative directory path while replacing its filename extension with `.mp4`. The input-to-output mapping is saved in `preprocess_mapping.jsonl`.

## Dataset manifest

Each output shard has `dataset_index.json` containing:

```json
{
  "num_videos": 1,
  "videos": [
    {
      "video_id": "clip_a-01234567",
      "relative_path": "collection/clip_a.mp4",
      "source_path": "/path/to/original/clip_a.mov",
      "processed_path": "/path/to/output/preprocessed/shard_000000/collection/clip_a.mp4",
      "tar_file": "clip_a-01234567.tar",
      "index_file": "clip_a-01234567_index.jsonl",
      "width": 512,
      "height": 512,
      "fps": 2.0,
      "frame_count": 17,
      "num_gops": 1
    }
  ]
}
```

The real manifest also contains duration, I-frame positions, worker settings and timing fields. `tar_file` and `index_file` are relative to the shard directory. The hash suffix for `relpath_hash` IDs is the first eight hexadecimal characters of SHA1 over the relative path used by the C++ encoder; for file preprocessing, this is the MP4 relative path.

The `processed_path` field records the current absolute video location. Consumers can instead pair the GOP parent with a video root and join `relative_path`; this supports relocating the output tree together.

## Tar payloads and sidecar indices

Each video has one uncompressed tar file containing members such as:

```text
gop_000000/i_frame.jpg
gop_000000/p_0000_mv.bin
gop_000000/p_0000_res.jpg
gop_000000/p_0001_mv.bin
gop_000000/p_0001_res.jpg
gop_000001/i_frame.jpg
...
```

The first line of the separate `*_index.jsonl` file is a metadata object containing geometry, FPS, frame count, I-frame indices and encoder parameters. Metadata is stored in the JSONL sidecar, not as an additional member of the tar file. Remaining lines are GOP objects:

```json
{
  "type": "gop",
  "gop_idx": 0,
  "num_frames": 3,
  "i_frame_idx": 0,
  "i_frame_path": "gop_000000/i_frame.jpg",
  "i_frame_offset": 512,
  "i_frame_size": 12345,
  "p_frames": [
    {
      "p_idx": 0,
      "frame_idx": 1,
      "mv_path": "gop_000000/p_0000_mv.bin",
      "mv_offset": 13824,
      "mv_size": 4096,
      "res_path": "gop_000000/p_0000_res.jpg",
      "res_offset": 18432,
      "res_size": 5000
    }
  ]
}
```

The example illustrates field names and omits the second P-frame object. Example offsets and sizes are not a runnable sample. Offsets always point to payload bytes after a 512-byte tar header. Consumers can seek directly to the offset and read the specified size without extracting the archive.

## Pixel and motion-vector interpretation

- I-frame JPEGs store RGB images, with default quality 95.
- Residual JPEGs store a quantized signed residual representation, with default quality 85. The training reader maps decoded uint8 values back using `(pixel * 2 - 255) / 255`.
- Motion-vector payloads are signed int16 little-endian `(x, y)` pairs in macroblock raster order. Their byte length is `ceil(width / block_size) × ceil(height / block_size) × 4`.
- The Stage1 reader expands each vector over its macroblock, divides vector values by 32 and clamps to [-1, 1]. Its five-channel residual input is `[R, G, B, MV_X, MV_Y]`. Reference/target RGB frames are normalized to [-1, 1].

The tar JPEGs provide I frames and residuals. The corresponding preprocessed MP4 supplies arbitrary reference/target RGB frames, including sliding references that occur within a GOP. Preserve both output parents for Stage1 training.

## Storage and numerical comparisons

The production runner uses streaming saving with a 2048-frame chunk. The sidecar still records one continuous frame index sequence across chunk boundaries and includes every decoded frame exactly once as an I or P frame.

JPEG encoding uses libjpeg. The storage format is compatible with the original Python training reader; byte equality against a different JPEG encoder or FFmpeg preprocessing configuration is not guaranteed. Compare I-frame positions, motion/residual values and decoded content under fixed preprocessing and encoding settings when assessing numerical consistency.
