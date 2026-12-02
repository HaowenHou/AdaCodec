import json
import os
import subprocess
import sys

import av
import numpy as np

from adacodec_vllm.video import load_video
from adacodec_vllm.processing_adacodec import AdaCodecProcessor


def write_video(path, count=20):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), (i * 8) % 256, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_whole_clip_sampling_and_cpu_dry_run(released_checkpoint, tmp_path):
    path = tmp_path / "clip.mp4"
    write_video(path)
    sampled = load_video(path, fps=10, image_size=32)
    assert len(sampled.frames) == 20
    assert sampled.timestamps[0] == 0 and sampled.timestamps[-1] >= 1.8
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "adacodec_vllm.cli",
            "--model",
            str(released_checkpoint),
            "--video",
            str(path),
            "--question",
            "Describe this video",
            "--fps",
            "2",
            "--max-visual-tokens",
            "2",
            "--force-all-i",
            "--dry-run",
        ],
        text=True,
        capture_output=True,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["candidate_frames"] == 4
    assert report["candidate_gops"] == 4
    assert report["selected_frames"] == report["selected_gops"] == 2
    assert report["selected_gop_indices"] == [0, 3]
    assert report["visual_tokens"] <= report["visual_token_budget"] == 2
    assert report["estimated_prompt_tokens"] <= report["prompt_token_budget"]


def test_full_fps_stream_is_not_capped_at_64_frames(tokenizer, tmp_path):
    path = tmp_path / "longer.mp4"
    write_video(path, count=120)
    processor = AdaCodecProcessor(tokenizer, fps=10, image_size=32, num_latent_tokens=4)
    prepared = processor.process_video(
        path, "Describe", force_all_i=True, max_visual_tokens=3, max_prompt_tokens=1000
    )
    assert prepared.candidate_frames == prepared.candidate_gops == 120
    assert len(prepared.frame_indices) == len(prepared.selected_gop_indices) == 3
    assert prepared.frame_indices[0] == 0 and prepared.frame_indices[-1] == 119
    assert prepared.timestamps[-1] >= 11.8
