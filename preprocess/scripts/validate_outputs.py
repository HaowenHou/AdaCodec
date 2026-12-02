#!/usr/bin/env python3
"""Check GOP manifests, tar payload offsets, frame coverage and optional image/video decoding."""
import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def payload(tar, members, path, offset, size):
    require(path in members, f"Missing tar member: {path}")
    member = members[path]
    require(member.isfile(), f"Not a regular tar member: {path}")
    require(member.offset_data == int(offset), f"Wrong data offset for {path}")
    require(member.size == int(size), f"Wrong payload size for {path}")
    return tar.extractfile(member).read()


def check_jpeg(data, width, height):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Install Pillow for --decode-jpegs") from exc
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        require(image.size == (width, height), f"JPEG size mismatch: {image.size}")


def validate_dataset(root, decode_jpegs=False, check_videos=False, video_root=None):
    index = json.loads((root / "dataset_index.json").read_text())
    videos = index.get("videos", [])
    require(bool(videos), f"Empty dataset: {root}")
    require(index.get("num_videos", len(videos)) == len(videos), "Manifest video count mismatch")
    counts = {"videos": 0, "gops": 0, "p_frames": 0, "jpeg_checks": 0, "video_checks": 0}
    for video in videos:
        tar_path, index_path = root / video["tar_file"], root / video["index_file"]
        with index_path.open() as file:
            metadata = json.loads(next(file))
            require(metadata["type"] == "metadata", "The first index row must be metadata")
            gops = [row for line in file if line.strip() for row in [json.loads(line)] if row.get("type") == "gop"]
        for key in ("video_id", "relative_path", "width", "height", "fps", "frame_count", "num_gops"):
            require(metadata[key] == video[key], f"Manifest/index mismatch: {key}")
        require(len(gops) == metadata["num_gops"], "GOP count mismatch")
        width, height = metadata["width"], metadata["height"]
        block = metadata["encoder_params"]["block_size"]
        mv_size = math.ceil(width / block) * math.ceil(height / block) * 4
        seen, iframe_indices = [], []
        with tarfile.open(tar_path, "r:") as tar:
            all_members = tar.getmembers()
            members = {member.name: member for member in all_members}
            require(len(members) == len(all_members), "Duplicate tar member names")
            require(len(members) == len(gops) + 2 * sum(len(gop["p_frames"]) for gop in gops), "Unexpected tar member count")
            for gop_id, gop in enumerate(gops):
                frames = gop["p_frames"]
                require(gop["gop_idx"] == gop_id, "GOP IDs are not sequential")
                require(gop["i_frame_path"] == f"gop_{gop_id:06d}/i_frame.jpg", "Unexpected I-frame path")
                require(gop["num_frames"] == 1 + len(frames), "GOP frame count mismatch")
                require(len(frames) <= metadata["max_p_frames_per_gop"], "GOP exceeds max-p")
                seen.append(gop["i_frame_idx"])
                iframe_indices.append(gop["i_frame_idx"])
                image = payload(tar, members, gop["i_frame_path"], gop["i_frame_offset"], gop["i_frame_size"])
                if decode_jpegs:
                    check_jpeg(image, width, height)
                    counts["jpeg_checks"] += 1
                for p_index, frame in enumerate(frames):
                    require(frame["p_idx"] == p_index, "P-frame IDs are not sequential")
                    expected = f"gop_{gop_id:06d}/p_{p_index:04d}"
                    require(frame["mv_path"] == expected + "_mv.bin" and frame["res_path"] == expected + "_res.jpg", "Unexpected P-frame payload path")
                    seen.append(frame["frame_idx"])
                    motion = payload(tar, members, frame["mv_path"], frame["mv_offset"], frame["mv_size"])
                    require(len(motion) == mv_size, "Motion-vector grid size mismatch")
                    residual = payload(tar, members, frame["res_path"], frame["res_offset"], frame["res_size"])
                    if decode_jpegs:
                        check_jpeg(residual, width, height)
                        counts["jpeg_checks"] += 1
                    counts["p_frames"] += 1
                counts["gops"] += 1
        require(seen == list(range(metadata["frame_count"])), "Frames are missing, duplicated, or out of order")
        require(iframe_indices == metadata["selected_i_frame_indices"], "I-frame positions differ from metadata")
        if check_videos:
            if video_root:
                base = video_root / root.name if (video_root / root.name).is_dir() else video_root
                path = base / video["relative_path"]
            else:
                require(bool(video.get("processed_path")), "Supply --video-root when processed_path is unavailable")
                path = Path(video["processed_path"])
            proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path)],
                                  capture_output=True, text=True, timeout=60)
            require(proc.returncode == 0, f"ffprobe failed: {path}: {proc.stderr}")
            stream = json.loads(proc.stdout)["streams"][0]
            require((stream["width"], stream["height"]) == (width, height), "Processed video dimensions differ")
            if stream.get("nb_frames", "N/A") != "N/A":
                require(int(stream["nb_frames"]) == metadata["frame_count"], "Processed video frame count differs")
            numerator, denominator = stream["avg_frame_rate"].split("/")
            fps = float(numerator) / float(denominator)
            require(abs(fps - metadata["fps"]) < 1e-3, "Processed video FPS differs")
            counts["video_checks"] += 1
        counts["videos"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gop-root", type=Path, required=True, help="A dataset or parent of shard datasets")
    parser.add_argument("--video-root", type=Path, help="Override recorded preprocessed video paths")
    parser.add_argument("--decode-jpegs", action="store_true", help="Fully decode every I/residual JPEG with Pillow")
    parser.add_argument("--check-videos", action="store_true", help="ffprobe the corresponding preprocessed MP4 files")
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--jobs", type=Path, help="Also require the complete video count from jobs.json for one FPS")
    args = parser.parse_args()
    root = args.gop_root.expanduser().resolve()
    datasets = ([root] if (root / "dataset_index.json").is_file() else [])
    datasets += sorted(path.parent for path in root.glob("*/dataset_index.json"))
    require(bool(datasets), f"No dataset_index.json under {root} or its immediate children")
    totals = {"videos": 0, "gops": 0, "p_frames": 0, "jpeg_checks": 0, "video_checks": 0}
    errors = []
    for dataset in datasets:
        try:
            count = validate_dataset(dataset, args.decode_jpegs, args.check_videos,
                                     args.video_root.expanduser().resolve() if args.video_root else None)
            for key, value in count.items():
                totals[key] += value
        except (ValueError, KeyError, OSError, StopIteration, tarfile.TarError, subprocess.SubprocessError) as exc:
            errors.append({"dataset": str(dataset), "error": str(exc)})
    if args.jobs:
        expected = json.loads(args.jobs.read_text())["video_count"]
        if totals["videos"] != expected:
            errors.append({"dataset": str(root), "error": f"Expected {expected} videos from jobs.json, validated {totals['videos']}"})
    report = {"status": "ok" if not errors else "failed", "datasets": len(datasets), **totals, "errors": errors}
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
