#!/usr/bin/env python3
"""Create per-FPS, duration-balanced CPU preprocessing jobs from a video manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import heapq
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import sys


def fps_tag(value):
    return format(float(value), ".12g").replace(".", "p")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def relative_name(value):
    path = PurePosixPath(str(value))
    if not str(value) or path.is_absolute() or ".." in path.parts or path.name in ("", "."):
        raise ValueError(f"relative_path must stay inside its video root: {value!r}")
    return str(path)


def load_manifest(path, video_root=None):
    """Accept JSON objects, JSON strings, or one unquoted video path per line."""
    rows, seen = [], {}
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            value = json.loads(line) if line.startswith(("{", '"')) else line
            row = {"path": value} if isinstance(value, str) else dict(value)
            source = Path(row["path"]).expanduser()
            if not source.is_absolute():
                source = (video_root or path.parent) / source
            source = source.resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            rel = row.get("relative_path")
            if rel is None:
                rel = str(source.relative_to(video_root)) if video_root else source.name
            rel = relative_name(rel)
            # Different original extensions can map to the same preprocessed MP4.
            output_rel = str(PurePosixPath(rel).with_suffix(".mp4"))
            if output_rel in seen:
                if seen[output_rel] == (str(source), rel):
                    continue
                raise ValueError(f"Multiple inputs map to {output_rel!r}")
            seen[output_rel] = (str(source), rel)
            duration = row.get("duration_seconds", row.get("duration"))
            if duration is not None:
                duration = float(duration)
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("duration must be finite and positive")
            rows.append({"path": str(source), "relative_path": rel,
                         "duration_seconds": duration})
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError("The input manifest contains no videos")
    return rows


def probe_duration(path, timeout):
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=duration,nb_frames,avg_frame_rate:format=duration", "-of", "json", path,
    ], capture_output=True, text=True, timeout=timeout)
    if proc.returncode:
        raise ValueError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream: {path}")
    stream = streams[0]
    for value in (stream.get("duration"), info.get("format", {}).get("duration")):
        try:
            seconds = float(value)
            if math.isfinite(seconds) and seconds > 0:
                return seconds
        except (ValueError, TypeError):
            pass
    try:
        numerator, denominator = stream["avg_frame_rate"].split("/")
        seconds = int(stream["nb_frames"]) / (float(numerator) / float(denominator))
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    raise ValueError(f"Could not determine a positive video duration: {path}")


def fill_durations(rows, workers, timeout):
    missing = [row for row in rows if row["duration_seconds"] is None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound queued futures as well as active ffprobe processes on large manifests.
        for start in range(0, len(missing), workers * 4):
            batch = missing[start:start + workers * 4]
            for row, seconds in zip(batch, pool.map(lambda row: probe_duration(row["path"], timeout), batch)):
                row["duration_seconds"] = seconds
            if (start // (workers * 4)) % 40 == 0 or start + len(batch) == len(missing):
                print(json.dumps({"probed": start + len(batch), "total_to_probe": len(missing)}), flush=True)


def partition(rows, count, fps):
    """Largest-processing-time-first scheduling, with deterministic tie breaking."""
    groups = [[] for _ in range(count)]
    heap = [(0, index) for index in range(count)]
    heapq.heapify(heap)
    ranked = sorted(rows, key=lambda row: (-math.ceil(row["duration_seconds"] * fps), row["relative_path"]))
    for row in ranked:
        load, index = heapq.heappop(heap)
        groups[index].append(row)
        heapq.heappush(heap, (load + math.ceil(row["duration_seconds"] * fps), index))
    return groups


def create_jobs(rows, root, nodes, lanes, fps_values):
    plans = []
    # Each FPS is scheduled separately, first across nodes and then local lanes.
    for fps in fps_values:
        node_groups = partition(rows, nodes, fps)
        node_plans = []
        for node_rank, node_rows in enumerate(node_groups):
            lane_plans = []
            for lane_id, lane_rows in enumerate(partition(node_rows, lanes, fps)):
                shard_id = node_rank * lanes + lane_id
                relative_list = f"fps_{fps_tag(fps)}/node_{node_rank:03d}/lane_{lane_id:02d}.jsonl"
                file = root / relative_list
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lane_rows))
                lane_plans.append({
                    "lane_id": lane_id, "shard_name": f"shard_{shard_id:06d}",
                    "input_list": relative_list, "videos": len(lane_rows),
                    "duration_seconds": sum(row["duration_seconds"] for row in lane_rows),
                    "estimated_frames": sum(math.ceil(row["duration_seconds"] * fps) for row in lane_rows),
                })
            node_plans.append({"node_rank": node_rank, "lanes": lane_plans})
        plans.append({"fps": fps, "tag": fps_tag(fps), "nodes": node_plans})
    plan = {"schema_version": 1, "node_count": nodes, "lanes_per_node": lanes,
            "video_count": len(rows), "fps_plans": plans,
            "scheduling": "per_fps_lpt_nodes_then_lanes"}
    (root / "jobs.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL manifest or one video path per line")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for generated jobs")
    parser.add_argument("--video-root", type=Path, help="Resolve relative paths and derive relative_path values")
    parser.add_argument("--nodes", type=positive_int, default=1)
    parser.add_argument("--lanes", type=positive_int, default=16)
    parser.add_argument("--fps", type=float, nargs="+", default=[2.0])
    parser.add_argument("--probe-workers", type=positive_int, default=64)
    parser.add_argument("--probe-timeout", type=positive_int, default=60)
    args = parser.parse_args()
    if any(not math.isfinite(fps) or fps <= 0 for fps in args.fps):
        parser.error("FPS values must be finite and positive")
    if len({fps_tag(fps) for fps in args.fps}) != len(args.fps):
        parser.error("FPS values must be distinct")
    root = args.output_dir.expanduser().resolve()
    if root.exists():
        parser.error(f"Job directory already exists: {root}")
    video_root = args.video_root.expanduser().resolve() if args.video_root else None
    rows = load_manifest(args.input.expanduser().resolve(), video_root)
    print(f"Videos: {len(rows)}; probing {sum(row['duration_seconds'] is None for row in rows)} durations", flush=True)
    fill_durations(rows, args.probe_workers, args.probe_timeout)
    root.mkdir(parents=True, exist_ok=False)
    plan = create_jobs(rows, root, args.nodes, args.lanes, args.fps)
    print(json.dumps({"jobs": str(root / "jobs.json"), "videos": plan["video_count"],
                      "nodes": args.nodes, "lanes_per_node": args.lanes, "fps": args.fps}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
