#!/usr/bin/env python3
"""Run one node's prepared video jobs with up to 16 lanes and 8 ME workers/lane."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = set()
ACTIVE_LOCK = threading.RLock()
STOP = threading.Event()


def stop_workers(signum, frame):
    STOP.set()
    with ACTIVE_LOCK:
        for proc in list(ACTIVE):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    raise KeyboardInterrupt


def execute_lane(command, stdout, stderr, workers):
    if STOP.is_set():
        return 130
    env = {**os.environ, "OMP_NUM_THREADS": str(workers), "OMP_THREAD_LIMIT": str(workers)}
    with stdout.open("w") as out, stderr.open("w") as err:
        proc = subprocess.Popen(command, stdout=out, stderr=err, env=env, start_new_session=True)
        with ACTIVE_LOCK:
            ACTIVE.add(proc)
            if STOP.is_set():
                os.killpg(proc.pid, signal.SIGTERM)
        try:
            return proc.wait()
        finally:
            with ACTIVE_LOCK:
                ACTIVE.discard(proc)


def run_plan(plan, job_root, args):
    node = plan["nodes"][args.node_rank]
    output = args.output_root / f"fps_{plan['tag']}"
    logs = output / "logs" / f"node_{args.node_rank:03d}"
    commands = []
    for lane in node["lanes"]:
        if not lane["videos"]:
            continue
        list_path = job_root / lane["input_list"]
        if not list_path.is_file():
            raise FileNotFoundError(list_path)
        prefix = logs / f"lane_{lane['lane_id']:02d}"
        command = [str(args.binary), "--input-list", str(list_path),
                   "--workers-list", str(args.workers_per_lane), "--parallelism", "frame",
                   "--run-preprocess", "--preprocess-mode", "file",
                   "--preprocess-output-dir", str(output / "preprocessed" / lane["shard_name"]),
                   "--fps", str(plan["fps"]), "--width", str(args.width), "--height", str(args.height),
                   "--output-dir", str(output / "gop" / lane["shard_name"]),
                   "--video-id-mode", "relpath_hash", "--save-mode", "stream", "--stream-chunk-frames", "2048",
                   "--block-size", str(args.block_size), "--me-range", str(args.me_range),
                   "--pcost-threshold", str(args.pcost_threshold), "--min-p", str(args.min_p), "--max-p", str(args.max_p),
                   "--jpeg-quality", str(args.jpeg_quality), "--residual-jpeg-quality", str(args.residual_jpeg_quality),
                   "--bad-video-list", str(prefix.with_suffix(".bad.jsonl"))]
        if args.ffmpeg_threads is not None:
            command += ["--ffmpeg-threads", str(args.ffmpeg_threads)]
        if args.continue_on_error:
            command += ["--continue-on-error"]
        commands.append((lane, command, prefix))
    if args.dry_run:
        for _, command, _ in commands:
            print(shlex.join(command))
        return 0
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        raise FileNotFoundError(f"Build the C++ binary first: {args.binary}")
    logs.mkdir(parents=True, exist_ok=False)
    (logs / "commands.json").write_text(json.dumps([command for _, command, _ in commands], indent=2) + "\n")
    results = []
    with ThreadPoolExecutor(max_workers=len(node["lanes"])) as pool:
        futures = {pool.submit(execute_lane, command, prefix.with_suffix(".stdout.jsonl"),
                               prefix.with_suffix(".stderr.log"), args.workers_per_lane): (lane, prefix)
                   for lane, command, prefix in commands}
        for future in as_completed(futures):
            lane, prefix = futures[future]
            try:
                code = future.result()
                error = None
            except OSError as exc:
                code, error = 1, str(exc)
            bad = prefix.with_suffix(".bad.jsonl")
            skipped = sum(bool(line.strip()) for line in bad.read_text().splitlines()) if bad.is_file() else 0
            result = {"lane_id": lane["lane_id"], "shard_name": lane["shard_name"],
                      "exit_code": code, "skipped_videos": skipped, "input_videos": lane["videos"]}
            if error:
                result["error"] = error
            results.append(result)
            print(json.dumps({"fps": plan["fps"], **result}), flush=True)
    failed = any(row["exit_code"] for row in results)
    skipped = sum(row["skipped_videos"] for row in results)
    summary = {"fps": plan["fps"], "node_rank": args.node_rank,
               "status": "failed" if failed else "partial" if skipped else "complete",
               "lanes_per_node": len(node["lanes"]), "workers_per_lane": args.workers_per_lane,
               "preprocess_mode": "file", "save_mode": "stream", "stream_chunk_frames": 2048,
               "lanes": sorted(results, key=lambda row: row["lane_id"])}
    (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 1 if failed else 2 if skipped else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True, help="jobs.json generated by prepare_jobs.py")
    parser.add_argument("--output-root", type=Path, required=True, help="Common output root across all nodes")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--fps", type=float, nargs="+", help="Optionally select prepared FPS levels")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/adacodec_preprocess")
    parser.add_argument("--workers-per-lane", type=int, default=8)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--me-range", type=int, default=32)
    parser.add_argument("--pcost-threshold", type=float, default=31566629.0)
    parser.add_argument("--min-p", type=int, default=0)
    parser.add_argument("--max-p", type=int, default=16)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--residual-jpeg-quality", type=int, default=85)
    parser.add_argument("--ffmpeg-threads", type=int, default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers_per_lane <= 0 or args.block_size <= 0 or args.me_range < 0:
        parser.error("Worker count and block size must be positive; ME range must be nonnegative")
    if args.width <= 0 or args.height <= 0 or args.width % 2 or args.height % 2:
        parser.error("Width and height must be positive and even for yuv420p MP4 output")
    if args.min_p < 0 or args.max_p < args.min_p:
        parser.error("Require 0 <= min-p <= max-p")
    if not math.isfinite(args.pcost_threshold) or args.pcost_threshold < 0:
        parser.error("PCost threshold must be finite and nonnegative")
    if not all(1 <= value <= 100 for value in (args.jpeg_quality, args.residual_jpeg_quality)):
        parser.error("JPEG qualities must be in [1, 100]")
    if args.ffmpeg_threads is not None and args.ffmpeg_threads <= 0:
        parser.error("--ffmpeg-threads must be positive when specified")
    args.jobs = args.jobs.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.binary = args.binary.expanduser().resolve()
    config = json.loads(args.jobs.read_text())
    if config.get("schema_version") != 1:
        parser.error("Unsupported jobs.json schema")
    if not 0 <= args.node_rank < config["node_count"]:
        parser.error("node-rank is outside the prepared node range")
    plans = config["fps_plans"]
    if args.fps is not None:
        available = {plan["fps"] for plan in plans}
        if not args.fps or not set(args.fps) <= available:
            parser.error("Requested FPS levels are not present in jobs.json")
        plans = [plan for plan in plans if plan["fps"] in args.fps]
    return max(run_plan(plan, args.jobs.parent, args) for plan in plans)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, stop_workers)
    signal.signal(signal.SIGTERM, stop_workers)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; active C++/FFmpeg worker groups were terminated", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
