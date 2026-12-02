import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ADACODEC_PREPROCESS_BIN", ROOT / "build/adacodec_preprocess"))


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


prepare = module("prepare_jobs")
validator = module("validate_outputs")


def run(command, success=True, timeout=120, **kwargs):
    proc = subprocess.run([str(value) for value in command], capture_output=True, text=True, timeout=timeout, **kwargs)
    if success and proc.returncode:
        raise AssertionError(f"Command failed: {command}\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}")
    return proc


class PreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BIN.is_file():
            raise RuntimeError("Build the C++ binary with make before running tests")
        cls.temp = tempfile.TemporaryDirectory(prefix="adacodec-preprocess-tests-")
        cls.root = Path(cls.temp.name)
        cls.video = cls.root / "video with spaces.mp4"
        run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=8",
             "-t", "3", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", cls.video])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(dir=self.root))

    def test_help_and_argument_checks(self):
        self.assertIn("2048", run([BIN, "--help"]).stdout)
        self.assertEqual(run([BIN, "--version"]).stdout.strip(), "adacodec_preprocess 0.1.0")
        failed = run([BIN, "--video", self.video, "--block-size", "0"], success=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Block size must be positive", failed.stderr)

    def test_cpp_rejects_parent_relative_path(self):
        manifest = self.work / "unsafe.jsonl"
        manifest.write_text(json.dumps({"path": str(self.video), "relative_path": "../outside.mp4"}) + "\n")
        proc = run([BIN, "--input-list", manifest, "--output-dir", self.work / "gop"], success=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("relative_path must not contain", proc.stderr)
        self.assertFalse((self.work / "gop").exists())

    def test_per_fps_balancing_and_unique_video_coverage(self):
        rows = [{"path": str(self.video), "relative_path": f"clip_{i:03d}.mp4",
                 "duration_seconds": (i + 1) * 1.37} for i in range(128)]
        plan = prepare.create_jobs(rows, self.work, nodes=2, lanes=16, fps_values=[2.0, 4.0, 8.0])
        for level in plan["fps_plans"]:
            seen, node_loads = [], []
            for node in level["nodes"]:
                lane_loads = []
                for lane in node["lanes"]:
                    entries = [json.loads(line) for line in (self.work / lane["input_list"]).read_text().splitlines()]
                    seen += [entry["relative_path"] for entry in entries]
                    cost = sum(math.ceil(entry["duration_seconds"] * level["fps"]) for entry in entries)
                    self.assertEqual(cost, lane["estimated_frames"])
                    lane_loads.append(cost)
                node_loads.append(sum(lane_loads))
                self.assertLessEqual(max(lane_loads) - min(lane_loads), max(math.ceil(row["duration_seconds"] * level["fps"]) for row in rows))
            self.assertEqual(sorted(seen), sorted(row["relative_path"] for row in rows))
            self.assertEqual(sum(node_loads), sum(math.ceil(row["duration_seconds"] * level["fps"]) for row in rows))
            self.assertLessEqual(max(node_loads) - min(node_loads), max(math.ceil(row["duration_seconds"] * level["fps"]) for row in rows))

    def test_manifest_guards_and_duration_probe(self):
        seconds = prepare.probe_duration(str(self.video), timeout=20)
        self.assertAlmostEqual(seconds, 3.0, places=2)
        manifest = self.work / "input.jsonl"
        manifest.write_text(json.dumps({"path": str(self.video), "relative_path": "../invalid.mp4"}) + "\n")
        with self.assertRaises(ValueError):
            prepare.load_manifest(manifest)
        other = self.work / "other.mp4"
        other.touch()
        manifest.write_text("\n".join(json.dumps({"path": str(path), "relative_path": rel}) for path, rel in
                                      ((self.video, "a.mov"), (other, "a.mp4"))) + "\n")
        with self.assertRaisesRegex(ValueError, "Multiple inputs map"):
            prepare.load_manifest(manifest)

    def test_raw_file_pipeline_and_overwrite_protection(self):
        gop, video = self.work / "gop", self.work / "preprocessed"
        command = [BIN, "--video", self.video, "--run-preprocess", "--preprocess-mode", "file",
                   "--fps", "2", "--width", "512", "--height", "512",
                   "--preprocess-output-dir", video, "--output-dir", gop, "--ffmpeg-threads", "1"]
        run(command)
        count = validator.validate_dataset(gop, decode_jpegs=True, check_videos=True)
        self.assertEqual(count["videos"], 1)
        self.assertGreater(count["p_frames"], 0)
        tar = next(gop.glob("*.tar"))
        before = hashlib.sha256(tar.read_bytes()).hexdigest()
        self.assertNotEqual(run(command, success=False).returncode, 0)
        self.assertEqual(hashlib.sha256(tar.read_bytes()).hexdigest(), before)

    def test_streaming_chunk_boundary_and_corrupt_offset_detection(self):
        source = self.work / "long.mp4"
        run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=16x16:rate=8",
             "-frames:v", "2057", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", source])
        gop = self.work / "gop"
        run([BIN, "--video", source, "--output-dir", gop, "--save-mode", "stream", "--stream-chunk-frames", "2048"])
        count = validator.validate_dataset(gop, decode_jpegs=True)
        video = json.loads((gop / "dataset_index.json").read_text())["videos"][0]
        self.assertEqual(video["frame_count"], 2057)
        self.assertEqual(count["gops"] + count["p_frames"], 2057)
        index = gop / video["index_file"]
        rows = [json.loads(line) for line in index.read_text().splitlines()]
        rows[1]["i_frame_offset"] += 1
        index.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "Wrong data offset"):
            validator.validate_dataset(gop)

    def test_node_runner_multi_fps_defaults_and_shared_shard_layout(self):
        manifest = self.work / "input.jsonl"
        manifest.write_text(json.dumps({"path": str(self.video), "relative_path": "nested/clip.mp4", "duration_seconds": 3.0}) + "\n")
        jobs, output = self.work / "jobs", self.work / "output"
        run([sys.executable, ROOT / "scripts/prepare_jobs.py", "--input", manifest,
             "--output-dir", jobs, "--fps", "2", "4"])
        command = [sys.executable, ROOT / "scripts/run_node.py", "--jobs", jobs / "jobs.json",
                   "--output-root", output, "--binary", BIN, "--ffmpeg-threads", "1"]
        dry = run(command + ["--dry-run"])
        self.assertFalse(output.exists())
        self.assertIn("--workers-list 8", dry.stdout)
        self.assertIn("--stream-chunk-frames 2048", dry.stdout)
        run(command)
        for tag, frames in (("2", 6), ("4", 12)):
            summary = json.loads((output / f"fps_{tag}/logs/node_000/summary.json").read_text())
            self.assertEqual((summary["lanes_per_node"], summary["workers_per_lane"]), (16, 8))
            self.assertEqual(summary["status"], "complete")
            shard = output / f"fps_{tag}/gop/shard_000000"
            info = json.loads((shard / "dataset_index.json").read_text())["videos"][0]
            self.assertEqual(info["frame_count"], frames)
            self.assertEqual(info["relative_path"], "nested/clip.mp4")
            validator.validate_dataset(shard, decode_jpegs=True, check_videos=True,
                                       video_root=output / f"fps_{tag}/preprocessed")

    def test_node_reports_skipped_bad_videos(self):
        bad = self.work / "bad.mp4"
        bad.write_text("not a video")
        manifest = self.work / "input.jsonl"
        manifest.write_text(json.dumps({"path": str(bad), "duration_seconds": 1.0}) + "\n")
        jobs = self.work / "jobs"
        run([sys.executable, ROOT / "scripts/prepare_jobs.py", "--input", manifest, "--output-dir", jobs])
        out = self.work / "output"
        proc = run([sys.executable, ROOT / "scripts/run_node.py", "--jobs", jobs / "jobs.json",
                    "--output-root", out, "--binary", BIN, "--continue-on-error"], success=False)
        self.assertEqual(proc.returncode, 2)
        summary = json.loads((out / "fps_2/logs/node_000/summary.json").read_text())
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(sum(lane["skipped_videos"] for lane in summary["lanes"]), 1)


if __name__ == "__main__":
    unittest.main()
