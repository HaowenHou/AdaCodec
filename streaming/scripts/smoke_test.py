#!/usr/bin/env python3
"""HTTP execution smoke test against an already running real GPU service."""
import argparse
import base64
import json
from pathlib import Path
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("limit must be positive")
    files = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:args.limit]
    if not files:
        parser.error("No image frames found")
    session, parts = uuid.uuid4().hex, [{"type": "text", "text": "Describe what happens in the video."}]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i, path in enumerate(files):
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()}})
        body = {"session_id": session, "stream": False, "max_tokens": 32,
                "messages": [{"role": "user", "content": parts}]}
        request = urllib.request.Request(args.base_url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with opener.open(request, timeout=300) as response:
            result = json.load(response)
        assert result["gop"]["n_frames"] == i + 1
        assert result["gop"]["new_frames"] == 1
        assert isinstance(result["choices"][0]["message"]["content"], str)
        print(json.dumps({"frame": i + 1, "gop": result["gop"]}), flush=True)
    print("GPU_SERVICE_EXECUTION_SMOKE_PASSED")


if __name__ == "__main__":
    main()
