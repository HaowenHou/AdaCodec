#!/usr/bin/env python3
"""Send a growing conversation of video frames and print one JSON reply per turn."""
import argparse
import base64
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--question", default="Describe important changes as new frames arrive.")
    parser.add_argument("--system", default="You are a helpful real-time video assistant.")
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--chunk-frames", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    if args.fps <= 0 or args.chunk_frames <= 0:
        parser.error("fps and chunk-frames must be positive")
    paths = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("No JPEG/PNG frames found")
    host = urllib.parse.urlparse(args.base_url).hostname
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if host in ("localhost", "127.0.0.1", "::1") else urllib.request.build_opener()
    session, messages = None, []
    for i, path in enumerate(paths):
        if i % args.chunk_frames == 0:
            if session:
                opener.open(urllib.request.Request(args.base_url + "/v1/sessions/" + session, method="DELETE"), timeout=60).close()
            session = uuid.uuid4().hex
            messages = [{"role": "system", "content": args.system}]
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        url = f"data:{media};base64," + base64.b64encode(path.read_bytes()).decode()
        text = f"<{i / args.fps:.1f} seconds>"
        if i % args.chunk_frames == 0:
            text = args.question + "\n" + text
        messages.append({"role": "user", "content": [{"type": "text", "text": text},
                           {"type": "image_url", "image_url": {"url": url}}]})
        payload = {"model": "adacodec-streaming", "messages": messages, "stream": False,
                   "session_id": session, "fps": args.fps, "max_tokens": args.max_tokens,
                   "skip_special_tokens": False}
        request = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=300) as response:
            result = json.load(response)
        answer = result["choices"][0]["message"]["content"]
        messages.append({"role": "assistant", "content": answer})
        print(json.dumps({"frame": path.name, "reply": answer, "gop": result["gop"]}, ensure_ascii=False), flush=True)
        if args.realtime:
            time.sleep(1 / args.fps)


if __name__ == "__main__":
    main()
