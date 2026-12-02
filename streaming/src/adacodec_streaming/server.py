"""A serial, single-GPU incremental-video service using the OpenAI chat JSON shape."""
import asyncio
import base64
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import math
import re
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request

from .backend import VllmBackend
from .motion import MotionEstimator
from .pipeline import GopRequestBuilder

logger = logging.getLogger(__name__)


@dataclass
class Settings:
    model: str
    served_model_name: str = "adacodec-streaming"
    cache_patch: str = "on"
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.55
    mm_cache_gb: float = 1.0
    enforce_eager: bool = False
    max_sessions: int = 8
    max_frames: int = 128
    fps: float = 4.0
    residual_jpeg_quality: int = 0
    me_backend: str = "auto"
    me_device: str = "cpu"
    me_workers: int = 8
    me_cache_size: int = 32

    def __post_init__(self):
        if not self.model or self.cache_patch not in ("on", "off"):
            raise ValueError("A model and cache_patch=on/off are required")
        if self.max_sessions <= 0 or self.max_frames <= 0 or self.max_model_len <= 0:
            raise ValueError("Session/frame/context limits must be positive")
        if not 0 < self.gpu_memory_utilization <= 1 or not math.isfinite(self.mm_cache_gb) or self.mm_cache_gb < 0:
            raise ValueError("Invalid GPU utilization or multimodal cache size")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")
        if not 0 <= self.residual_jpeg_quality <= 100:
            raise ValueError("Residual JPEG quality must be in [0,100]")


def decode_image(url, size):
    if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
        raise ValueError("Images must be base64 data:image/...;base64,... URLs")
    try:
        payload = base64.b64decode(url.split(",", 1)[1], validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("Invalid base64 image") from exc
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image payload cannot be decoded")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image)


def validate_messages(messages, max_frames):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    count = 0
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("Supported roles are system, user, assistant")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise ValueError("Message content must be text or text/image_url parts")
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("Invalid content part")
            if part.get("type") == "image_url":
                image = part.get("image_url")
                if message["role"] != "user" or not isinstance(image, dict) or not isinstance(image.get("url"), str):
                    raise ValueError("image_url requires a user message and an image_url.url string")
                count += 1
            elif part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise ValueError("Only text and image_url content parts are supported")
    if count == 0 or count > max_frames:
        raise ValueError(f"A request must contain 1 through {max_frames} cumulative frames")
    return count


def sampling_parameters(body):
    values = {"max_tokens": 256, "temperature": 0.0, "top_p": 1.0, "top_k": 20,
              "presence_penalty": 0.0, "repetition_penalty": 1.0, "skip_special_tokens": False}
    extra = body.get("extra_body") or {}
    if not isinstance(extra, dict):
        raise ValueError("extra_body must be an object")
    values.update({k: extra[k] for k in values.keys() & extra.keys()})
    values.update({k: body[k] for k in values.keys() & body.keys()})
    for key in ("max_tokens", "top_k"):
        if not isinstance(values[key], int) or isinstance(values[key], bool):
            raise ValueError(f"{key} must be an integer")
    for key in ("temperature", "top_p", "presence_penalty", "repetition_penalty"):
        if not isinstance(values[key], (int, float)) or not math.isfinite(values[key]):
            raise ValueError(f"{key} must be finite")
    if not 1 <= values["max_tokens"] <= 4096 or not 0 <= values["temperature"] <= 2:
        raise ValueError("max_tokens must be in [1,4096] and temperature in [0,2]")
    if not 0 < values["top_p"] <= 1 or values["repetition_penalty"] <= 0 or values["top_k"] < -1:
        raise ValueError("Invalid top_p, repetition_penalty, or top_k")
    if not isinstance(values["skip_special_tokens"], bool):
        raise ValueError("skip_special_tokens must be boolean")
    return values


def create_app(settings, *, backend_factory=VllmBackend, estimator_factory=None):
    """Construct an app; engine/model loading occurs once during lifespan startup."""
    @asynccontextmanager
    async def lifespan(app):
        estimator = estimator_factory() if estimator_factory else MotionEstimator(
            settings.me_backend, settings.me_device, settings.me_workers, settings.me_cache_size)
        backend = backend_factory(settings)
        app.state.backend, app.state.estimator = backend, estimator
        app.state.sessions, app.state.lock = OrderedDict(), asyncio.Lock()
        logger.info("Ready: ME=%s cache_patch=%s versions=%s", getattr(estimator, "backend", "custom"),
                    getattr(backend, "cache_patch_status", "test"), getattr(backend, "versions", {}))
        try:
            yield
        finally:
            backend.close()

    app = FastAPI(title="AdaCodec streaming video", lifespan=lifespan)

    @app.get("/healthz")
    def health():
        return {"status": "ready", "model": settings.served_model_name,
                "sessions": len(app.state.sessions),
                "cache_patch": getattr(app.state.backend, "cache_patch_status", "test")}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": settings.served_model_name, "object": "model"}]}

    @app.delete("/v1/sessions/{session_id}")
    async def delete_session(session_id):
        async with app.state.lock:
            removed = app.state.sessions.pop(session_id, None) is not None
        return {"session_id": session_id, "removed": removed}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Request body must be an object")
            if body.get("stream", False):
                raise ValueError("SSE token streaming is not implemented; use stream=false for cumulative video turns")
            extra = body.get("extra_body") or {}
            if not isinstance(extra, dict):
                raise ValueError("extra_body must be an object")
            session = request.headers.get("x-streaming-session") or body.get("session_id") or extra.get("session_id")
            if not isinstance(session, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", session):
                raise ValueError("Provide x-streaming-session or session_id (1-128 letters/digits/_.:-)")
            messages = body.get("messages")
            validate_messages(messages, settings.max_frames)
            sampling = sampling_parameters(body)
            fps = float(body.get("fps", extra.get("fps", settings.fps)))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("fps must be finite and positive")
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc

        def infer():
            sessions = app.state.sessions
            old = sessions.get(session, {})
            work = {key: list(value) if isinstance(value, list) else value for key, value in old.items()}
            backend, estimator = app.state.backend, app.state.estimator
            info = backend.info
            builder = GopRequestBuilder(
                backend.tokenizer, session_id=session, fps=fps, max_p=info.max_p,
                latent_grid=info.latent_grid, residual_jpeg_q=settings.residual_jpeg_quality)
            start = time.perf_counter()
            gop = builder.build_incremental(messages, estimate_fn=estimator,
                    load_image_fn=lambda url: decode_image(url, info.image_size), state=work)
            build_ms = (time.perf_counter() - start) * 1000
            estimate = len(gop.prompt_token_ids) + gop.n_i * (info.image_tokens - 1) + gop.n_p * (info.p_tokens - 1)
            if estimate + sampling["max_tokens"] > settings.max_model_len:
                raise ValueError("Estimated prompt and output exceed max_model_len; use a shorter chunk")
            start = time.perf_counter()
            completion = backend.generate(gop, sampling)
            generate_ms = (time.perf_counter() - start) * 1000
            sessions[session] = work
            sessions.move_to_end(session)
            while len(sessions) > settings.max_sessions:
                sessions.popitem(last=False)
            stats = {"n_frames": gop.n_i + gop.n_p, "n_i": gop.n_i, "n_p": gop.n_p,
                     "plan": "".join(p.kind for p in gop.plans),
                     "build_ms": round(build_ms, 2), "generate_ms": round(generate_ms, 2),
                     "new_frames": int((gop.timing or {}).get("n_new", 0)),
                     "cached_tokens": completion.cached_tokens}
            return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
                    "model": settings.served_model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": completion.text},
                                 "finish_reason": completion.finish_reason}],
                    "usage": {"prompt_tokens": completion.prompt_tokens,
                              "completion_tokens": completion.completion_tokens,
                              "total_tokens": completion.prompt_tokens + completion.completion_tokens},
                    "gop": stats}

        async with app.state.lock:
            try:
                return await asyncio.to_thread(infer)
            except (ValueError, KeyError) as exc:
                raise HTTPException(400, str(exc)) from exc
            except Exception as exc:
                logger.exception("Video inference failed")
                raise HTTPException(500, "Inference failed; see the server log") from exc

    return app
