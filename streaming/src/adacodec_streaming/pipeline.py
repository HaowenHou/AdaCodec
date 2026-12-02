"""Online GOP pipeline for streaming interaction (M1d-2a).

Turns a list of raw RGB frames + a question into a vLLM TokensPrompt for the GOP
model:
  - causal I/P decision (per-frame, ME vs the immediately-previous frame),
  - I-frame  -> standard image item (full ViT; image placeholder auto-expands),
  - P-frame  -> custom 5-channel residual+MV video item (self.adacodec_vlm path, 16 tok),
  - per-frame timestamp text + interleaved placeholders in frame order,
  - frame structure spliced into the real chat template (sentinel replace).

Motion estimation is delegated to `estimate_fn(prev_u8, cur_u8) ->
{"inter_cost": float, "residual": f32[3,H,W], "mv": f32[2,H,W]}` (the C++
adacodec_gop_me module in production), so the I/P logic is unit-testable with a stub.

The residual encoder output stays in-process/on-GPU inside vLLM (qwen3_vl patch);
this module only prepares the request.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np
import torch

# GOP params — MUST match the training encoder.
PCOST_THRESHOLD = 31566629.0
MIN_P = 0
MAX_P = 16

_SENTINEL = "⟨ADACODECFRAMES⟩"  # unlikely-to-merge marker for chat-template splice


@dataclass
class FramePlan:
    idx: int
    kind: str            # "I" or "P"
    p_pos: int           # 0-based position among P-frames of the current GOP (0 for I)
    inter_cost: float


def decide_ip(inter_costs, *, pcost_threshold=PCOST_THRESHOLD, min_p=MIN_P, max_p=MAX_P):
    """Causal streaming I/P decision == batch select_iframes + enforce_min_max (min_p=0).
    inter_costs[i] = ME cost of frame i vs i-1; inter_costs[0] ignored (frame 0 = I)."""
    plans: list[FramePlan] = []
    p_count = 0  # P-frames already in the current open GOP
    for i, cost in enumerate(inter_costs):
        if i == 0:
            plans.append(FramePlan(0, "I", 0, 0.0))
            p_count = 0
            continue
        cost = float(cost)
        scenecut = cost > pcost_threshold and p_count >= min_p
        cap = p_count >= max_p
        if scenecut or cap:
            plans.append(FramePlan(i, "I", 0, cost))
            p_count = 0
        else:
            plans.append(FramePlan(i, "P", p_count, cost))  # p_pos = 0-based P index
            p_count += 1
    return plans


@dataclass
class GopRequest:
    prompt_token_ids: list[int]
    multi_modal_data: dict
    multi_modal_uuids: dict
    plans: list[FramePlan]
    n_i: int
    n_p: int
    timing: dict = None


class GopRequestBuilder:
    def __init__(self, tokenizer, *, session_id="sess", fps=2.0,
                 pcost_threshold=PCOST_THRESHOLD, max_p=MAX_P, min_p=MIN_P,
                 add_timestamps=True, residual_jpeg_q=0, latent_grid=8):
        self.tok = tokenizer
        self.session_id = session_id
        self.fps = float(fps)
        self.latent_grid = int(latent_grid)
        self.pcost_threshold = pcost_threshold
        self.max_p = max_p
        self.min_p = min_p
        self.add_timestamps = add_timestamps
        # >0: round-trip the residual through JPEG (match the offline training
        # codec which stored residuals as JPEG qN); 0: skip (online default, faster).
        self.residual_jpeg_q = int(residual_jpeg_q)
        self.vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")

    @staticmethod
    def _frame_hash(arr: np.ndarray) -> str:
        array = np.ascontiguousarray(arr)
        digest = hashlib.blake2s(digest_size=16)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
        return digest.hexdigest()

    @staticmethod
    def _jpeg_roundtrip(res_chw: np.ndarray, q: int) -> np.ndarray:
        """Round-trip a residual [3,H,W] in [-1,1] through JPEG qN, matching the
        offline training residual codec (residual -> uint8 -> JPEG -> decode)."""
        import cv2
        u8 = np.clip(np.round((res_chw + 1.0) * 0.5 * 255.0), 0, 255).astype(np.uint8)
        hwc = np.ascontiguousarray(np.transpose(u8, (1, 2, 0)))  # [H,W,3] RGB
        ok, buf = cv2.imencode(".jpg", hwc, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR, but symmetric for a roundtrip diff test
        dec = np.transpose(dec, (2, 0, 1)).astype(np.float32)
        return dec * 2.0 / 255.0 - 1.0

    def _frame_structure(self, frames_u8, plans, est_cache):
        """Build the interleaved frame placeholder token ids + mm items + uuids."""
        ids: list[int] = []
        images, videos, image_uuids, video_uuids = [], [], [], []
        for p in plans:
            if self.add_timestamps:
                ids += self.tok.encode(f"<{p.idx / self.fps:.1f} seconds>",
                                       add_special_tokens=False)
            fhash = self._frame_hash(frames_u8[p.idx])
            if p.kind == "I":
                ids += [self.vision_start, self.image_pad, self.vision_end]
                images.append(np.ascontiguousarray(frames_u8[p.idx]))
                image_uuids.append(f"adacodec-gop:{self.session_id}:img:g{p.idx}:{fhash}")
            else:
                ids += [self.vision_start, self.video_pad, self.vision_end]
                est = est_cache[p.idx]
                res_np = np.asarray(est["residual"], dtype=np.float32)       # [3,H,W]
                if self.residual_jpeg_q > 0:
                    res_np = self._jpeg_roundtrip(res_np, self.residual_jpeg_q)
                res = torch.as_tensor(res_np, dtype=torch.float32)           # [3,H,W]
                mv = torch.as_tensor(est["mv"], dtype=torch.float32)         # [2,H,W]
                pix = torch.cat([res, mv], dim=0).unsqueeze(0)               # [1,5,H,W]
                videos.append({
                    "pixel_values_videos": pix,
                    "video_grid_thw": torch.tensor([[1, self.latent_grid, self.latent_grid]], dtype=torch.long),
                    "adacodec_residual": torch.tensor([1], dtype=torch.long),
                    "adacodec_time_indices": torch.tensor([p.p_pos], dtype=torch.long),
                })
                video_uuids.append(
                    f"adacodec-gop:{self.session_id}:vid:g{p.idx}:p{p.p_pos}:s{self.latent_grid}:{self._frame_hash(pix.numpy())}")
        mm_data, mm_uuids = {}, {}
        if images:
            mm_data["image"] = images
            mm_uuids["image"] = image_uuids
        if videos:
            mm_data["video"] = videos
            mm_uuids["video"] = tuple(video_uuids)
        return ids, mm_data, mm_uuids

    def _chat_wrap(self, frame_struct_ids, question, system):
        """Splice the frame structure into the model's real chat template.

        Split the rendered template STRING at the sentinel and re-encode the two
        halves (robust to BPE boundary merges, unlike searching token subseqs)."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": _SENTINEL + "\n" + question})
        text = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        if _SENTINEL not in text:
            raise RuntimeError("sentinel not found in chat-templated text")
        before, after = text.split(_SENTINEL, 1)
        return (self.tok.encode(before, add_special_tokens=False)
                + list(frame_struct_ids)
                + self.tok.encode(after, add_special_tokens=False))

    def _gop_frame_item(self, frame_u8, plan, est_cache, images, videos,
                        image_uuids, video_uuids):
        """Append one frame's mm item + uuid; return its placeholder token ids."""
        fhash = self._frame_hash(frame_u8)
        if plan.kind == "I":
            images.append(np.ascontiguousarray(frame_u8))
            image_uuids.append(f"adacodec-gop:{self.session_id}:img:g{plan.idx}:{fhash}")
            return [self.vision_start, self.image_pad, self.vision_end]
        est = est_cache[plan.idx]
        res_np = np.asarray(est["residual"], dtype=np.float32)
        if self.residual_jpeg_q > 0:
            res_np = self._jpeg_roundtrip(res_np, self.residual_jpeg_q)
        pix = torch.cat([torch.as_tensor(res_np, dtype=torch.float32),
                         torch.as_tensor(est["mv"], dtype=torch.float32)], dim=0).unsqueeze(0)
        videos.append({"pixel_values_videos": pix,
                       "video_grid_thw": torch.tensor([[1, self.latent_grid, self.latent_grid]], dtype=torch.long),
                       "adacodec_residual": torch.tensor([1], dtype=torch.long),
                       "adacodec_time_indices": torch.tensor([plan.p_pos], dtype=torch.long)})
        video_uuids.append(
            f"adacodec-gop:{self.session_id}:vid:g{plan.idx}:p{plan.p_pos}:s{self.latent_grid}:{self._frame_hash(pix.numpy())}")
        return [self.vision_start, self.video_pad, self.vision_end]

    def build_from_messages(self, messages, *, estimate_fn, load_image_fn,
                            force_all_i=False) -> GopRequest:
        """Drop-in for the adapter's multi-turn request: a conversation (system +
        interleaved user-frame / assistant turns) whose image_url parts are GOP-
        encoded IN PLACE, preserving roles/text/timestamps. Returns a GopRequest."""
        sent = "⟨ADACODECFRAME⟩"
        T = {}
        t = time.perf_counter()
        frames, templ_msgs = [], []
        for m in messages:
            role, c = m.get("role"), m.get("content")
            if isinstance(c, str):
                templ_msgs.append({"role": role, "content": c})
                continue
            buf = ""
            for part in (c or []):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    frames.append(load_image_fn(part["image_url"]["url"]))
                    buf += sent
                elif part.get("type") == "text":
                    buf += part.get("text", "")
            templ_msgs.append({"role": role, "content": buf})
        T["decode_ms"] = (time.perf_counter() - t) * 1000  # base64 JPEG decode (all frames)
        # GOP over the full frame sequence
        t = time.perf_counter()
        if force_all_i:
            est_cache = [None] * len(frames)
            plans = [FramePlan(i, "I", 0, 0.0) for i in range(len(frames))]
        else:
            inter = [0.0]
            est_cache = [None]
            for i in range(1, len(frames)):
                est = estimate_fn(frames[i - 1], frames[i])
                inter.append(float(est["inter_cost"]))
                est_cache.append(est)
            plans = decide_ip(inter, pcost_threshold=self.pcost_threshold,
                              min_p=self.min_p, max_p=self.max_p)
        T["me_ms"] = (time.perf_counter() - t) * 1000  # C++ ME (cached pairs skipped) + I/P
        t = time.perf_counter()
        text = self.tok.apply_chat_template(templ_msgs, add_generation_prompt=True,
                                            tokenize=False)
        chunks = text.split(sent)
        if len(chunks) != len(frames) + 1:
            raise RuntimeError(f"sentinel/frame mismatch {len(chunks)-1} vs {len(frames)}")
        T["template_ms"] = (time.perf_counter() - t) * 1000
        images, videos, image_uuids, video_uuids = [], [], [], []
        t_tok = t_mm = 0.0
        t = time.perf_counter(); prompt_ids = self.tok.encode(chunks[0], add_special_tokens=False)
        t_tok += time.perf_counter() - t
        for i, plan in enumerate(plans):
            t = time.perf_counter()
            ids = self._gop_frame_item(frames[plan.idx], plan, est_cache,
                                       images, videos, image_uuids, video_uuids)
            t_mm += time.perf_counter() - t
            t = time.perf_counter()
            prompt_ids += ids + self.tok.encode(chunks[i + 1], add_special_tokens=False)
            t_tok += time.perf_counter() - t
        T["tokenize_ms"] = t_tok * 1000   # re-tokenize whole conversation (O(N))
        T["mmbuild_ms"] = t_mm * 1000     # build all mm tensors (residual+MV / image, O(N))
        mm_data, mm_uuids = {}, {}
        if images:
            mm_data["image"] = images
            mm_uuids["image"] = image_uuids
        if videos:
            mm_data["video"] = videos
            mm_uuids["video"] = tuple(video_uuids)
        n_i = sum(1 for p in plans if p.kind == "I")
        return GopRequest(prompt_ids, mm_data, mm_uuids, plans, n_i,
                          len(plans) - n_i, timing=T)

    def _build_frame_item(self, frame_u8, plan, est):
        """Build ONE frame's cached item: (placeholder_ids, kind, mm_obj, uuid).
        Same tensors/uuids as _gop_frame_item, but returned (not list-appended) so the
        incremental builder can cache it across turns."""
        fhash = self._frame_hash(frame_u8)
        if plan.kind == "I":
            obj = np.ascontiguousarray(frame_u8)
            uuid_ = f"adacodec-gop:{self.session_id}:img:g{plan.idx}:{fhash}"
            return ([self.vision_start, self.image_pad, self.vision_end], "I", obj, uuid_)
        res_np = np.asarray(est["residual"], dtype=np.float32)
        if self.residual_jpeg_q > 0:
            res_np = self._jpeg_roundtrip(res_np, self.residual_jpeg_q)
        pix = torch.cat([torch.as_tensor(res_np, dtype=torch.float32),
                         torch.as_tensor(est["mv"], dtype=torch.float32)], dim=0).unsqueeze(0)
        obj = {"pixel_values_videos": pix,
               "video_grid_thw": torch.tensor([[1, self.latent_grid, self.latent_grid]], dtype=torch.long),
               "adacodec_residual": torch.tensor([1], dtype=torch.long),
               "adacodec_time_indices": torch.tensor([plan.p_pos], dtype=torch.long)}
        uuid_ = f"adacodec-gop:{self.session_id}:vid:g{plan.idx}:p{plan.p_pos}:s{self.latent_grid}:{self._frame_hash(pix.numpy())}"
        return ([self.vision_start, self.video_pad, self.vision_end], "P", obj, uuid_)

    def build_incremental(self, messages, *, estimate_fn, load_image_fn, state,
                          force_all_i=False) -> GopRequest:
        """Build with a temporary state and commit only after the entire turn succeeds."""
        work = {key: list(value) if isinstance(value, list) else value
                for key, value in state.items()}
        settings = (self.fps, self.pcost_threshold, self.max_p, self.min_p,
                    self.residual_jpeg_q, self.latent_grid, bool(force_all_i))
        if work.get("settings") != settings:
            work = {"hashes": [], "last_frame": None, "plans": [], "p_count": 0,
                    "items": [], "settings": settings}
        result = self._build_incremental(messages, estimate_fn=estimate_fn,
                                         load_image_fn=load_image_fn, state=work,
                                         force_all_i=force_all_i)
        work["settings"] = settings
        state.clear()
        state.update(work)
        return result

    def _build_incremental(self, messages, *, estimate_fn, load_image_fn, state,
                           force_all_i=False) -> GopRequest:
        """Append-only INCREMENTAL build: only frames beyond what `state` already holds
        are decoded / ME'd / I-P-decided / tensor-built. `state` (mutable dict) persists
        per session across turns: {hashes(src-id), last_frame, plans, p_count, items}.
        Produces a GopRequest IDENTICAL to build_from_messages (verified by parity test)
        but at O(new frames) instead of O(N). Resets on chunk rollover / divergence."""
        sent = "⟨ADACODECFRAME⟩"
        T = {}
        t = time.perf_counter()
        srcs, templ_msgs = [], []
        for m in messages:
            role, c = m.get("role"), m.get("content")
            if isinstance(c, str):
                templ_msgs.append({"role": role, "content": c})
                continue
            buf = ""
            for part in (c or []):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    srcs.append(part["image_url"]["url"])
                    buf += sent
                elif part.get("type") == "text":
                    buf += part.get("text", "")
            templ_msgs.append({"role": role, "content": buf})
        # frame identity from the SOURCE string (cheap; avoids decode + pixel hash)
        hashes = [hashlib.blake2s(s.encode("utf-8"), digest_size=8).hexdigest() for s in srcs]
        cached = state.get("hashes", [])
        seen = len(cached)
        reuse = len(srcs) >= seen and hashes[:seen] == cached
        if not reuse:                      # new session / chunk rollover / divergence -> reset
            state.clear()
            state.update(hashes=[], last_frame=None, plans=[], p_count=0, items=[])
            seen = 0
        T["identity_ms"] = (time.perf_counter() - t) * 1000
        # process ONLY new frames [seen:]; sub-time decode / C++ ME (wall + pure-cpp) / item-build
        prev = state["last_frame"]
        dec_s = mew_s = itb_s = mecpp_ms = 0.0
        for i in range(seen, len(srcs)):
            _t = time.perf_counter()
            cur = load_image_fn(srcs[i])
            dec_s += time.perf_counter() - _t
            if force_all_i or prev is None:
                plan = FramePlan(i, "I", 0, 0.0)
                est = None
                state["p_count"] = 0
            else:
                _t = time.perf_counter()
                est = estimate_fn(prev, cur)          # C++ ME (Python call->return wall)
                mew_s += time.perf_counter() - _t
                mecpp_ms += float(est.get("cpp_ms", 0.0))  # pure C++ compute (from the .so)
                cost = float(est["inter_cost"])
                scenecut = cost > self.pcost_threshold and state["p_count"] >= self.min_p
                cap = state["p_count"] >= self.max_p
                if scenecut or cap:
                    plan = FramePlan(i, "I", 0, cost)
                    state["p_count"] = 0
                else:
                    plan = FramePlan(i, "P", state["p_count"], cost)
                    state["p_count"] += 1
            _t = time.perf_counter()
            state["items"].append(self._build_frame_item(cur, plan, est))
            itb_s += time.perf_counter() - _t
            state["plans"].append(plan)
            state["hashes"].append(hashes[i])
            prev = cur
        state["last_frame"] = prev
        T["decode_ms"] = dec_s * 1000
        T["me_wall_ms"] = mew_s * 1000      # Python-call-to-return for the C++ ME calls
        T["me_cpp_ms"] = mecpp_ms           # pure C++ compute (already ms)
        T["itembuild_ms"] = itb_s * 1000    # residual+MV / image tensor construction
        T["new_frames_ms"] = (dec_s + mew_s + itb_s) * 1000
        T["n_new"] = len(srcs) - seen
        # assemble: template + interleave CACHED items, re-tokenize text chunks (cheap O(N))
        t = time.perf_counter()
        text = self.tok.apply_chat_template(templ_msgs, add_generation_prompt=True,
                                            tokenize=False)
        chunks = text.split(sent)
        if len(chunks) != len(srcs) + 1:
            raise RuntimeError(f"sentinel/frame mismatch {len(chunks)-1} vs {len(srcs)}")
        images, videos, image_uuids, video_uuids = [], [], [], []
        prompt_ids = self.tok.encode(chunks[0], add_special_tokens=False)
        for i, (ph, kind, obj, uuid_) in enumerate(state["items"]):
            if kind == "I":
                images.append(obj)
                image_uuids.append(uuid_)
            else:
                videos.append(obj)
                video_uuids.append(uuid_)
            prompt_ids += ph + self.tok.encode(chunks[i + 1], add_special_tokens=False)
        mm_data, mm_uuids = {}, {}
        if images:
            mm_data["image"] = images
            mm_uuids["image"] = image_uuids
        if videos:
            mm_data["video"] = videos
            mm_uuids["video"] = tuple(video_uuids)
        T["assemble_ms"] = (time.perf_counter() - t) * 1000
        n_i = sum(1 for p in state["plans"] if p.kind == "I")
        return GopRequest(prompt_ids, mm_data, mm_uuids, list(state["plans"]),
                          n_i, len(state["plans"]) - n_i, timing=T)

    def build(self, frames_u8, question, *, estimate_fn, system=None,
              chat_template=True, force_all_i=False) -> GopRequest:
        if force_all_i:
            # M4 baseline: every frame is an I-frame (full image, like the current
            # non-GOP system). Skip ME entirely so the GOP-vs-allI delta isolates
            # the added ME cost.
            est_cache = [None] * len(frames_u8)
            plans = [FramePlan(i, "I", 0, 0.0) for i in range(len(frames_u8))]
        else:
            # 1) causal ME pass
            inter_costs = [0.0]
            est_cache = [None]
            for i in range(1, len(frames_u8)):
                est = estimate_fn(frames_u8[i - 1], frames_u8[i])
                inter_costs.append(float(est["inter_cost"]))
                est_cache.append(est)
            plans = decide_ip(inter_costs, pcost_threshold=self.pcost_threshold,
                              min_p=self.min_p, max_p=self.max_p)
        # 2) frame structure + mm
        struct_ids, mm_data, mm_uuids = self._frame_structure(frames_u8, plans, est_cache)
        # 3) prompt
        if chat_template:
            prompt_ids = self._chat_wrap(struct_ids, question, system)
        else:
            prompt_ids = list(struct_ids) + self.tok.encode("\n" + question,
                                                            add_special_tokens=False)
        n_i = sum(1 for p in plans if p.kind == "I")
        return GopRequest(prompt_ids, mm_data, mm_uuids, plans, n_i, len(plans) - n_i)
