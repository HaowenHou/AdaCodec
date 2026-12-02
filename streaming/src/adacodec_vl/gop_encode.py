"""GOP encode (Torch) — per-frame residual + motion-vector, and the I/P decision (Phase 3).

`gop_encode` = the module-level frame->GOP-tensor encode; the mv-computation step inside is the
motion estimation (ME) — a vectorized hexagon block search that replicates the C++
`search_block_hex` (study-54 / vcvu_gop_me) EXACTLY (all blocks in parallel on GPU, ~60 greedy
steps in lockstep). Matches the training codec so residual/mv/inter_cost are (bit-)identical to
the C++ path, self-contained (no C++ build). Cost = SAD(16x16x3) + 0.5*(|dx|+|dy|); float64 for
exact tie-breaking (strict <).

`gop_encode(prev_u8[H,W,3], cur_u8[H,W,3]) -> {inter_cost, residual[3,H,W] in[-1,1],
mv[2,H,W] in[-1,1]}` matches the C++ `vcvu_gop_me.estimate` output. Optional C++ fast path via
`import adacodec_me` is a separate concern (not needed).
"""
from __future__ import annotations

import numpy as np
import torch

# GOP / ME params — MUST match training (== gop_pipeline / vcvu_gop_me).
PCOST_THRESHOLD = 31566629.0
MIN_P = 0
MAX_P = 16
BLOCK_SIZE = 16
ME_RANGE = 32
MV_SCALE = 32.0

# hexagon search tables (from study-54 motion_split_bench.cpp), (dx, dy) order
_KHEX2 = [(-1, -2), (-2, 0), (-1, 2), (1, 2), (2, 0), (1, -2), (-1, -2), (-2, 0)]
_KMOD6M1 = [5, 0, 1, 2, 3, 4, 5, 0]
_KSQUARE1 = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]

_INF = float("inf")


def gop_encode(prev_u8: np.ndarray, cur_u8: np.ndarray, *, device: str = "cuda",
                   block_size: int = BLOCK_SIZE, me_range: int = ME_RANGE) -> dict:
    """Vectorized-hexagon ME on one 512x512 (or any HxW multiple of block_size) frame pair."""
    B, R = block_size, me_range
    H, W = prev_u8.shape[:2]
    assert H % B == 0 and W % B == 0, "frame must be a multiple of block_size (pad upstream)"
    nby, nbx = H // B, W // B
    dev = torch.device(device)

    prev = torch.from_numpy(np.ascontiguousarray(prev_u8)).to(dev).to(torch.int32)   # [H,W,3]
    cur = torch.from_numpy(np.ascontiguousarray(cur_u8)).to(dev).to(torch.int32)
    # current blocks in raster block order (block_idx = mb_y*nbx + mb_x) -> [Nblk,B,B,3]
    cur_b = cur.reshape(nby, B, nbx, B, 3).permute(0, 2, 1, 3, 4).reshape(nby * nbx, B, B, 3)
    nblk = nby * nbx

    mb_y = torch.arange(nby, device=dev).repeat_interleave(nbx)                       # [Nblk]
    mb_x = torch.arange(nbx, device=dev).repeat(nby)
    cy, cx = (mb_y * B), (mb_x * B)                                                    # [Nblk] int
    # per-block MV bounds: mv in [max(-R,-c), min(R, size-c-B)]
    mvx_min = torch.maximum(torch.full_like(cx, -R), -cx)
    mvx_max = torch.minimum(torch.full_like(cx, R), W - cx - B)
    mvy_min = torch.maximum(torch.full_like(cy, -R), -cy)
    mvy_max = torch.minimum(torch.full_like(cy, R), H - cy - B)
    ar = torch.arange(B, device=dev)

    khex = torch.tensor(_KHEX2, device=dev, dtype=torch.long)                          # [8,2]
    kmod = torch.tensor(_KMOD6M1, device=dev, dtype=torch.long)                        # [8]

    def gather_ref(mvx, mvy):
        ry = (cy + mvy)[:, None, None] + ar[None, :, None]                            # [Nblk,B,1]
        rx = (cx + mvx)[:, None, None] + ar[None, None, :]                            # [Nblk,1,B]
        ry = ry.clamp(0, H - 1); rx = rx.clamp(0, W - 1)                              # OOB masked via cost=inf
        return prev[ry, rx]                                                            # [Nblk,B,B,3]

    def cost_of(mvx, mvy):
        inr = (mvx >= mvx_min) & (mvx <= mvx_max) & (mvy >= mvy_min) & (mvy <= mvy_max)
        sad = (cur_b - gather_ref(mvx, mvy)).abs().sum(dim=(1, 2, 3))                  # [Nblk] int
        cost = sad.to(torch.float64) + 0.5 * (mvx.abs() + mvy.abs()).to(torch.float64)
        return torch.where(inr, cost, torch.full_like(cost, _INF))

    z = torch.zeros(nblk, dtype=torch.long, device=dev)
    bestx = z.clone()
    besty = z.clone()
    bestcost = cost_of(bestx, besty)                                                   # cost at (0,0)
    best_dir = torch.full((nblk,), -1, dtype=torch.long, device=dev)

    # --- step A: 6 hexagon points from a FIXED base (0,0) (C++ uses base_x/base_y=0, not best)
    for i in range(6):
        dx, dy = _KHEX2[i]
        c = cost_of(torch.full_like(bestx, dx), torch.full_like(besty, dy))
        imp = c < bestcost
        bestcost = torch.where(imp, c, bestcost)
        bestx = torch.where(imp, torch.full_like(bestx, dx), bestx)
        besty = torch.where(imp, torch.full_like(besty, dy), besty)
        best_dir = torch.where(imp, torch.full_like(best_dir, i), best_dir)

    # --- step B: iterate (greedy hexagon descent), sequential within each iteration
    direction = best_dir.clamp(min=0)
    active = best_dir >= 0
    max_iter = (R >> 1) - 1
    for _ in range(max_iter):
        found = torch.zeros(nblk, dtype=torch.bool, device=dev)
        for j in range(3):
            idx = (direction + j).clamp(0, 7)
            off = khex[idx]                                                            # [Nblk,2]
            mvx, mvy = bestx + off[:, 0], besty + off[:, 1]
            c = cost_of(mvx, mvy)
            imp = active & (c < bestcost)
            bestcost = torch.where(imp, c, bestcost)
            bestx = torch.where(imp, mvx, bestx)
            besty = torch.where(imp, mvy, besty)
            found = found | imp
            newdir = kmod[(direction + (j - 1) + 1).clamp(0, 7)]
            direction = torch.where(imp, newdir, direction)
        active = active & found
        if not bool(active.any()):
            break

    # --- step C: square refinement (points 1..8), sequential
    for i in range(1, 9):
        dx, dy = _KSQUARE1[i]
        mvx, mvy = bestx + dx, besty + dy
        c = cost_of(mvx, mvy)
        imp = c < bestcost
        bestcost = torch.where(imp, c, bestcost)
        bestx = torch.where(imp, mvx, bestx)
        besty = torch.where(imp, mvy, besty)

    inter_cost = float(bestcost.sum().item())

    # --- residual: cur_block - ref_block(best MV) -> training-codec quantization -> [-1,1]
    ref_b = gather_ref(bestx, besty)                                                   # [Nblk,B,B,3] int
    r = cur_b - ref_b                                                                  # int, [-255,255]
    u8 = ((r + 255) // 2).clamp(0, 255)                                                # integer div (r+255>=0)
    lut = torch.from_numpy(                                                            # bit-match C++ float32
        np.arange(256, dtype=np.float32) * np.float32(2.0) / np.float32(255.0) - np.float32(1.0)
    ).to(dev)
    resid = lut[u8.long()]                                                             # [Nblk,B,B,3]
    residual = (resid.reshape(nby, nbx, B, B, 3).permute(4, 0, 2, 1, 3)
                .reshape(3, H, W).contiguous())

    # --- mv: per-block int -> /MV_SCALE -> clip[-1,1] -> upsample
    mvx_f = (bestx.to(torch.float32) / MV_SCALE).clamp(-1.0, 1.0)
    mvy_f = (besty.to(torch.float32) / MV_SCALE).clamp(-1.0, 1.0)
    mvg = torch.stack([mvx_f, mvy_f], 0).reshape(2, nby, nbx)                          # [2,nby,nbx]
    mv = mvg[:, :, None, :, None].expand(2, nby, B, nbx, B).reshape(2, H, W).contiguous()

    return {"inter_cost": inter_cost, "residual": residual, "mv": mv,
            "mv_blocks": torch.stack([bestx, besty], 0).reshape(2, nby, nbx)}


def decide_ip(inter_costs, *, pcost_threshold=PCOST_THRESHOLD, min_p=MIN_P, max_p=MAX_P):
    """Causal streaming I/P decision (== gop_pipeline.decide_ip). Returns list of ('I'|'P', p_pos)."""
    plans = []
    p_count = 0
    for i, cost in enumerate(inter_costs):
        if i == 0:
            plans.append(("I", 0)); p_count = 0; continue
        cost = float(cost)
        if (cost > pcost_threshold and p_count >= min_p) or p_count >= max_p:
            plans.append(("I", 0)); p_count = 0
        else:
            plans.append(("P", p_count)); p_count += 1
    return plans
