"""Fused Triton kernels for DSHPDetect gather/scatter acceleration.

Replaces multi-op PyTorch pad + broadcast + gather + transpose + cat with a single Triton gather kernel
(`fused_gather_b2_p3`), and replaces crop + transpose + new_full + scatter with a single Triton scatter kernel
(`fused_scatter_p2`). Window convolutions stay on cuDNN so numerical output matches the reference implementation.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/Windows without Triton
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_gather_b2_p3_kernel(
        p3_ptr,
        b2_ptr,
        win_ptr,
        out_ptr,
        B: tl.constexpr,
        K: tl.constexpr,
        C_p3: tl.constexpr,
        C_b2: tl.constexpr,
        H2,
        W2,
        H3,
        W3,
        gw,
        win_s: tl.constexpr,
        halo: tl.constexpr,
        P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Gather one spatial cell (py, px) of window bk across a block of channels from P3 (nearest 2x) and B2."""
        pid_bk = tl.program_id(0)
        pid_pos = tl.program_id(1)
        pid_c = tl.program_id(2)

        b = pid_bk // K
        wid = tl.load(win_ptr + pid_bk)
        wy = wid // gw
        wx = wid % gw

        py = pid_pos // P
        px = pid_pos % P
        y2 = wy * win_s + py - halo
        x2 = wx * win_s + px - halo

        C_tot = C_p3 + C_b2
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C_tot

        is_p3 = offs_c < C_p3
        is_b2 = mask_c & (~is_p3)

        y3 = tl.where(y2 >= 0, y2 // 2, -1)
        x3 = tl.where(x2 >= 0, x2 // 2, -1)
        in_p3 = (y3 >= 0) & (y3 < H3) & (x3 >= 0) & (x3 < W3)
        in_b2 = (y2 >= 0) & (y2 < H2) & (x2 >= 0) & (x2 < W2)

        # Clamp masked coordinates/channels to valid [0, bound-1] so pointer arithmetic is sanitizer-clean
        p3_c = tl.minimum(offs_c, C_p3 - 1)
        b2_c = tl.minimum(tl.maximum(offs_c - C_p3, 0), C_b2 - 1)
        y3_s = tl.minimum(tl.maximum(y3, 0), H3 - 1)
        x3_s = tl.minimum(tl.maximum(x3, 0), W3 - 1)
        y2_s = tl.minimum(tl.maximum(y2, 0), H2 - 1)
        x2_s = tl.minimum(tl.maximum(x2, 0), W2 - 1)

        p3_off = (b * C_p3 + p3_c) * (H3 * W3) + y3_s * W3 + x3_s
        b2_off = (b * C_b2 + b2_c) * (H2 * W2) + y2_s * W2 + x2_s

        val_p3 = tl.load(p3_ptr + p3_off, mask=is_p3 & in_p3, other=0.0)
        val_b2 = tl.load(b2_ptr + b2_off, mask=is_b2 & in_b2, other=0.0)
        val = tl.where(is_p3, val_p3, val_b2)

        out_off = (pid_bk * C_tot + offs_c) * (P * P) + pid_pos
        tl.store(out_ptr + out_off, val, mask=mask_c)

    @triton.jit
    def _fused_scatter_p2_kernel(
        src_ptr,
        win_ptr,
        dst_ptr,
        K: tl.constexpr,
        C: tl.constexpr,
        H2,
        W2,
        gw,
        win_s: tl.constexpr,
        halo: tl.constexpr,
        P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Crop halo of (B*K, C, P, P) and write core cells directly into (B, C, H2*W2) without divergent return."""
        pid_bk = tl.program_id(0)
        pid_pos = tl.program_id(1)
        pid_c = tl.program_id(2)

        b = pid_bk // K
        wid = tl.load(win_ptr + pid_bk)
        wy = wid // gw
        wx = wid % gw

        cy = pid_pos // win_s
        cx = pid_pos % win_s
        y2 = wy * win_s + cy
        x2 = wx * win_s + cx

        in_bounds = (y2 < H2) & (x2 < W2)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (offs_c < C) & in_bounds

        c_s = tl.minimum(offs_c, C - 1)
        y2_s = tl.minimum(y2, H2 - 1)
        x2_s = tl.minimum(x2, W2 - 1)

        src_pos = (cy + halo) * P + (cx + halo)
        src_off = (pid_bk * C + c_s) * (P * P) + src_pos
        val = tl.load(src_ptr + src_off, mask=mask, other=0.0)

        dst_off = (b * C + c_s) * (H2 * W2) + y2_s * W2 + x2_s
        tl.store(dst_ptr + dst_off, val, mask=mask)


def fused_gather_b2_p3(
    b2: torch.Tensor,
    p3: torch.Tensor,
    windows: torch.Tensor,
    gw: int,
    win: int,
    halo: int,
) -> torch.Tensor:
    """Gather selected windows with halo from cat(nearest_2x(p3), b2) into (B*K, C_p3+C_b2, p, p) in one kernel."""
    if not HAS_TRITON or not b2.is_cuda:
        raise RuntimeError("Triton fused_gather_b2_p3 requires CUDA + Triton.")
    b2 = b2.contiguous()
    p3 = p3.contiguous()
    windows = windows.contiguous()
    b, c_b2, h2, w2 = b2.shape
    _, c_p3, h3, w3 = p3.shape
    k = windows.shape[1]
    p = win + 2 * halo
    c_tot = c_p3 + c_b2
    out = torch.empty((b * k, c_tot, p, p), device=b2.device, dtype=b2.dtype)
    block_c = 64
    grid = (b * k, p * p, triton.cdiv(c_tot, block_c))
    _fused_gather_b2_p3_kernel[grid](
        p3,
        b2,
        windows.view(-1),
        out,
        B=b,
        K=k,
        C_p3=c_p3,
        C_b2=c_b2,
        H2=h2,
        W2=w2,
        H3=h3,
        W3=w3,
        gw=gw,
        win_s=win,
        halo=halo,
        P=p,
        BLOCK_C=block_c,
    )
    return out


def fused_scatter_p2(
    src: torch.Tensor,
    windows: torch.Tensor,
    gw: int,
    win: int,
    halo: int,
    h2: int,
    w2: int,
    fill: float,
) -> torch.Tensor:
    """Crop halo from (B*K, C, P, P) and scatter into a (B, C, H2*W2) tensor filled with `fill`."""
    if not HAS_TRITON or not src.is_cuda:
        raise RuntimeError("Triton fused_scatter_p2 requires CUDA + Triton.")
    src = src.contiguous()
    windows = windows.contiguous()
    b, k = windows.shape
    c = src.shape[1]
    p = win + 2 * halo
    dst = src.new_full((b, c, h2 * w2), fill)
    block_c = 32 if c <= 32 else 64
    grid = (b * k, win * win, triton.cdiv(c, block_c))
    _fused_scatter_p2_kernel[grid](
        src,
        windows.view(-1),
        dst,
        K=k,
        C=c,
        H2=h2,
        W2=w2,
        gw=gw,
        win_s=win,
        halo=halo,
        P=p,
        BLOCK_C=block_c,
    )
    return dst
