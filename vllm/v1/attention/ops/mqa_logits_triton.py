# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton fallback for DeepGEMM's fp8_mqa_logits / fp8_paged_mqa_logits."""

import os

import torch

from vllm.triton_utils import tl, triton

# Paged decode: num_warps=4 dominated on A100/SM80 across {2,4,8}; the others
# were 1.5–1.7× slower at (num_heads=32, head_dim=128, block_size=64), so
# narrow the sweep to keep autotune from latching onto a bad pick under noise.
_PAGED_AUTOTUNE_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=ns) for ns in (2, 4)
]

# Prefill kernel adds BLOCK_N as a free tile axis. num_warps=8 was 1.5–3×
# worse than {2,4} across the sweep; keep BLOCK_N ∈ {32, 64, 128} so autotune
# can pick per shape (BN=128 wins for GLM-5.1 long chunks).
_PREFILL_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": bn}, num_warps=nw, num_stages=ns)
    for bn in (32, 64, 128)
    for nw in (2, 4)
    for ns in (2, 4)
]

# Row-blocked prefill schedule: BLOCK_M query rows flattened head-wise into
# one [BLOCK_M*H, D] dot, K tiles streamed TILES-at-a-time per program.
# BLOCK_M=8 keeps the bf16 Q block (8*32*128*2B = 64 KiB) plus a double-
# buffered K tile (2*128*128*2B = 64 KiB) inside A100's 164 KiB smem.
_PREFILL_BM_AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "TILES": t}, num_warps=nw, num_stages=2)
    for bn in (64, 128)
    for t in (4, 8)
    for nw in (4, 8)
]
_PREFILL_BM_BLOCK_M = 8

# Regime split for the prefill schedule default (SM80 sweep,
# `benchmarks/kernels/bench_fp8_mqa_logits_prefill.py --window-frac`):
# row-blocked wins while rows attend a narrow span of the pool, legacy
# wins once rows attend ~the whole pool (its one-CTA-per-row grid
# saturates the SMs there; row-blocked's wider CTAs serialize the K
# stream). Threshold sits below the measured crossover.
_BM_MAX_WINDOW_FRAC = 0.5


def _prefill_wants_row_blocked(max_seqlen_k: int, pool_rows: int) -> bool:
    return max_seqlen_k < pool_rows * _BM_MAX_WINDOW_FRAC


_E4M3FN_BF16_LUT_CACHE: dict[torch.device, torch.Tensor] = {}

# Persistent paged-MQA logits scratch, keyed by (device, max_model_len);
# grow-only in rows so every capture size reuses one allocation.
# Superseded scratches stay alive — captured cudagraphs bake their
# addresses; freeing them lets the allocator reuse the memory and corrupt
# later replays.
_PAGED_MQA_LOGITS_SCRATCH: dict[tuple, torch.Tensor] = {}
_PAGED_MQA_LOGITS_SCRATCH_LIVE: list[torch.Tensor] = []


def _get_paged_mqa_logits_scratch(
    device: torch.device, rows: int, max_model_len: int, clean: bool
) -> torch.Tensor:
    # Width key is rounded up to a power of two — the runtime caller passes
    # the ACTIVE batch max, which grows every decode step of a growing
    # request; an exact-width key would pin one LIVE buffer per step
    # (~5 GiB per GPU over a long loop, engine-killing OOM). Bucketing
    # bounds the cache to one buffer per power-of-two width.
    key = (device, 1 << max(max_model_len - 1, 1).bit_length())
    buf = _PAGED_MQA_LOGITS_SCRATCH.get(key)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((rows, key[1]), dtype=torch.float32, device=device)
        _PAGED_MQA_LOGITS_SCRATCH_LIVE.append(buf)
        _PAGED_MQA_LOGITS_SCRATCH[key] = buf
    logits = buf[:rows]
    if clean:
        logits.fill_(float("-inf"))
    return logits


def _get_e4m3fn_bf16_lut(device: torch.device) -> torch.Tensor:
    lut = _E4M3FN_BF16_LUT_CACHE.get(device)
    if lut is not None:
        return lut
    lut = (
        torch.arange(256, dtype=torch.uint8, device=device)
        .view(torch.float8_e4m3fn)
        .to(torch.bfloat16)
    )
    lut[0x7F] = 480.0
    lut[0xFF] = -480.0
    _E4M3FN_BF16_LUT_CACHE[device] = lut
    return lut


@triton.jit
def _decode_e4m3fn_bf16_lut(u, lut_ptr):
    return tl.load(lut_ptr + u.to(tl.uint32))


@triton.autotune(
    configs=_PAGED_AUTOTUNE_CONFIGS,
    key=["num_heads", "head_dim", "block_size"],
)
@triton.jit
def _fp8_paged_mqa_logits_kernel(
    q_ptr,
    kv_fp8_ptr,
    kv_scale_ptr,
    weights_ptr,
    fp8_lut_ptr,
    context_lens_ptr,
    block_tables_ptr,
    logits_ptr,
    stride_q_b,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_kvf_block,
    stride_kvf_s,
    stride_kvf_d,
    stride_kvs_block,
    stride_kvs_s,
    stride_w_t,
    stride_w_h,
    stride_bt_b,
    stride_bt_k,
    stride_l_t,
    stride_l_n,
    next_n: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token_id = tl.program_id(0)
    block_rk = tl.program_id(1)

    batch_id = token_id // next_n
    next_n_id = token_id % next_n

    context_len = tl.load(context_lens_ptr + batch_id)
    if block_rk * block_size >= context_len:
        return

    q_offset = context_len - next_n + next_n_id

    # int64: unified-KV-pool layer views carry a large block stride (~1e6
    # elements), so int32 `block_idx * stride` wraps once a batch touches
    # roughly >2k pool blocks (long context or concurrent sequences).
    block_idx = tl.load(
        block_tables_ptr + batch_id * stride_bt_b + block_rk * stride_bt_k
    ).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim
    mask_n = offs_n < block_size

    q_base = q_ptr + batch_id * stride_q_b + next_n_id * stride_q_n
    q_byte = tl.load(
        q_base + offs_h[:, None] * stride_q_h + offs_d[None, :] * stride_q_d,
        mask=mask_h[:, None] & mask_d[None, :],
        other=0,
    )
    q = _decode_e4m3fn_bf16_lut(q_byte, fp8_lut_ptr)

    kvf_base = kv_fp8_ptr + block_idx * stride_kvf_block
    k_byte = tl.load(
        kvf_base + offs_n[:, None] * stride_kvf_s + offs_d[None, :] * stride_kvf_d,
        mask=mask_n[:, None] & mask_d[None, :],
        other=0,
    )
    kvs_base = kv_scale_ptr + block_idx * stride_kvs_block
    k_scale = tl.load(
        kvs_base + offs_n * stride_kvs_s,
        mask=mask_n,
        other=0.0,
    )
    k = _decode_e4m3fn_bf16_lut(k_byte, fp8_lut_ptr)
    # Scale in fp32 after the dot to avoid an extra bf16 round-trip on K.
    s = tl.dot(q, tl.trans(k)) * k_scale[None, :]

    w = tl.load(
        weights_ptr + token_id * stride_w_t + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )
    s = tl.where(s > 0, s, 0.0) * w[:, None]
    out = tl.sum(s, axis=0)

    k_offset = block_rk * block_size + offs_n
    valid = mask_n & (k_offset < context_len) & (k_offset <= q_offset)
    out = tl.where(valid, out, float("-inf"))

    # int64: at MTP 512K (width=2**19) the logits row offset
    # token_id*stride_l_t exceeds 2**31 in int32 once rows=B*next_n > 4096
    # and wraps negative -> IMA. Row offsets only; the column offset is
    # bounded by width and stays int32.
    tl.store(
        logits_ptr + token_id.to(tl.int64) * stride_l_t + k_offset * stride_l_n,
        out,
        mask=mask_n & (k_offset < context_len),
    )


def fp8_paged_mqa_logits_triton(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    clean_logits: bool = True,
) -> torch.Tensor:
    """Triton implementation of DeepGEMM's fp8_paged_mqa_logits.

    Args:
        q:             [B, next_n, H, D] fp8_e4m3fn
        kv_cache:      [num_blocks, block_size, 1, D+4] uint8 (FP8 + fp32 scale)
        weights:       [B*next_n, H] float32
        context_lens:  [B] int32
        block_tables:  [B, max_blocks] int32
        max_model_len: output width. Caller passes the active batch max so
            the logits buffer and grid stay tight.
        clean_logits: when False, skip the -inf pre-fill of the output
            (indexer top-k reads only `[:context_len]` per row).

    Returns:
        logits:        [B*next_n, max_model_len] float32

    """
    B, next_n, num_heads, head_dim = q.shape
    _, block_size, one, d_plus_4 = kv_cache.shape
    assert one == 1
    assert d_plus_4 == head_dim + 4

    # Cache layout from `indexer_k_quant_and_cache`: per block, FP8 K bytes
    # (block_size * head_dim) followed by fp32 scales (block_size * 4). The
    # `[NB, block_size, 1, head_dim+4]` shape is a stride trick; re-slice flat.
    # Kernel decodes FP8 from uint8 via LUT (SM80 Triton can't load fp8e4nv).
    num_blocks = kv_cache.shape[0]
    kv_flat = kv_cache.view(num_blocks, -1)
    k_end = block_size * head_dim
    kv_byte = kv_flat[:, :k_end].as_strided(
        (num_blocks, block_size, head_dim),
        (kv_flat.stride(0), head_dim, 1),
    )
    kv_scale = kv_flat[:, k_end:].view(torch.float32)
    q_byte = q.view(torch.uint8)

    # Persistent logits scratch: [B*next_n, max_model_len] fp32 is ~128 MiB
    # at 512K context, and a per-call allocation lands in every cudagraph's
    # private pool. Cache it (grow-only, created during the eager profile
    # pass) and reuse across calls; the buffer is scratch — callers consume
    # it into top-k before the next call.
    logits = _get_paged_mqa_logits_scratch(
        q.device, B * next_n, max_model_len, clean_logits
    )

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)
    BLOCK_N = triton.next_power_of_2(block_size)

    fp8_lut = _get_e4m3fn_bf16_lut(q.device)
    grid = (B * next_n, block_tables.shape[1])
    _fp8_paged_mqa_logits_kernel[grid](
        q_byte,
        kv_byte,
        kv_scale,
        weights,
        fp8_lut,
        context_lens,
        block_tables,
        logits,
        q_byte.stride(0),
        q_byte.stride(1),
        q_byte.stride(2),
        q_byte.stride(3),
        kv_byte.stride(0),
        kv_byte.stride(1),
        kv_byte.stride(2),
        kv_scale.stride(0),
        kv_scale.stride(1),
        weights.stride(0),
        weights.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        logits.stride(0),
        logits.stride(1),
        next_n=next_n,
        num_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
    )
    return logits


@triton.autotune(
    configs=_PREFILL_AUTOTUNE_CONFIGS,
    # Per-program work is N-independent; key on (heads, dim) only so chunked
    # prefill with varying N doesn't re-tune on every new chunk size.
    key=["num_heads", "head_dim"],
)
@triton.jit
def _fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    logits_ptr,
    stride_q_m,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    stride_l_n,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    N,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # bf16 q/k inputs: the wrapper pre-decodes FP8 → bf16. At compute-bound
    # prefill this is ~2× the in-kernel LUT (LUT lookups contend with the
    # matmul for ALU/regs). Paged-decode keeps the LUT path.
    m = tl.program_id(0)
    n_block = tl.program_id(1)

    n_start = n_block * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    # int64: at large-batch prefill (M=2048 x ~1.05M gathered rows), the
    # logits row offset m*stride_l_m exceeds 2**31 in int32 and wraps
    # negative -> IMA.
    # Row offsets only; q/k/weights offsets stay int32 (M*H*D and N*D << 2**31).
    logits_row = logits_ptr + m.to(tl.int64) * stride_l_m
    # Early-exit when this row's `[ks, ke)` range doesn't overlap the tile.
    # Chunked prefill produces many such all-masked tiles per row.
    ks = tl.load(ks_ptr + m)
    ke = tl.load(ke_ptr + m)
    if (n_start >= ke) | (n_start + BLOCK_N <= ks):
        # No valid logits in this tile. With the left-justified output the
        # consumers read exactly the `[0, ke - ks)` span, which only
        # overlapping tiles cover, so nothing to write here.
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim

    q = tl.load(
        q_ptr
        + m * stride_q_m
        + offs_h[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=mask_h[:, None] & mask_d[None, :],
        other=0.0,
    )

    k = tl.load(
        k_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
        mask=mask_n[:, None] & mask_d[None, :],
        other=0.0,
    )
    k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
    s = tl.dot(q, tl.trans(k)) * k_scale[None, :]

    w = tl.load(
        weights_ptr + m * stride_w_m + offs_h * stride_w_h,
        mask=mask_h,
        other=0.0,
    )
    s = tl.where(s > 0, s, 0.0) * w[:, None]
    out = tl.sum(s, axis=0)

    valid = mask_n & (offs_n >= ks) & (offs_n < ke)
    out = tl.where(valid, out, float("-inf"))

    # Left-justified compressed layout (matches the DeepGEMM 26/09/30
    # wrappers): row i's `[ks, ke)` window starts at column 0.
    tl.store(
        logits_row + (offs_n - ks) * stride_l_n,
        out,
        mask=valid,
    )


@triton.autotune(
    configs=_PREFILL_BM_AUTOTUNE_CONFIGS,
    # Shape-blind key, exactly one sweep, at init only — the same invariant
    # the legacy kernel has. M only scales the grid, so per-config
    # efficiency is M-independent; the sweep just has to run at a realistic
    # grid, which warmup_fp8_mqa_logits_triton guarantees. NEVER key on
    # runtime shape buckets: an unwarmed bucket sweeps inline in live
    # traffic, and do_bench's 256 MiB L2-flush OOMs a ~97%-full engine.
    key=["num_heads", "head_dim"],
)
@triton.jit
def _fp8_mqa_logits_bm_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    logits_ptr,
    stride_q_m,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    stride_l_n,
    M,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    N,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILES: tl.constexpr,
):
    """Row-blocked prefill logits: same math as `_fp8_mqa_logits_kernel`,
    GEMM-style schedule.

    The legacy kernel launches one CTA per (query row, K tile) — at
    large-batch prefill shapes (M=8192, ~111K pool rows) that is ~7M CTAs
    per call with the K tile re-read for every row: ~2.4% of A100 bf16
    peak, 27% of cold-prefill GPU time. Here a CTA owns BLOCK_M rows
    (heads flattened
    into the dot's M dimension) and streams TILES consecutive K tiles, so
    the Q block is loaded once per CTA, each K tile is read once per
    row-block, and CTA count drops by BLOCK_M*TILES. Per-row math is
    unchanged (same bf16 tl.dot over D, same ReLU → weight → head-sum
    order); outputs match the legacy kernel within fp32 rounding —
    cross-kernel bit-equality is config-dependent (MMA k-groupings differ
    per swept config), so the gate is atol=1.0 / rtol=1e-5.
    """
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_r = offs_r < M
    ks = tl.load(ks_ptr + offs_r, mask=mask_r, other=0)
    ke = tl.load(ke_ptr + offs_r, mask=mask_r, other=0)
    n_base = pid_t * BLOCK_N * TILES
    # Whole program is dead when no row's window overlaps this tile group.
    if (n_base >= tl.max(ke)) | (n_base + BLOCK_N * TILES <= tl.min(ks)):
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = offs_h < num_heads
    mask_d = offs_d < head_dim

    # Q block [BLOCK_M, H, D] bf16, loaded once and reused across every K
    # tile this program covers; flattened to [BLOCK_M*H, D] for one dot.
    q3 = tl.load(
        q_ptr
        + offs_r[:, None, None] * stride_q_m
        + offs_h[None, :, None] * stride_q_h
        + offs_d[None, None, :] * stride_q_d,
        mask=mask_r[:, None, None] & mask_h[None, :, None] & mask_d[None, None, :],
        other=0.0,
    )
    qf = tl.reshape(q3, (BLOCK_M * BLOCK_H, BLOCK_D))
    w = tl.load(
        weights_ptr + offs_r[:, None] * stride_w_m + offs_h[None, :] * stride_w_h,
        mask=mask_r[:, None] & mask_h[None, :],
        other=0.0,
    )

    for t in tl.static_range(TILES):
        n_start = n_base + t * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(
            k_ptr + offs_n[:, None] * stride_k_n + offs_d[None, :] * stride_k_d,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        )
        k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
        s = tl.dot(qf, tl.trans(k)) * k_scale[None, :]
        s3 = tl.reshape(s, (BLOCK_M, BLOCK_H, BLOCK_N))
        s3 = tl.where(s3 > 0, s3, 0.0) * w[:, :, None]
        out = tl.sum(s3, axis=1)
        valid = (
            mask_r[:, None]
            & mask_n[None, :]
            & (offs_n[None, :] >= ks[:, None])
            & (offs_n[None, :] < ke[:, None])
        )
        # Left-justified compressed layout, per row: column = n - ks[row].
        tl.store(
            logits_ptr
            + offs_r.to(tl.int64)[:, None] * stride_l_m
            + (offs_n[None, :] - ks[:, None]) * stride_l_n,
            out,
            mask=valid,
        )


def fp8_mqa_logits_triton(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = True,
    max_seqlen_k: int | None = None,
) -> torch.Tensor:
    """Triton implementation of DeepGEMM's fp8_mqa_logits.

    Args:
        q:            [M, H, D] fp8_e4m3fn
        kv:           (k_fp8 [N, D], k_scales [N]) — fp8_e4m3fn, float32
        weights:      [M, H] float32
        cu_seqlen_ks: [M] int32
        cu_seqlen_ke: [M] int32
        clean_logits: when False, skip the -inf pre-fill of the output
            (consumers read the left-justified `[0, ke - ks)` span per row).
            Matches DeepGEMM.
        max_seqlen_k: host-known upper bound on the per-row window
            (`(ke - ks).max()`), matching the DeepGEMM sibling's
            `max_seqlen_k`. Selects the prefill schedule without a device
            sync; when omitted, the bound is read with one 4-byte D2H
            copy (negligible at prefill cadence).

    Returns:
        logits:       [M, N] float32

    """
    k_fp8, k_scales = kv
    k_scales = k_scales.reshape(-1)

    M, num_heads, head_dim = q.shape
    N = k_fp8.shape[0]

    if clean_logits:
        logits = torch.full((M, N), float("-inf"), dtype=torch.float32, device=q.device)
    else:
        logits = torch.empty((M, N), dtype=torch.float32, device=q.device)
        # The early-exit tiles leave the post-window tail unwritten, and the
        # downstream top-k reads the full row: the tail must be -inf even
        # when the pre-fill is skipped (PR #38476 collapse).
        cols = torch.arange(N, device=q.device)[None, :]
        logits.masked_fill_(
            cols >= (cu_seqlen_ke - cu_seqlen_ks)[:, None], float("-inf")
        )

    BLOCK_H = max(16, triton.next_power_of_2(num_heads))
    BLOCK_D = triton.next_power_of_2(head_dim)

    # Pre-decode FP8 → bf16; the kernel runs a straight `tl.dot`.
    q_bf16 = q.to(torch.bfloat16)
    k_bf16 = k_fp8.to(torch.bfloat16)

    # Read os.environ directly, NOT the envs machinery: enable_envs_cache()
    # freezes envs.* after engine init, and these switches must stay live
    # per call (escape hatch / A/B). Declared in vllm/envs.py for docs.
    # LEGACY=1 forces the legacy schedule, BM=1 forces row-blocked; with
    # neither set the regime rule picks: row-blocked for narrow windows
    # (its win), legacy when rows attend ~the whole pool (measured 0.93x
    # row-blocked at full pool — its wider CTAs serialize the K stream).
    legacy = os.environ.get("VLLM_MQA_LOGITS_LEGACY", "0") == "1"
    if not legacy and os.environ.get("VLLM_MQA_LOGITS_BM", "0") != "1":
        bound = max_seqlen_k
        if bound is None:
            bound = int((cu_seqlen_ke - cu_seqlen_ks).max().item())
        legacy = not _prefill_wants_row_blocked(bound, N)
    if legacy:
        # Grid depends on the autotuned BLOCK_N.
        grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
        _fp8_mqa_logits_kernel[grid](
            q_bf16,
            k_bf16,
            k_scales,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            logits,
            q_bf16.stride(0),
            q_bf16.stride(1),
            q_bf16.stride(2),
            k_bf16.stride(0),
            k_bf16.stride(1),
            weights.stride(0),
            weights.stride(1),
            logits.stride(0),
            logits.stride(1),
            num_heads=num_heads,
            head_dim=head_dim,
            N=N,
            BLOCK_H=BLOCK_H,
            BLOCK_D=BLOCK_D,
        )
        return logits

    # Row-blocked schedule: one CTA per (BLOCK_M rows, TILES K tiles).
    grid = lambda meta: (  # noqa: E731
        triton.cdiv(M, _PREFILL_BM_BLOCK_M),
        triton.cdiv(N, meta["BLOCK_N"] * meta["TILES"]),
    )
    _fp8_mqa_logits_bm_kernel[grid](
        q_bf16,
        k_bf16,
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        logits,
        q_bf16.stride(0),
        q_bf16.stride(1),
        q_bf16.stride(2),
        k_bf16.stride(0),
        k_bf16.stride(1),
        weights.stride(0),
        weights.stride(1),
        logits.stride(0),
        logits.stride(1),
        M,
        num_heads=num_heads,
        head_dim=head_dim,
        N=N,
        BLOCK_H=BLOCK_H,
        BLOCK_D=BLOCK_D,
        BLOCK_M=_PREFILL_BM_BLOCK_M,
    )
    return logits


def warmup_fp8_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    device: torch.device,
    num_tokens: int = 8192,
) -> None:
    """Prime the prefill `@triton.autotune` cache so first-call doesn't pay
    the inline sweep (~5–8 s on A100 SM80).

    The one sweep must run at a realistic grid, not a tiny dummy: with the
    shape-blind (num_heads, head_dim) key the first sweep's pick is the
    config ALL serving shapes run. A degenerate M=8 / N=8192 sweep times 8
    CTAs of launch overhead and hands every real shape a noise-picked
    config — measured ~30 TFLOPS at serving shapes vs the 63 TFLOPS
    reached with a realistic-grid sweep. Realistic shape: M = one full
    scheduler chunk (pass `num_tokens=max_num_batched_tokens`) scoring a
    ~2.5K live pool-row window (top-k candidate pools + the chunk's new
    pools).
    """
    m = num_tokens
    n = 2560
    q = torch.empty(m, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    k = torch.empty(n, head_dim, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros(n, dtype=torch.float32, device=device)
    weights = torch.zeros(m, num_heads, dtype=torch.float32, device=device)
    ks = torch.zeros(m, dtype=torch.int32, device=device)
    ke = torch.full((m,), n, dtype=torch.int32, device=device)
    # Prime BOTH schedules: the schedule selection is read per call, and
    # an unwarmed cache sweeps inline in live traffic (do_bench's 256 MiB
    # L2-flush OOMs a ~97%-full engine). Priming both keeps the
    # VLLM_MQA_LOGITS_LEGACY / VLLM_MQA_LOGITS_BM escape hatches safe
    # after init. Each call force-flags its schedule — the warmup shape
    # is full-window, so the regime rule alone would route both calls to
    # legacy and leave the row-blocked cache cold.
    saved_legacy = os.environ.get("VLLM_MQA_LOGITS_LEGACY")
    saved_bm = os.environ.get("VLLM_MQA_LOGITS_BM")
    try:
        os.environ["VLLM_MQA_LOGITS_LEGACY"] = "1"
        os.environ.pop("VLLM_MQA_LOGITS_BM", None)
        fp8_mqa_logits_triton(q, (k, scales), weights, ks, ke)
        os.environ.pop("VLLM_MQA_LOGITS_LEGACY", None)
        os.environ["VLLM_MQA_LOGITS_BM"] = "1"
        fp8_mqa_logits_triton(q, (k, scales), weights, ks, ke)
    finally:
        for key, saved in (
            ("VLLM_MQA_LOGITS_LEGACY", saved_legacy),
            ("VLLM_MQA_LOGITS_BM", saved_bm),
        ):
            if saved is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = saved


def warmup_fp8_paged_mqa_logits_triton(
    num_heads: int,
    head_dim: int,
    block_size: int,
    device: torch.device,
) -> None:
    """Prime the paged-decode `@triton.autotune` cache for the indexer's
    logits kernel (see `warmup_fp8_mqa_logits_triton` for rationale).
    """
    num_blocks = 2
    q = torch.empty(1, 1, num_heads, head_dim, dtype=torch.float8_e4m3fn, device=device)
    kv_cache = torch.zeros(
        num_blocks, block_size, 1, head_dim + 4, dtype=torch.uint8, device=device
    )
    weights = torch.zeros(1, num_heads, dtype=torch.float32, device=device)
    context_lens = torch.tensor([block_size], dtype=torch.int32, device=device)
    block_tables = torch.zeros(1, 1, dtype=torch.int32, device=device)
    fp8_paged_mqa_logits_triton(
        q, kv_cache, weights, context_lens, block_tables, max_model_len=block_size
    )
