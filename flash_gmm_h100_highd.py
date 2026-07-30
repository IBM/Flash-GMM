"""
Flash-GMM E-step — H100 kernel with D-dimension tiling for high embedding dims.

This is a variant of flash_gmm_h100.py that removes the shared-memory ceiling on
the feature dimension D. The baseline H100 kernel pads D up to BLOCK_D =
next_pow2(D) and holds a full BLOCK_N x BLOCK_D tile of X (and BLOCK_K x BLOCK_D
of mu) in SRAM; at D=384/768/1024 this exceeds the H100's ~228 KB/SM shared-memory
budget and the kernel fails with OutOfResources.

The fix here is purely a *tiling* change — the EM algorithm and its numerics are
unchanged. We loop over D in chunks of BLOCK_D (a compile-time tile, e.g. 128) and
accumulate the D-contracted quantities across chunks:

    x_sq[n]      = sum_d x[n,d]^2                  (accumulated over D-chunks)
    xmu[n,k]     = sum_d x[n,d] * mu[k,d]          (partial tl.dot per D-chunk, summed)
    mu_block[k,d]= sum_n r[n,k] * x[n,d]           (computed per D-chunk in Pass 2)

Because BLOCK_D is now a small fixed tile (independent of D), peak SRAM no longer
grows with D. D itself is passed as a runtime value and the D-loop runs
ceil(D / BLOCK_D) chunks.

Entry point (same signature as flash_gmm_h100.py, DO NOT RENAME):
    flash_gmm_estep(X, mu, log_sigma_sq, log_pi) -> (logZ, Nk, mu_acc, sig_acc)

Correctness note: log-likelihoods depend on ||x-mu||^2 = x_sq - 2 x·mu + mu_sq.
x_sq and mu_sq are precomputed (x_sq accumulated across D-chunks in-kernel, mu_sq
on host), and x·mu is accumulated across D-chunks, so the per-(n,k) log-density is
bit-for-bit the same computation as the untiled kernel, just summed in D-chunks.

sig_acc measures the spread about the mu passed in, so the M-step subtracts the
shift in the mean to obtain the variance about the updated means:
    sigma_k^2 = (sig_acc[k] - Nk[k] * ||mu_k - mu_in[k]||^2) / (D * Nk[k])
flash_gmm_mstep() applies this.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


# D-tile: fixed small chunk along the feature axis. 128 keeps the X tile
# (BLOCK_N x BLOCK_D_TILE) and mu tile (BLOCK_K x BLOCK_D_TILE) small in SRAM
# regardless of the true D. Must be a power of two.
_BLOCK_D_TILE = 128


def _autotune_configs():
    # Smaller BLOCK_N than the untiled kernel: with D tiled, the binding SRAM
    # cost is BLOCK_N x BLOCK_D_TILE (X) + BLOCK_K x BLOCK_D_TILE (mu). We keep a
    # spread of BLOCK_N/BLOCK_K but bias toward configs that fit comfortably at
    # BLOCK_D_TILE=128 for large true-D.
    cfgs = [
        # (BLOCK_N, BLOCK_K, num_warps, num_stages)
        (32,  64, 4, 3),
        (32, 128, 4, 3),
        (64,  64, 4, 3),
        (64,  64, 8, 3),
        (64, 128, 4, 3),
        (64, 128, 8, 3),
        (64, 256, 8, 3),
        (128, 64, 4, 3),
        (128, 64, 8, 3),
        (128, 128, 4, 3),
        (128, 128, 8, 3),
        (128, 256, 8, 3),
    ]
    return [
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
        for (bn, bk, nw, ns) in cfgs
    ]


# ---------------------------------------------------------------------------
# Pass 1: online log-sum-exp over K (writes logZ to HBM, in log2 units)
# ---------------------------------------------------------------------------

@triton.autotune(configs=_autotune_configs(), key=["N", "K", "D", "K_EXACT"])
@triton.jit
def _gmm_lse_kernel(
    X_ptr, mu_ptr, c0_ptr, ish_ptr,
    logZ2_ptr,
    N, K, D,
    stride_xn, stride_xd,
    stride_mk, stride_md,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    K_EXACT: tl.constexpr,
):
    pid = tl.program_id(0)
    n_off = (pid * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    n_mask = n_off < N

    # x_sq accumulated across D-chunks (FP32).
    x_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d_off = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        x_bf = tl.load(
            X_ptr + n_off[:, None] * stride_xn + d_off[None, :] * stride_xd,
            mask=n_mask[:, None] & d_mask[None, :], other=0.0,
        )
        xf = x_bf.to(tl.float32)
        x_sq += tl.sum(xf * xf, axis=1)

    running_max = tl.full([BLOCK_N], float('-inf'), dtype=tl.float32)
    running_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        if K_EXACT:
            c0 = tl.load(c0_ptr + k_off)
            ish = tl.load(ish_ptr + k_off)
        else:
            k_mask = k_off < K
            c0 = tl.load(c0_ptr + k_off, mask=k_mask, other=float('-inf'))
            ish = tl.load(ish_ptr + k_off, mask=k_mask, other=0.0)

        # xmu[n,k] = sum_d x[n,d] * mu[k,d], accumulated across D-chunks.
        xmu = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_off < D
            x_bf = tl.load(
                X_ptr + n_off[:, None] * stride_xn + d_off[None, :] * stride_xd,
                mask=n_mask[:, None] & d_mask[None, :], other=0.0,
            )
            if K_EXACT:
                mu_bf = tl.load(
                    mu_ptr + k_off[:, None] * stride_mk + d_off[None, :] * stride_md,
                    mask=d_mask[None, :], other=0.0,
                )
            else:
                mu_bf = tl.load(
                    mu_ptr + k_off[:, None] * stride_mk + d_off[None, :] * stride_md,
                    mask=(k_off < K)[:, None] & d_mask[None, :], other=0.0,
                )
            xmu += tl.dot(x_bf, tl.trans(mu_bf), out_dtype=tl.float32)

        ll2 = (c0[None, :] - ish[None, :] * x_sq[:, None]
               + (2.0 * ish[None, :]) * xmu)
        if not K_EXACT:
            ll2 = tl.where((k_off < K)[None, :], ll2, float('-inf'))

        block_max = tl.max(ll2, axis=1)
        new_max = tl.maximum(running_max, block_max)
        running_sum = (running_sum * tl.exp2(running_max - new_max)
                       + tl.sum(tl.exp2(ll2 - new_max[:, None]), axis=1))
        running_max = new_max

    log_Z2 = running_max + tl.log2(running_sum)
    tl.store(logZ2_ptr + n_off, log_Z2, mask=n_mask)


# ---------------------------------------------------------------------------
# Pass 2: responsibilities + atomic accumulation
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=_autotune_configs(),
    key=["N", "K", "D", "K_EXACT"],
    reset_to_zero=["Nk_ptr", "mu_acc_ptr", "sig_acc_ptr"],
)
@triton.jit
def _gmm_atomic_accum(
    X_ptr, mu_ptr, c0_ptr, ish_ptr, mu_sq_ptr, logZ2_ptr,
    Nk_ptr, mu_acc_ptr, sig_acc_ptr,
    N, K, D,
    stride_xn, stride_xd,
    stride_mk, stride_md,
    stride_ma_k, stride_ma_d,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    K_EXACT: tl.constexpr,
):
    pid = tl.program_id(0)
    n_off = (pid * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    n_mask = n_off < N

    log_Z2 = tl.load(logZ2_ptr + n_off, mask=n_mask, other=0.0)

    # x_sq accumulated across D-chunks.
    x_sq = tl.zeros([BLOCK_N], dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d_off = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        x_bf = tl.load(
            X_ptr + n_off[:, None] * stride_xn + d_off[None, :] * stride_xd,
            mask=n_mask[:, None] & d_mask[None, :], other=0.0,
        )
        xf = x_bf.to(tl.float32)
        x_sq += tl.sum(xf * xf, axis=1)

    for k0 in range(0, K, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)
        if K_EXACT:
            c0 = tl.load(c0_ptr + k_off)
            ish = tl.load(ish_ptr + k_off)
            mu_sq = tl.load(mu_sq_ptr + k_off)
        else:
            k_mask = k_off < K
            c0 = tl.load(c0_ptr + k_off, mask=k_mask, other=float('-inf'))
            ish = tl.load(ish_ptr + k_off, mask=k_mask, other=0.0)
            mu_sq = tl.load(mu_sq_ptr + k_off, mask=k_mask, other=0.0)

        # xmu[n,k] accumulated across D-chunks.
        xmu = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_off < D
            x_bf = tl.load(
                X_ptr + n_off[:, None] * stride_xn + d_off[None, :] * stride_xd,
                mask=n_mask[:, None] & d_mask[None, :], other=0.0,
            )
            if K_EXACT:
                mu_bf = tl.load(
                    mu_ptr + k_off[:, None] * stride_mk + d_off[None, :] * stride_md,
                    mask=d_mask[None, :], other=0.0,
                )
            else:
                mu_bf = tl.load(
                    mu_ptr + k_off[:, None] * stride_mk + d_off[None, :] * stride_md,
                    mask=(k_off < K)[:, None] & d_mask[None, :], other=0.0,
                )
            xmu += tl.dot(x_bf, tl.trans(mu_bf), out_dtype=tl.float32)

        sq = x_sq[:, None] - 2.0 * xmu + mu_sq[None, :]

        ll2 = (c0[None, :] - ish[None, :] * x_sq[:, None]
               + (2.0 * ish[None, :]) * xmu)
        if K_EXACT:
            ll2 = tl.where(n_mask[:, None], ll2, float('-inf'))
        else:
            ll2 = tl.where((k_off < K)[None, :] & n_mask[:, None], ll2, float('-inf'))

        r = tl.exp2(ll2 - log_Z2[:, None])   # [BLOCK_N, BLOCK_K]

        nk_block = tl.sum(r, axis=0)
        sig_block = tl.sum(r * sq, axis=0)
        if K_EXACT:
            tl.atomic_add(Nk_ptr + k_off, nk_block)
            tl.atomic_add(sig_acc_ptr + k_off, sig_block)
        else:
            k_mask = k_off < K
            tl.atomic_add(Nk_ptr + k_off, nk_block, mask=k_mask)
            tl.atomic_add(sig_acc_ptr + k_off, sig_block, mask=k_mask)

        # mu_block[k,d] = sum_n r[n,k] * x[n,d], computed per D-chunk so the
        # (BLOCK_K x BLOCK_D_TILE) result tile stays small in SRAM.
        # NOTE: this accumulation is done in FP32 (r and x kept fp32, TF32 matmul)
        # rather than BF16. At high D the mu_acc reduction spans many more terms,
        # and BF16 r/x pushes the normalized error over the 5e-3 tolerance
        # (~9e-3 at D=768). Keeping this dot in fp32 restores correctness at high
        # D; the log-likelihood matmul above stays BF16 for speed (it feeds a
        # log-sum-exp that is far less sensitive).
        r_f32 = r.to(tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_off < D
            x_f32 = tl.load(
                X_ptr + n_off[:, None] * stride_xn + d_off[None, :] * stride_xd,
                mask=n_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            mu_block = tl.dot(tl.trans(r_f32), x_f32, out_dtype=tl.float32, allow_tf32=True)
            if K_EXACT:
                tl.atomic_add(
                    mu_acc_ptr + k_off[:, None] * stride_ma_k + d_off[None, :] * stride_ma_d,
                    mu_block,
                    mask=d_mask[None, :],
                )
            else:
                tl.atomic_add(
                    mu_acc_ptr + k_off[:, None] * stride_ma_k + d_off[None, :] * stride_ma_d,
                    mu_block,
                    mask=(k_off < K)[:, None] & d_mask[None, :],
                )


# ---------------------------------------------------------------------------
# Public entry point — same signature as flash_gmm_h100.py (DO NOT RENAME)
# ---------------------------------------------------------------------------

_LOG_2PI = 1.8378770664093453
_LOG2_E = 1.4426950408889634   # 1 / ln(2)


def flash_gmm_estep(
    X: torch.Tensor,
    mu: torch.Tensor,
    log_sigma_sq: torch.Tensor,
    log_pi: torch.Tensor,
):
    """Compute the GMM E-step sufficient statistics on GPU, with D-tiling so the
    kernel supports high embedding dimensions (D up to 1024+) without exceeding
    per-SM shared memory.

    Returns (logZ, Nk, mu_acc, sig_acc).
    """
    N, D = X.shape
    K = mu.shape[0]
    assert X.is_cuda and mu.is_cuda

    # D-tile is a fixed small constant; unlike the untiled kernel we do NOT pad
    # D up to a power of two. The kernel masks the tail chunk when D is not a
    # multiple of BLOCK_D.
    BLOCK_D = _BLOCK_D_TILE

    # Pre-cast X and mu to BF16 on host (unpadded — the kernel masks the D tail).
    X_bf = X.to(torch.bfloat16).contiguous()
    mu_bf = mu.to(torch.bfloat16).contiguous()

    # Per-K constants in log2 space (same as flash_gmm_h100.py):
    inv_s = torch.exp(-log_sigma_sq)
    mu_sq = (mu * mu).sum(dim=1)                                       # [K]
    ish = (0.5 * inv_s * _LOG2_E).contiguous()                         # [K]
    c0 = ((log_pi - 0.5 * D * (_LOG_2PI + log_sigma_sq)) * _LOG2_E
          - ish * mu_sq).contiguous()                                  # [K]
    mu_sq = mu_sq.contiguous()

    logZ2 = torch.empty(N, device=X.device, dtype=torch.float32)
    Nk = torch.zeros(K, device=X.device, dtype=torch.float32)
    mu_acc = torch.zeros(K, D, device=X.device, dtype=torch.float32)
    sig_acc = torch.zeros(K, device=X.device, dtype=torch.float32)

    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)

    K_EXACT = (K % 256 == 0)

    _gmm_lse_kernel[grid](
        X_bf, mu_bf, c0, ish, logZ2,
        N, K, D,
        X_bf.stride(0), X_bf.stride(1),
        mu_bf.stride(0), mu_bf.stride(1),
        BLOCK_D=BLOCK_D, K_EXACT=K_EXACT,
    )

    _gmm_atomic_accum[grid](
        X_bf, mu_bf, c0, ish, mu_sq, logZ2,
        Nk, mu_acc, sig_acc,
        N, K, D,
        X_bf.stride(0), X_bf.stride(1),
        mu_bf.stride(0), mu_bf.stride(1),
        mu_acc.stride(0), mu_acc.stride(1),
        BLOCK_D=BLOCK_D, K_EXACT=K_EXACT,
    )

    logZ = logZ2 * (1.0 / _LOG2_E)
    return logZ, Nk, mu_acc, sig_acc


def flash_gmm_mstep(Nk, mu_acc, sig_acc, mu_in, D, eps=1e-10, var_floor=1e-6):
    """
    M-step from the E-step's sufficient statistics.

    mu_in is the mu that was passed to flash_gmm_estep. sig_acc is the spread
    about it, so the mean shift is subtracted to get the variance about the
    updated means:
        sum_i r_ik ||x_i - mu_new||^2 = sig_acc - Nk ||mu_new - mu_in||^2

    Returns (mu, log_sigma_sq, log_pi).
    """
    Nk_safe = Nk.clamp(min=eps)
    log_pi  = torch.log(Nk / Nk.sum())
    mu_new  = mu_acc / Nk_safe[:, None]

    shift = ((mu_new - mu_in) ** 2).sum(1)
    var = ((sig_acc - Nk_safe * shift) / (D * Nk_safe)).clamp(min=var_floor)

    return mu_new, torch.log(var), log_pi
