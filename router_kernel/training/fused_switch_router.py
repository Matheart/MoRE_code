"""MoRE router for training: fused top-k plus the Switch load-balancing statistic.

Usage:
    from router_kernel.training.fused_switch_router import fused_switch_topk
    z = x @ W1.T                                          # cuBLAS, (N, r)
    top_vals, top_idxs, psum = fused_switch_topk(z.bfloat16(), W2.bfloat16(), k)
    f = torch.bincount(top_idxs.flatten().long(), minlength=M).float() / (N * k)
    switch_loss = M * (f * psum / N).sum()                # f carries no gradient
    weights = torch.softmax(top_vals.float(), dim=-1)     # combine weights over the k

Shapes: z = x R_2^T is (N, r) and W2 = R_1 is (M, r). The router in
router_kernel/router.py (LowRankRouter, impl "fused_switch") makes exactly these calls,
with z and W2 cast to bf16, and that is the configuration of every MoRE training run in
the paper.

The Switch loss needs psum_i = sum_n softmax(l_n)_i, the softmax of every token over
ALL M experts summed over tokens. A tiled kernel cannot form it in the same sweep as the
top-k, because the softmax denominator of a token is final only after its last expert
tile. The forward therefore sweeps the experts twice (paper Figure 13, "Fused low-rank
router for training"), and never materializes an (N, M) tensor:

  sweep 1  y = z W2_tile^T; a running top-k buffer as in the inference kernel, and the
           online-softmax state (running max m_n and normalizer Z_n) of every token.
  sweep 2  recompute y, form p = exp(y - m_n) / Z_n with the final m_n and Z_n, and add
           its column sums into psum with atomic adds.

Outputs are top_vals, top_idxs (N, k) and psum (M,) in fp32. m_n and Z_n are saved for
the backward.

The backward takes the gradients of the top-k values (sparse in M) and of psum (one
number per expert, dense in M). It recomputes the logits from z, W2, m_n and Z_n and
never stores them:

  _bwd_z   token-parallel: g_n = sum_i pbar_i P_ni, then the logit gradient
           ybar = P (pbar - g) plus the top-k gradient scattered to its k columns,
           contracted with W2 into grad_z. No atomics.
  _bwd_w   expert-parallel: each program owns a slice of grad_W2 and loops over a share
           of the tokens; the partial sums over token shares are added outside.

The gradient to x and W1 = R_2 follows from grad_z through the cuBLAS matmul z = x W1^T
under autograd.

Constraints: r and k must be powers of two (tl.arange), and r >= 16 (tl.dot). Use the
"unfused" router of router_kernel/router.py for other ranks.
"""
import torch
import triton
import triton.language as tl

NEG = tl.constexpr(-1e30)
# exp(v) = exp2(v * log2 e). Triton lowers exp2 to the hardware instruction directly.
LOG2E = tl.constexpr(1.4426950408889634)

# Forward launch configuration, tuned on an A100 at N=65536, M=1792, r=64, k=4.
FWD_WARPS, FWD_STAGES = 4, 1
# fp32 dots in the forward stay exact fp32 (no TF32), so the kernel matches an fp32
# reference. The flag has no effect on bf16 inputs.
FWD_TF32 = False
# Backward tiles depend on the GPU and are chosen from the compute capability:
# (BLOCK_N, BLOCK_M, z-kernel warps, z-kernel stages, W-kernel warps, W-kernel stages).
# The B200 entry is 1.92x faster than the A100 entry on a B200 (geometric mean over
# M = 64..8192 at N=262144, r=64, k=4, bf16). Other GPUs use the A100 entry.
BWD_CFG = {(8, 0): (32, 32, 4, 3, 4, 2),     # A100
           (10, 0): (128, 32, 4, 3, 4, 3)}   # B200


def _bwd_tf32(dtype):
    """TF32 only exists for fp32 operands. Keep it off for fp32 (exact reference) and
    allow it otherwise, where it changes no arithmetic."""
    return dtype is not torch.float32


def _bwd_cfg(device):
    return BWD_CFG.get(torch.cuda.get_device_capability(device), BWD_CFG[(8, 0)])


@triton.jit
def _fwd(Zin, W2, TopV, TopI, PSum, MOut, ZOut,
         N, M,
         sz_n, sz_r, sw_m, sw_r, stv_n, stv_k, sti_n, sti_k,
         R: tl.constexpr, K: tl.constexpr,
         BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
         TF32: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, R)
    nm = offs_n < N

    z = tl.load(Zin + offs_n[:, None] * sz_n + offs_r[None, :] * sz_r,
                mask=nm[:, None], other=0.0)

    topv = tl.full((BLOCK_N, K), NEG, dtype=tl.float32)
    topi = tl.zeros((BLOCK_N, K), dtype=tl.int32)
    m = tl.full((BLOCK_N,), NEG, dtype=tl.float32)
    zd = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # Pass 1: selection and the per-token normalizer.
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mm = offs_m < M
        w2t = tl.load(W2 + offs_r[:, None] * sw_r + offs_m[None, :] * sw_m,
                      mask=mm[None, :], other=0.0)
        y = tl.dot(z, w2t, allow_tf32=TF32)
        y = tl.where(mm[None, :], y, NEG)

        # Online softmax, taken before the top-k merge destroys y.
        mnew = tl.maximum(m, tl.max(y, axis=1))
        zd = zd * tl.exp2((m - mnew) * LOG2E) + tl.sum(tl.exp2((y - mnew[:, None]) * LOG2E), axis=1)
        m = mnew

        for _ in tl.static_range(0, K):
            best = tl.max(y, axis=1)
            bcol = tl.argmax(y, axis=1)
            cur_min = tl.min(topv, axis=1)
            slot = tl.argmin(topv, axis=1)
            repl = (tl.arange(0, K)[None, :] == slot[:, None]) & (best > cur_min)[:, None]
            topv = tl.where(repl, best[:, None], topv)
            topi = tl.where(repl, (m0 + bcol).to(tl.int32)[:, None], topi)
            y = tl.where(tl.arange(0, BLOCK_M)[None, :] == bcol[:, None], NEG, y)

    # Pass 2: normalized column sums; m and Z are still in registers.
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mm = offs_m < M
        w2t = tl.load(W2 + offs_r[:, None] * sw_r + offs_m[None, :] * sw_m,
                      mask=mm[None, :], other=0.0)
        y = tl.dot(z, w2t, allow_tf32=TF32)
        p = tl.exp2((y - m[:, None]) * LOG2E) / zd[:, None]
        p = tl.where(mm[None, :] & nm[:, None], p, 0.0)
        tl.atomic_add(PSum + offs_m, tl.sum(p, axis=0), mask=mm)

    offs_k = tl.arange(0, K)
    tl.store(TopV + offs_n[:, None] * stv_n + offs_k[None, :] * stv_k, topv, mask=nm[:, None])
    tl.store(TopI + offs_n[:, None] * sti_n + offs_k[None, :] * sti_k, topi, mask=nm[:, None])
    tl.store(MOut + offs_n, m, mask=nm)
    tl.store(ZOut + offs_n, zd, mask=nm)


@triton.jit
def _bwd_z(Zin, W2, TopI, GTopV, PBar, MIn, ZIn, GZ, GOut,
           N, M,
           sz_n, sz_r, sw_m, sw_r, sti_n, sti_k, sg_n, sg_k, sgz_n, sgz_r,
           R: tl.constexpr, K: tl.constexpr,
           BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
           TF32: tl.constexpr):
    """Token-parallel half of the backward: g_n and grad_z. No atomics."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, R)
    nm = offs_n < N

    z = tl.load(Zin + offs_n[:, None] * sz_n + offs_r[None, :] * sz_r,
                mask=nm[:, None], other=0.0)
    m = tl.load(MIn + offs_n, mask=nm, other=0.0)
    zd = tl.load(ZIn + offs_n, mask=nm, other=1.0)

    # Pass 1: g_n = sum_i pbar_i P_{n,i}, needs every expert before pass 2 starts.
    g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mm = offs_m < M
        w2t = tl.load(W2 + offs_r[:, None] * sw_r + offs_m[None, :] * sw_m,
                      mask=mm[None, :], other=0.0)
        y = tl.dot(z, w2t, allow_tf32=TF32)
        p = tl.exp2((y - m[:, None]) * LOG2E) / zd[:, None]
        p = tl.where(mm[None, :], p, 0.0)
        pb = tl.load(PBar + offs_m, mask=mm, other=0.0)
        g += tl.sum(p * pb[None, :], axis=1)
    tl.store(GOut + offs_n, g, mask=nm)

    # Pass 2: the logit gradient, contracted into grad_z.
    gz = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mm = offs_m < M
        w2t = tl.load(W2 + offs_r[:, None] * sw_r + offs_m[None, :] * sw_m,
                      mask=mm[None, :], other=0.0)
        y = tl.dot(z, w2t, allow_tf32=TF32)
        p = tl.exp2((y - m[:, None]) * LOG2E) / zd[:, None]
        pb = tl.load(PBar + offs_m, mask=mm, other=0.0)
        ybar = p * (pb[None, :] - g[:, None])
        for jj in tl.static_range(0, K):
            idx = tl.load(TopI + offs_n * sti_n + jj * sti_k, mask=nm, other=-1)
            gv = tl.load(GTopV + offs_n * sg_n + jj * sg_k, mask=nm, other=0.0)
            ybar += tl.where(offs_m[None, :] == idx[:, None], gv[:, None], 0.0)
        ybar = tl.where(mm[None, :] & nm[:, None], ybar, 0.0)
        w2 = tl.load(W2 + offs_m[:, None] * sw_m + offs_r[None, :] * sw_r,
                     mask=mm[:, None], other=0.0)
        gz += tl.dot(ybar.to(w2.dtype), w2, allow_tf32=TF32)

    tl.store(GZ + offs_n[:, None] * sgz_n + offs_r[None, :] * sgz_r, gz, mask=nm[:, None])


@triton.jit
def _bwd_w(Zin, W2, TopI, GTopV, PBar, MIn, ZIn, GIn, GW2,
           N, M,
           sz_n, sz_r, sw_m, sw_r, sti_n, sti_k, sg_n, sg_k, sgw_s,
           R: tl.constexpr, K: tl.constexpr,
           BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, SPLIT: tl.constexpr,
           TF32: tl.constexpr):
    """Expert-parallel half: each program owns one slice of grad_W2, so it
    accumulates in registers and writes once, with no atomics. The expert
    dimension alone gives only M/BLOCK_M programs, far short of the SM count, so
    the token range is split SPLIT ways and the partials are summed outside."""
    pid = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, R)
    mm = offs_m < M

    w2t = tl.load(W2 + offs_r[:, None] * sw_r + offs_m[None, :] * sw_m,
                  mask=mm[None, :], other=0.0)
    pb = tl.load(PBar + offs_m, mask=mm, other=0.0)
    acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)

    for n0 in range(pid_s * BLOCK_N, N, SPLIT * BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        nm = offs_n < N
        z = tl.load(Zin + offs_n[:, None] * sz_n + offs_r[None, :] * sz_r,
                    mask=nm[:, None], other=0.0)
        m = tl.load(MIn + offs_n, mask=nm, other=0.0)
        zd = tl.load(ZIn + offs_n, mask=nm, other=1.0)
        g = tl.load(GIn + offs_n, mask=nm, other=0.0)

        y = tl.dot(z, w2t, allow_tf32=TF32)
        p = tl.exp2((y - m[:, None]) * LOG2E) / zd[:, None]
        ybar = p * (pb[None, :] - g[:, None])
        for jj in tl.static_range(0, K):
            idx = tl.load(TopI + offs_n * sti_n + jj * sti_k, mask=nm, other=-1)
            gv = tl.load(GTopV + offs_n * sg_n + jj * sg_k, mask=nm, other=0.0)
            ybar += tl.where(offs_m[None, :] == idx[:, None], gv[:, None], 0.0)
        ybar = tl.where(mm[None, :] & nm[:, None], ybar, 0.0)
        acc += tl.dot(tl.trans(ybar.to(z.dtype)), z, allow_tf32=TF32)

    tl.store(GW2 + pid_s * sgw_s + offs_m[:, None] * sw_m + offs_r[None, :] * sw_r,
             acc, mask=mm[:, None])


class FusedSwitchTopK(torch.autograd.Function):
    """topk(z W2^T) and psum = sum_n softmax(z W2^T)_n, without an (N, M) tensor."""

    @staticmethod
    def forward(ctx, z, W2, k, block_n=64, block_m=64):
        N, R = z.shape
        M = W2.shape[0]
        z = z.contiguous()
        W2 = W2.contiguous().to(z.dtype)
        topv = torch.empty(N, k, device=z.device, dtype=z.dtype)
        topi = torch.empty(N, k, device=z.device, dtype=torch.int32)
        psum = torch.zeros(M, device=z.device, dtype=torch.float32)
        m = torch.empty(N, device=z.device, dtype=torch.float32)
        zd = torch.empty(N, device=z.device, dtype=torch.float32)
        grid = (triton.cdiv(N, block_n),)
        _fwd[grid](z, W2, topv, topi, psum, m, zd, N, M,
                   z.stride(0), z.stride(1), W2.stride(0), W2.stride(1),
                   topv.stride(0), topv.stride(1), topi.stride(0), topi.stride(1),
                   R=R, K=k, BLOCK_N=block_n, BLOCK_M=block_m, TF32=FWD_TF32,
                   num_warps=FWD_WARPS, num_stages=FWD_STAGES)
        ctx.save_for_backward(z, W2, topi, m, zd)
        ctx.cfg = (k, block_n, block_m)
        return topv, topi, psum

    @staticmethod
    def backward(ctx, g_topv, _g_topi, g_psum):
        z, W2, topi, m, zd = ctx.saved_tensors
        k, _, _ = ctx.cfg
        # The backward recomputes from z, W2, m, Z and topi, so its tiling is
        # independent of the forward's and is tuned separately.
        block_n, block_m, zw, zs, ww, ws = _bwd_cfg(z.device)
        N, R = z.shape
        M = W2.shape[0]
        g_topv = g_topv.contiguous().float()
        g_psum = (torch.zeros(M, device=z.device, dtype=torch.float32)
                  if g_psum is None else g_psum.contiguous().float())
        gz = torch.empty_like(z)
        split = max(1, min(32, triton.cdiv(N, block_n)))
        gW2p = torch.zeros(split, M, R, device=z.device, dtype=torch.float32)
        g = torch.empty(N, device=z.device, dtype=torch.float32)
        _bwd_z[(triton.cdiv(N, block_n),)](
            z, W2, topi, g_topv, g_psum, m, zd, gz, g, N, M,
            z.stride(0), z.stride(1), W2.stride(0), W2.stride(1),
            topi.stride(0), topi.stride(1), g_topv.stride(0), g_topv.stride(1),
            gz.stride(0), gz.stride(1),
            R=R, K=k, BLOCK_N=block_n, BLOCK_M=block_m, TF32=_bwd_tf32(z.dtype),
            num_warps=zw, num_stages=zs)
        _bwd_w[(triton.cdiv(M, block_m), split)](
            z, W2, topi, g_topv, g_psum, m, zd, g, gW2p, N, M,
            z.stride(0), z.stride(1), gW2p.stride(1), gW2p.stride(2),
            topi.stride(0), topi.stride(1), g_topv.stride(0), g_topv.stride(1),
            gW2p.stride(0),
            R=R, K=k, BLOCK_N=block_n, BLOCK_M=block_m, SPLIT=split,
            TF32=_bwd_tf32(z.dtype), num_warps=ww, num_stages=ws)
        return gz, gW2p.sum(0).to(W2.dtype), None, None, None


def fused_switch_topk(z, W2, k, block_n=64, block_m=64):
    """Differentiable (top_vals, top_idxs, psum) of the logits z @ W2^T."""
    return FusedSwitchTopK.apply(z, W2, k, block_n, block_m)


def switch_topk_reference(z, W2, k):
    """The same three outputs computed the unfused way, with the (N, M) logits in HBM.
    For tests only."""
    logits = z @ W2.T
    topv, topi = torch.topk(logits, k, dim=-1)
    psum = torch.softmax(logits, dim=-1).sum(0)
    return topv, topi.to(torch.int32), psum
