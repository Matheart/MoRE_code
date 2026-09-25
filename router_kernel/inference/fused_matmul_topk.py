"""Fused matmul + top-k: topk(A @ W^T) in one kernel, without writing the (N, M) scores.

Usage:
    from router_kernel.inference.fused_matmul_topk import fused_matmul_topk
    z = x @ W1.T                                        # cuBLAS, (N, r)
    top_vals, top_idxs = fused_matmul_topk(z, W2, k)    # second matmul + top-k fused

A is (N, d) and W is (M, d). Returns the (N, k) top-k scores and their int32 indices.

The kernel serves two routers at inference. With A = z = x R_2^T from cuBLAS and W = R_1,
it fuses the second matmul of the low-rank router with the top-k ("Router + TopK (fused)"
in Figure 3, left and middle). With A = x and W the (M, h) table of a standard router, it
fuses the whole standard router (Figure 3, middle, and the fused MoE layer of Figure 3,
right). router_kernel/inference/fused_low_rank_topk.py goes one step further for the
low-rank router and keeps z in on-chip memory as well.

Constraints: k must be a power of two. Both inputs must have the same dtype, because
tl.dot needs identical operand types. This function has no backward.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_dense_topk_fwd(
    X_ptr, W_ptr, TopV_ptr, TopI_ptr,
    N, H, M,
    stride_xn, stride_xh,
    stride_wm, stride_wh,
    stride_tvn, stride_tvk,
    stride_tin, stride_tik,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused dense matmul + top-k: X(N,h) @ W^T(h,M) + topk, never writes (N,M)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    NEG_INF: tl.constexpr = -1e30
    CANDS: tl.constexpr = K

    top_vals = tl.full((BLOCK_N, K), value=NEG_INF, dtype=tl.float32)
    top_idxs = tl.zeros((BLOCK_N, K), dtype=tl.int32)

    for m_start in range(0, M, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M

        # Accumulate X_tile @ W^T_tile over H tiles
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for h_start in range(0, H, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            x_tile = tl.load(
                X_ptr + offs_n[:, None] * stride_xn + offs_h[None, :] * stride_xh,
                mask=n_mask[:, None] & (offs_h[None, :] < H),
                other=0.0,
            )
            # W is (M, H), we want W^T tile: (BLOCK_H, BLOCK_M)
            # Load as W[offs_m, offs_h] then transpose via load order
            wt_tile = tl.load(
                W_ptr + offs_h[:, None] * stride_wh + offs_m[None, :] * stride_wm,
                mask=(offs_h[:, None] < H) & m_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(x_tile, wt_tile)

        acc = tl.where(m_mask[None, :], acc, NEG_INF)

        # Extract top-K candidates via repeated argmax + mask-out
        for _c in tl.static_range(0, CANDS):
            best_val = tl.max(acc, axis=1)
            best_col = tl.argmax(acc, axis=1)

            cur_min = tl.min(top_vals, axis=1)
            better = best_val > cur_min
            min_slot = tl.argmin(top_vals, axis=1)
            slot_match = tl.arange(0, K)[None, :] == min_slot[:, None]
            replace = slot_match & better[:, None]

            col_idx = (m_start + best_col).to(tl.int32)
            top_vals = tl.where(replace, best_val[:, None], top_vals)
            top_idxs = tl.where(replace, col_idx[:, None], top_idxs)

            cand_col_mask = tl.arange(0, BLOCK_M)[None, :] == best_col[:, None]
            acc = tl.where(cand_col_mask, NEG_INF, acc)

    offs_k = tl.arange(0, K)
    tl.store(
        TopV_ptr + offs_n[:, None] * stride_tvn + offs_k[None, :] * stride_tvk,
        top_vals.to(tl.bfloat16),
        mask=n_mask[:, None],
    )
    tl.store(
        TopI_ptr + offs_n[:, None] * stride_tin + offs_k[None, :] * stride_tik,
        top_idxs,
        mask=n_mask[:, None],
    )


def fused_matmul_topk(
    a: torch.Tensor, W: torch.Tensor, k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """topk(a @ W^T, k) in one kernel. W is (M, d). Returns (top_vals, top_idxs)."""
    N, H = a.shape
    M = W.shape[0]

    top_vals = torch.full((N, k), -1e30, device=a.device, dtype=a.dtype)
    top_idxs = torch.zeros(N, k, device=a.device, dtype=torch.int32)

    BLOCK_M = min(128, triton.next_power_of_2(M))

    grid = (triton.cdiv(N, 128),)
    _fused_dense_topk_fwd[grid](
        a, W, top_vals, top_idxs,
        N, H, M,
        a.stride(0), a.stride(1),
        W.stride(0), W.stride(1),
        top_vals.stride(0), top_vals.stride(1),
        top_idxs.stride(0), top_idxs.stride(1),
        K=k,
        BLOCK_N=128,
        BLOCK_H=min(64, triton.next_power_of_2(H)),
        BLOCK_M=BLOCK_M,
    )
    return top_vals, top_idxs
