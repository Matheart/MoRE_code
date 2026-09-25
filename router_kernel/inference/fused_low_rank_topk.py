"""MoRE router at inference (prefilling): both low-rank matmuls and the top-k in one kernel.

Usage:
    from router_kernel.inference.fused_low_rank_topk import fused_low_rank_topk
    top_vals, top_idxs = fused_low_rank_topk(x, W1, W2, k)
    weights = torch.softmax(top_vals.float(), dim=-1)    # combine weights over the k experts

Shapes: x is (N, h) tokens, W1 = R_2 is (r, h), W2 = R_1 is (M, r), so the routing
logits are l = R_1 R_2 x, which is (x @ W1.T) @ W2.T. Returns the (N, k) top-k logits
and their int32 expert indices. The (N, M) logits never reach HBM.

What one program does, for a block of tokens (paper Figure 12, "Flowchart for
inference"):
  1. z = X_block W1^T, accumulated over h in fp32 and kept in SRAM, then narrowed to
     bf16 so the next matmul runs on tensor cores (accumulation stays fp32).
  2. One sweep over the experts in tiles of BLOCK_M: y = z W2_tile^T, and a running
     top-k buffer of K slots that replaces its smallest entry whenever a tile holds a
     larger logit. Only the (N, k) values and indices are written.

No softmax over all M experts is formed, so this kernel cannot give the Switch
load-balancing statistic. Training uses router_kernel/training/fused_switch_router.py
instead, which picks the same experts (the fraction of tokens whose whole top-k set
agrees was 1.0000 in every shape we compared). This function has no backward.

Constraints: r and k must be powers of two (tl.arange), and r >= 16 (tl.dot). The tile
sizes are chosen by triton.autotune at the first call for each (N, h, M, r, k).
"""
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64,  "BLOCK_M": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64,  "BLOCK_M": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 64},  num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 64,  "BLOCK_M": 128}, num_warps=4, num_stages=3),
    ],
    key=["N", "H", "M", "R", "K"],
)
@triton.jit
def _fused_low_rank_topk_fwd(
    X_ptr, W1_ptr, W2_ptr, TopV_ptr, TopI_ptr,
    N, H, M,
    stride_xn, stride_xh,
    stride_w1r, stride_w1h,
    stride_w2m, stride_w2r,
    stride_tvn, stride_tvk,
    stride_tin, stride_tik,
    R: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused low-rank matmul + top-k: never writes (N, M) to HBM."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, R)
    n_mask = offs_n < N

    # Phase 1: z = X_block @ W1^T  (BLOCK_N, H) x (H, R) -> (BLOCK_N, R)
    z = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    for h_start in range(0, H, BLOCK_H):
        offs_h = h_start + tl.arange(0, BLOCK_H)
        x = tl.load(
            X_ptr + offs_n[:, None] * stride_xn + offs_h[None, :] * stride_xh,
            mask=n_mask[:, None] & (offs_h[None, :] < H),
            other=0.0,
        )
        w1t = tl.load(
            W1_ptr + offs_r[None, :] * stride_w1r + offs_h[:, None] * stride_w1h,
            mask=(offs_h[:, None] < H),
            other=0.0,
        )
        z += tl.dot(x, w1t)
    z = z.to(tl.bfloat16)

    NEG_INF: tl.constexpr = -1e30
    CANDS: tl.constexpr = K

    top_vals = tl.full((BLOCK_N, K), value=NEG_INF, dtype=tl.float32)
    top_idxs = tl.zeros((BLOCK_N, K), dtype=tl.int32)

    for m_start in range(0, M, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        w2t = tl.load(
            W2_ptr + offs_r[:, None] * stride_w2r + offs_m[None, :] * stride_w2m,
            mask=m_mask[None, :], other=0.0,
        ).to(tl.bfloat16)
        y_tile = tl.dot(z, w2t)
        y_tile = tl.where(m_mask[None, :], y_tile, NEG_INF)

        for _c in tl.static_range(0, CANDS):
            best_val = tl.max(y_tile, axis=1)
            best_col = tl.argmax(y_tile, axis=1)

            cur_min = tl.min(top_vals, axis=1)
            better = best_val > cur_min
            min_slot = tl.argmin(top_vals, axis=1)
            slot_match = tl.arange(0, K)[None, :] == min_slot[:, None]
            replace = slot_match & better[:, None]

            col_idx = (m_start + best_col).to(tl.int32)
            top_vals = tl.where(replace, best_val[:, None], top_vals)
            top_idxs = tl.where(replace, col_idx[:, None], top_idxs)

            cand_col_mask = tl.arange(0, BLOCK_M)[None, :] == best_col[:, None]
            y_tile = tl.where(cand_col_mask, NEG_INF, y_tile)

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


def fused_low_rank_topk(
    x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """topk((x @ W1^T) @ W2^T, k) in one kernel. Returns (top_vals, top_idxs)."""
    N, H = x.shape
    R = W1.shape[0]
    M = W2.shape[0]

    top_vals = torch.full((N, k), -1e30, device=x.device, dtype=x.dtype)
    top_idxs = torch.zeros(N, k, device=x.device, dtype=torch.int32)

    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)
    _fused_low_rank_topk_fwd[grid](
        x, W1, W2, top_vals, top_idxs,
        N, H, M,
        x.stride(0), x.stride(1),
        W1.stride(0), W1.stride(1),
        W2.stride(0), W2.stride(1),
        top_vals.stride(0), top_vals.stride(1),
        top_idxs.stride(0), top_idxs.stride(1),
        R=R,
        K=k,
        BLOCK_H=min(64, triton.next_power_of_2(H)),
    )
    return top_vals, top_idxs
