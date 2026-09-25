"""Router modules of every experiment: the standard router (MoE) and the low-rank router (MoRE).

Usage:
    from router_kernel.router import DenseRouter, LowRankRouter
    router = LowRankRouter(hidden_size=h, num_experts=M, r=64)    # MoRE, training kernel
    router = DenseRouter(hidden_size=h, num_experts=M)            # MoE
    weights, top_idxs, aux_loss = router(x, k)                    # x: (N, h)
    y = glu_mlp(x, weights, top_idxs)                             # scattermoe.mlp.GLUMLP
    loss = lm_loss + 0.001 * aux_loss                             # coefficient of the paper

Both routers return
    weights    (N, k)  softmax over the k selected logits (renormalized top-k weights)
    top_idxs   (N, k)  int32 expert indices
    aux_loss   scalar  Switch load-balancing loss M * sum_i f_i p_i. f_i is the share of
                       the N*k routing slots that go to expert i (no gradient), and p_i is
                       the mean over tokens of the softmax probability of expert i over
                       all M experts.

Implementations, chosen with `impl`:
    DenseRouter    "unfused"       logits = x W^T in cuBLAS, softmax over all M, top-k.
                                   Used for every MoE model of the paper.
                   "fused_topk"    inference only: matmul and top-k in one kernel
                                   (router_kernel/inference/fused_matmul_topk.py).
    LowRankRouter  "fused_switch"  training: z = x R_2^T in cuBLAS, then the fused
                                   Switch kernel in bf16 (router_kernel/training/).
                                   Used for every MoRE training run of the paper.
                   "fused_topk"    inference only: both matmuls and the top-k in one
                                   kernel (router_kernel/inference/fused_low_rank_topk.py).
                   "unfused"       reference: logits = (x R_2^T) R_1^T in cuBLAS,
                                   softmax over all M, top-k. Needed for ranks that are
                                   not a power of two or are below 16.

The "fused_topk" implementations form no softmax over all M experts, so they return
aux_loss = 0 and have no backward. They select the same experts as the training paths,
apart from bf16 rounding on near-ties.

Parameter names match the checkpoints: DenseRouter.gate is nn.Linear(h, M), and
LowRankRouter.gate is nn.Sequential(nn.Linear(h, r), nn.Linear(r, M)), so gate[0].weight
is R_2 with shape (r, h) and gate[1].weight is R_1 with shape (M, r). The kernels call
them W1 = R_2 and W2 = R_1.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from router_kernel.inference.fused_low_rank_topk import fused_low_rank_topk
from router_kernel.inference.fused_matmul_topk import fused_matmul_topk
from router_kernel.training.fused_switch_router import fused_switch_topk


def switch_loss_from_psum(top_idxs: torch.Tensor, psum: torch.Tensor, k: int,
                          num_experts: int) -> torch.Tensor:
    """M * sum_i f_i p_i with p_i = psum_i / N. f_i is detached."""
    N = top_idxs.shape[0]
    counts = torch.bincount(top_idxs.reshape(-1).long(), minlength=num_experts)
    f = (counts.float() / (N * k)).detach()
    return num_experts * (f * (psum / N)).sum()


def _check_inference(*tensors: torch.Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError(
            "impl='fused_topk' is an inference kernel without a backward. Run it under "
            "torch.no_grad(), or train with the default implementation.")


class DenseRouter(nn.Module):
    """Standard top-k router with a full-rank (M, h) table."""

    def __init__(self, hidden_size: int, num_experts: int, sigma: float = 0.02,
                 impl: str = "unfused"):
        super().__init__()
        if impl not in ("unfused", "fused_topk"):
            raise ValueError(f"DenseRouter impl must be 'unfused' or 'fused_topk'; got {impl!r}")
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.num_experts = num_experts
        self.impl = impl
        nn.init.normal_(self.gate.weight, mean=0.0, std=sigma)

    def forward(self, hidden_states: torch.Tensor, k: int):
        x = hidden_states.view(-1, hidden_states.shape[-1])
        M = self.num_experts

        if self.impl == "fused_topk":
            _check_inference(x, self.gate.weight)
            top_vals, top_idxs = fused_matmul_topk(x, self.gate.weight, k)
            weights = F.softmax(top_vals.float(), dim=-1).to(x.dtype)
            return weights, top_idxs, x.new_zeros((), dtype=torch.float32)

        full_logits = x @ self.gate.weight.T                      # (N, M)
        full_probs = F.softmax(full_logits.float(), dim=-1)       # (N, M), fp32
        _, top_idxs = torch.topk(full_probs, k, dim=-1)
        top_idxs = top_idxs.to(torch.int32)
        N = top_idxs.shape[0]

        top_logits = full_logits.gather(1, top_idxs.long()).float()
        weights = F.softmax(top_logits, dim=-1).to(x.dtype)

        counts = torch.bincount(top_idxs.reshape(-1).long(), minlength=M)
        f = (counts.float() / (N * k)).detach()
        aux_loss = M * (f * full_probs.mean(dim=0)).sum()
        return weights, top_idxs, aux_loss


class LowRankRouter(nn.Module):
    """Low-rank router: logits = R_1 R_2 x with R_2 (r, h) and R_1 (M, r)."""

    def __init__(self, hidden_size: int, num_experts: int, r: int, sigma: float = 0.02,
                 router_init: str = "special_init", impl: str = "fused_switch"):
        super().__init__()
        if impl not in ("fused_switch", "fused_topk", "unfused"):
            raise ValueError("LowRankRouter impl must be 'fused_switch', 'fused_topk' or "
                             f"'unfused'; got {impl!r}")
        if impl != "unfused" and (r < 16 or r & (r - 1)):
            raise ValueError(f"the fused kernels need r to be a power of two and >= 16; "
                             f"got r={r}. Use impl='unfused'.")
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.impl = impl
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, r, bias=False),    # R_2
            nn.Linear(r, num_experts, bias=False),    # R_1
        )
        if router_init == "special_init":
            # Variance matching (paper, Appendix "Router initialization"): each factor
            # entry ~ N(0, sqrt(sigma) / r^(1/4)), so the logits have the variance of a
            # standard router initialized with N(0, sigma).
            std = math.sqrt(sigma) / (r ** 0.25)
        elif router_init == "standard_init":
            std = sigma
        else:
            raise ValueError(f"router_init must be 'special_init' or 'standard_init'; got {router_init!r}")
        nn.init.normal_(self.gate[0].weight, mean=0.0, std=std)
        nn.init.normal_(self.gate[1].weight, mean=0.0, std=std)

    def forward(self, hidden_states: torch.Tensor, k: int):
        x = hidden_states.view(-1, hidden_states.shape[-1])
        W1 = self.gate[0].weight      # R_2, (r, h)
        W2 = self.gate[1].weight      # R_1, (M, r)
        M = self.num_experts

        if self.impl == "fused_switch":
            # z in the dtype of x (fp32 under bf16 autocast with fp32 master weights),
            # then z and R_1 in bf16 for the kernel. psum, m and Z stay fp32 inside it.
            with torch.amp.autocast("cuda", enabled=False):
                z = x @ W1.T
            top_vals, top_idxs, psum = fused_switch_topk(
                z.to(torch.bfloat16), W2.to(torch.bfloat16), k)
            # The softmax over the k selected logits equals the renormalized top-k
            # probabilities: the per-token denominator cancels.
            weights = F.softmax(top_vals.float(), dim=-1).to(x.dtype)
            return weights, top_idxs, switch_loss_from_psum(top_idxs, psum, k, M)

        if self.impl == "fused_topk":
            _check_inference(x, W1, W2)
            top_vals, top_idxs = fused_low_rank_topk(x, W1, W2, k)
            weights = F.softmax(top_vals.float(), dim=-1).to(x.dtype)
            return weights, top_idxs, x.new_zeros((), dtype=torch.float32)

        full_logits = self.gate(x)                                # (N, M)
        top_vals, top_idxs = torch.topk(full_logits, k, dim=-1)
        top_idxs = top_idxs.to(torch.int32)
        N = top_idxs.shape[0]
        weights = F.softmax(top_vals.float(), dim=-1).to(x.dtype)
        full_probs = F.softmax(full_logits.float(), dim=-1)
        counts = torch.bincount(top_idxs.reshape(-1).long(), minlength=M)
        f = (counts.float() / (N * k)).detach()
        aux_loss = M * (f * full_probs.mean(dim=0)).sum()
        return weights, top_idxs, aux_loss
