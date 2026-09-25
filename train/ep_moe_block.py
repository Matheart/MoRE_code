"""Expert-parallel MoE block used to train the MoE-1024 / MoRE-8192 pair of Table 1.

Usage (inside train/train_fineweb_mix_ep.py, one process per GPU):
    block = EPScatterMoEBlock(config, rank=rank, ep_size=world, low_rank=True, r=64,
                              lb_shards=world, seed=seed + 1000 * (layer + 1))
    out, _ = block(hidden_states)          # (b, l, h) -> (b, l, h), this rank's sequences
    aux = block._aux_loss                  # Switch loss of this rank's tokens, divided by E

Each of the E ranks holds its own B/E sequences and M/E of the experts. The router is
replicated. One forward pass of the block:

    x_loc (N/E, h)  this rank's tokens
      -> router on x_loc            -> top-k weights and indices of this rank's tokens
      -> all-gather x, weights, ids -> the whole batch on every rank
      -> keep the pairs whose expert lives on this rank
      -> local SwiGLU experts       -> partial output for all N tokens
      -> reduce-scatter             -> out_loc (N/E, h)

Routing the local tokens before the all-gather ("local routing") runs the router once
per token, and makes the Switch loss of each rank exactly the per-GPU loss of data
parallel training. The routing decision is per token, so it is the same on every rank.

Rules the training loop must follow (all implemented in train_fineweb_mix_ep.py):
  1. Expert gradients are NOT synchronized: each rank owns its experts, and after the
     all-gather they see every token, so their gradient is already complete.
  2. Router and all other replicated gradients are all-reduced with SUM: each rank holds
     the part of the router gradient that flows through its own experts.
  3. The balancing loss is divided by E here, so the SUM all-reduce averages it.
  4. Gradient clipping uses the global norm over all ranks (ep_clip_grad_norm).

Initialization does not depend on E: the router is built under a fixed seed, and every
rank draws the full (M, ...) expert tensors from one seeded generator and keeps its
slice. With ep_size = 1 the block routes lb_shards token chunks separately and averages
their losses, which reproduces the E-GPU objective on one GPU.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from router_kernel.router import DenseRouter, LowRankRouter
from scattermoe.mlp import GLUMLP


class _AllGatherTokens(torch.autograd.Function):
    """Forward: all-gather token shards. Backward: reduce-scatter the gradients."""

    @staticmethod
    def forward(ctx, x_loc: torch.Tensor, world: int):
        ctx.world = world
        x_loc = x_loc.contiguous()
        full = torch.empty(x_loc.shape[0] * world, x_loc.shape[1],
                           device=x_loc.device, dtype=x_loc.dtype)
        dist.all_gather_into_tensor(full, x_loc)
        return full

    @staticmethod
    def backward(ctx, grad_full: torch.Tensor):
        grad_full = grad_full.contiguous()
        grad_loc = torch.empty(grad_full.shape[0] // ctx.world, grad_full.shape[1],
                               device=grad_full.device, dtype=grad_full.dtype)
        dist.reduce_scatter_tensor(grad_loc, grad_full, op=dist.ReduceOp.SUM)
        return grad_loc, None


class _ReduceScatterOut(torch.autograd.Function):
    """Forward: sum partial outputs and keep this rank's rows. Backward: all-gather."""

    @staticmethod
    def forward(ctx, partial: torch.Tensor, world: int):
        ctx.world = world
        partial = partial.contiguous()
        out_loc = torch.empty(partial.shape[0] // world, partial.shape[1],
                              device=partial.device, dtype=partial.dtype)
        dist.reduce_scatter_tensor(out_loc, partial, op=dist.ReduceOp.SUM)
        return out_loc

    @staticmethod
    def backward(ctx, grad_loc: torch.Tensor):
        grad_loc = grad_loc.contiguous()
        grad_full = torch.empty(grad_loc.shape[0] * ctx.world, grad_loc.shape[1],
                                device=grad_loc.device, dtype=grad_loc.dtype)
        dist.all_gather_into_tensor(grad_full, grad_loc)
        return grad_full, None


class _AllGatherIndices(torch.autograd.Function):
    """All-gather integer routing decisions. Nothing to differentiate."""

    @staticmethod
    def forward(ctx, idx_loc: torch.Tensor, world: int):
        idx_loc = idx_loc.contiguous()
        full = torch.empty(idx_loc.shape[0] * world, idx_loc.shape[1],
                           device=idx_loc.device, dtype=idx_loc.dtype)
        dist.all_gather_into_tensor(full, idx_loc)
        ctx.mark_non_differentiable(full)
        return full

    @staticmethod
    def backward(ctx, grad_full):
        return None, None


class EPScatterMoEBlock(nn.Module):
    """ScatterMoE block with sharded experts, a replicated router and local routing."""

    def __init__(self, config, rank: int, ep_size: int, *, low_rank: bool = False,
                 r: int = 64, router_init: str = "special_init",
                 lowrank_impl: str = "fused_switch", lb_shards: int | None = None,
                 seed: int = 1234):
        super().__init__()
        M = config.num_local_experts
        assert M % ep_size == 0, f"num_experts {M} not divisible by ep_size {ep_size}"
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = M
        self.top_k = config.num_experts_per_tok
        self.rank, self.ep_size = rank, ep_size
        self.M_loc = M // ep_size
        self.lo = rank * self.M_loc
        self.lb_shards = lb_shards or ep_size

        # Replicated router, built under a seeded forked RNG: identical on every rank.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if low_rank:
                self.gate = LowRankRouter(self.hidden_dim, M, r, router_init=router_init,
                                          impl=lowrank_impl)
            else:
                self.gate = DenseRouter(self.hidden_dim, M)

        # This rank's experts. top_k=1: the MLP receives already selected (token, expert) pairs.
        self.moe_mlp = GLUMLP(input_size=self.hidden_dim, hidden_size=self.ffn_dim,
                              num_experts=self.M_loc, top_k=1)
        self._init_experts(seed)
        self._aux_loss = None

    def _init_experts(self, seed: int) -> None:
        """Draw the full-M expert weights with ScatterMoE's N(0, 0.02) and keep this slice."""
        dev = self.moe_mlp.experts.weight.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        M, s, h = self.num_experts, self.ffn_dim, self.hidden_dim
        lo, hi = self.lo, self.lo + self.M_loc
        with torch.no_grad():
            w13 = torch.randn(M, 2 * s, h, generator=gen, device=dev, dtype=torch.float32) * 0.02
            self.moe_mlp.experts.weight.copy_(w13[lo:hi])
            del w13
            w2 = torch.randn(M, h, s, generator=gen, device=dev, dtype=torch.float32) * 0.02
            self.moe_mlp.output_experts.weight.copy_(w2[lo:hi])
            del w2

    def _route_chunked(self, x: torch.Tensor):
        """One GPU: route lb_shards chunks separately and average their balancing losses."""
        S = self.lb_shards
        if S <= 1:
            weights, top_idxs, aux = self.gate(x, self.top_k)
            return weights, top_idxs, aux / self.ep_size
        assert x.shape[0] % S == 0, f"{x.shape[0]} tokens do not split into {S} shards"
        ws, ids, auxes = [], [], []
        for xs in x.chunk(S, dim=0):
            w, i, a = self.gate(xs, self.top_k)
            ws.append(w)
            ids.append(i)
            auxes.append(a)
        return torch.cat(ws), torch.cat(ids), torch.stack(auxes).mean() / self.ep_size

    def _route_local(self, x_loc: torch.Tensor):
        """Route this rank's tokens, then share the decisions with every rank."""
        if self.ep_size == 1:
            return self._route_chunked(x_loc)
        weights_loc, idx_loc, aux = self.gate(x_loc, self.top_k)
        return (_AllGatherTokens.apply(weights_loc.contiguous(), self.ep_size),
                _AllGatherIndices.apply(idx_loc, self.ep_size),
                aux / self.ep_size)

    def forward(self, hidden_states: torch.Tensor):
        b, l, h = hidden_states.shape
        x_loc = hidden_states.view(-1, h)
        weights, top_idxs, aux = self._route_local(x_loc)
        x = x_loc if self.ep_size == 1 else _AllGatherTokens.apply(x_loc, self.ep_size)

        # Keep the (token, expert) pairs whose expert lives on this rank.
        local_e = top_idxs.reshape(-1).long() - self.lo
        keep = ((local_e >= 0) & (local_e < self.M_loc)).nonzero(as_tuple=True)[0]
        token_ids = keep // self.top_k
        e_loc = local_e[keep].to(torch.int32)
        g_sel = weights.reshape(-1)[keep]

        # Ungated expert outputs, then the combine weight as an elementwise product.
        y_sel = self.moe_mlp(x.index_select(0, token_ids), None, e_loc.unsqueeze(1))
        y_sel = y_sel * g_sel.unsqueeze(1).to(y_sel.dtype)
        partial = torch.zeros(x.shape[0], self.hidden_dim, device=x.device, dtype=y_sel.dtype)
        partial = partial.index_add_(0, token_ids, y_sel)

        out = partial if self.ep_size == 1 else _ReduceScatterOut.apply(partial, self.ep_size)
        self._aux_loss = aux
        return out.view(b, l, h), None
