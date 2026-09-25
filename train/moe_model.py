"""The MoE / MoRE Transformer shared by training, evaluation and the wall-clock scripts.

Usage:
    from train.moe_model import build_moe_model, load_safetensors, MoETrainer
    model, config = build_moe_model(
        vocab_size=50257, max_length=1024, hidden_size=512, num_layers=12,
        num_heads=8, num_key_value_heads=2, intermediate_size=56, num_local_experts=1792,
        num_experts_per_tok=4, low_rank=True, r=64, router_aux_loss_coef=0.001)
    out = model(input_ids=ids, labels=ids)   # out.loss = LM loss + coef * mean Switch loss

The model is a Hugging Face Mixtral decoder (RMSNorm, RoPE, grouped-query attention)
whose MoE blocks are replaced by ScatterMoEBlock: a router from router_kernel/router.py
followed by ScatterMoE's SwiGLU experts (scattermoe.mlp.GLUMLP). low_rank=False gives
the MoE baseline with the standard router, low_rank=True gives MoRE.

patch_forward_with_aux_loss adds router_aux_loss_coef times the mean over layers of the
per-layer Switch loss to outputs.loss, in training and in evaluation, as in all runs of
the paper. MoETrainer puts the router parameters in their own optimizer groups, so that
R_1 and R_2 can use their own learning rates.

Run the entry scripts from the repository root, or put the repository root and
<root>/scattermoe on sys.path before importing this module.
"""
import json
from pathlib import Path
from types import MethodType

import torch
import torch.nn as nn
from transformers import MixtralConfig, Trainer

from router_kernel.router import DenseRouter, LowRankRouter
from scattermoe.mlp import GLUMLP


def get_model_config(vocab_size: int, max_length: int, hidden_size: int, num_layers: int,
                     num_heads: int, num_key_value_heads: int, intermediate_size: int,
                     num_local_experts: int, num_experts_per_tok: int,
                     router_aux_loss_coef: float = 0.001, seed: int = 42) -> MixtralConfig:
    """Mixtral configuration used for every model of the paper."""
    return MixtralConfig(
        vocab_size=vocab_size,
        max_position_embeddings=max_length,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        intermediate_size=intermediate_size,
        num_local_experts=num_local_experts,
        num_experts_per_tok=num_experts_per_tok,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        use_cache=False,
        initializer_range=0.02,
        rope_theta=10000.0,
        seed=seed,
        router_aux_loss_coef=router_aux_loss_coef,
        output_router_logits=True,
    )


class ScatterMoEBlock(nn.Module):
    """Router + ScatterMoE SwiGLU experts. Drop-in for MixtralSparseMoeBlock."""

    def __init__(self, config, low_rank: bool = False, r: int = 64,
                 router_init: str = "special_init", dense_impl: str = "unfused",
                 lowrank_impl: str = "fused_switch"):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok

        if low_rank:
            self.gate = LowRankRouter(self.hidden_dim, self.num_experts, r,
                                      router_init=router_init, impl=lowrank_impl)
        else:
            self.gate = DenseRouter(self.hidden_dim, self.num_experts, impl=dense_impl)

        self.moe_mlp = GLUMLP(
            input_size=self.hidden_dim,
            hidden_size=self.ffn_dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
        )
        self._aux_loss = None

    def forward(self, hidden_states: torch.Tensor):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x = hidden_states.view(-1, hidden_dim)
        routing_weights, top_indices, aux_loss = self.gate(x, self.top_k)
        self._aux_loss = aux_loss
        output = self.moe_mlp(x, routing_weights, top_indices)
        return output.view(batch_size, seq_len, hidden_dim), None


def replace_moe_with_scatter(model, config, low_rank: bool = False, r: int = 64,
                             router_init: str = "special_init", dense_impl: str = "unfused",
                             lowrank_impl: str = "fused_switch") -> None:
    """Replace every MixtralSparseMoeBlock of `model` by a ScatterMoEBlock."""
    for layer in model.model.layers:
        layer.block_sparse_moe = ScatterMoEBlock(
            config, low_rank=low_rank, r=r, router_init=router_init,
            dense_impl=dense_impl, lowrank_impl=lowrank_impl)


def patch_forward_with_aux_loss(model) -> None:
    """Add coef * (mean over layers of the Switch loss) to outputs.loss.

    Hugging Face's own Mixtral balancing loss expects router logits, which the
    ScatterMoE blocks do not return, so it is switched off (coefficient 0 in the config,
    output_router_logits=False) and each block's _aux_loss is collected here instead.
    The coefficient is read once, before it is zeroed in the config, so checkpoints
    saved afterwards hold router_aux_loss_coef = 0.
    """
    original_forward = model.forward
    real_coef = model.config.router_aux_loss_coef
    model.config.router_aux_loss_coef = 0
    model.router_aux_loss_coef = 0
    model.config.output_router_logits = False

    def patched_forward(self, *args, **kwargs):
        kwargs["output_router_logits"] = False
        outputs = original_forward(*args, **kwargs)
        aux_losses = [layer.block_sparse_moe._aux_loss for layer in self.model.layers
                      if getattr(layer.block_sparse_moe, "_aux_loss", None) is not None]
        if aux_losses:
            aux_loss = torch.stack(aux_losses).mean()
            if outputs.loss is not None:
                outputs.loss = outputs.loss + real_coef * aux_loss
            outputs.aux_loss = aux_loss
        return outputs

    model.forward = MethodType(patched_forward, model)


def build_moe_model(vocab_size: int, max_length: int, hidden_size: int, num_layers: int,
                    num_heads: int, num_key_value_heads: int, intermediate_size: int,
                    num_local_experts: int, num_experts_per_tok: int,
                    low_rank: bool = False, r: int = 64, router_init: str = "special_init",
                    router_aux_loss_coef: float = 0.001, seed: int = 42,
                    attn_implementation: str | None = None,
                    dense_impl: str = "unfused", lowrank_impl: str = "fused_switch"):
    """Build the Mixtral decoder with ScatterMoE blocks. Returns (model, config)."""
    from transformers import AutoModelForCausalLM

    config = get_model_config(vocab_size, max_length, hidden_size, num_layers, num_heads,
                              num_key_value_heads, intermediate_size, num_local_experts,
                              num_experts_per_tok, router_aux_loss_coef, seed)
    kwargs = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = AutoModelForCausalLM.from_config(config, **kwargs)
    replace_moe_with_scatter(model, config, low_rank=low_rank, r=r, router_init=router_init,
                             dense_impl=dense_impl, lowrank_impl=lowrank_impl)
    patch_forward_with_aux_loss(model)
    return model, config


def load_safetensors(ckpt_dir: str | Path) -> dict[str, torch.Tensor]:
    """State dict of a checkpoint directory, single-file or sharded."""
    from safetensors.torch import load_file
    ckpt_dir = Path(ckpt_dir)
    single = ckpt_dir / "model.safetensors"
    index = ckpt_dir / "model.safetensors.index.json"
    if single.exists():
        return load_file(str(single))
    if index.exists():
        state_dict = {}
        for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
            state_dict.update(load_file(str(ckpt_dir / shard)))
        return state_dict
    raise FileNotFoundError(f"no model.safetensors or model.safetensors.index.json in {ckpt_dir}")


def build_model_from_checkpoint(ckpt_dir: str | Path, low_rank: bool, r: int = 64,
                                router_aux_loss_coef: float | None = None,
                                dense_impl: str = "unfused", lowrank_impl: str = "fused_switch"):
    """Rebuild a trained model from its config.json and load its weights.

    Saved configs hold router_aux_loss_coef = 0 (see patch_forward_with_aux_loss); pass
    router_aux_loss_coef to add the balancing term to the loss again. Returns (model, config).
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_config(config)
    replace_moe_with_scatter(model, config, low_rank=low_rank, r=r,
                             dense_impl=dense_impl, lowrank_impl=lowrank_impl)
    if router_aux_loss_coef is not None:
        model.config.router_aux_loss_coef = router_aux_loss_coef
    patch_forward_with_aux_loss(model)
    missing, unexpected = model.load_state_dict(load_safetensors(ckpt_dir), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the model: missing {missing[:5]}, "
                           f"unexpected {unexpected[:5]}")
    return model, config


class MoETrainer(Trainer):
    """Hugging Face Trainer with the router parameters in their own optimizer groups.

    Groups: all non-router parameters at the global learning rate; R_1 (and the whole
    standard router) at router_lr_r1; R_2 at router_lr_r2 when it differs from
    router_lr_r1. Weight decay is applied to every parameter, including norms, as in the
    training runs of the paper.
    """

    def __init__(self, *args, router_lr=None, router_lr_r1=None, router_lr_r2=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.router_lr_r1 = router_lr_r1 or router_lr or self.args.learning_rate
        self.router_lr_r2 = router_lr_r2 or router_lr or self.args.learning_rate

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        split_r1_r2 = self.router_lr_r1 != self.router_lr_r2
        r1_params, r2_params, other_params = [], [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "block_sparse_moe.gate" in name:
                if split_r1_r2 and ".gate.0." in name:
                    r2_params.append(param)          # gate[0] = R_2, (r, h)
                else:
                    r1_params.append(param)          # gate[1] = R_1, (M, r), or the standard router
            else:
                other_params.append(param)

        groups = [{"params": other_params, "lr": self.args.learning_rate}]
        if r1_params:
            groups.append({"params": r1_params, "lr": self.router_lr_r1})
        if r2_params:
            groups.append({"params": r2_params, "lr": self.router_lr_r2})

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
        optimizer_kwargs.pop("lr", None)
        # Hugging Face passes no weight decay for AdamW here, so it would fall back to the
        # torch default of 0.01, the value every run of the paper used. Set it explicitly.
        optimizer_kwargs.setdefault("weight_decay", self.args.weight_decay)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer
