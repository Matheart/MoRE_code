"""Expert-parallel pretraining on the 60B-token mixture (Table 1, MoE-1024 and MoRE-8192).

Usage (4 GPUs, experts sharded 4 ways; exact commands in train/run_table1.sh):
    torchrun --standalone --nproc_per_node=4 train/train_fineweb_mix_ep.py \
        --data_path /data/mixture_len1024_tok64000000000_uint16.npy \
        --num_local_experts 8192 --intermediate_size 52 --low_rank --router_rank 64 \
        --lr 1e-3 --eval_every 19073 --save_every 10000 \
        --attn_implementation flash_cute --output_dir runs/more8192_ep

MoRE-8192 with fp32 master weights does not fit in one GPU's memory under plain data
parallelism, so this pair is trained with expert parallelism: every GPU holds M/4 of the
experts and its own quarter of each batch, and routes its own tokens
(train/ep_moe_block.py). Both models of the pair use this script.

The recipe otherwise matches train/train_fineweb_mix.py: 152,584 steps of 256 sequences of
1,024 tokens (40B tokens), AdamW (0.9, 0.95, eps 1e-8) with weight decay 0.01 on every
parameter and the router in its own group, cosine schedule with 5% warmup to zero,
gradient clipping at 1.0 on the global norm, fp32 master weights with bf16 autocast and
TF32, Switch loss with coefficient 0.001 on each GPU's own tokens, the unfused standard
router for MoE and the fused Switch-loss kernel for MoRE. One difference: this loop
computes the cross entropy over all targets, including <|endoftext|>, which the Trainer
of train_fineweb_mix.py excludes. The Val PPL of Table 1 is computed the Trainer way for
all models by eval/val_ppl.py.

The data order is one fixed permutation per epoch drawn from --seed, and each rank loads
only its own rows of every global batch. The per-rank loss is the token cross entropy
summed over this rank's tokens and divided by the global token count, so the SUM
all-reduce of the gradients gives the gradient of the global mean.

Checkpoints (train/ep_checkpoint.py): --save_every writes the exact training state,
--resume auto continues from the newest one, and --stop_after_hours ends a segment with a
saved state, so a long run can be split into jobs. The run that reaches --max_steps
writes <output_dir>/hf_final (fp32), the layout eval/ reads, and a DONE marker. The
training log is <output_dir>/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

from train.data import build_mixture_train_val
from train.ep_checkpoint import latest_resume, load_resume, save_hf, save_resume
from train.ep_moe_block import EPScatterMoEBlock
from train.moe_model import get_model_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args, rank, device, ep):
    config = get_model_config(args.vocab_size, args.max_length, args.hidden_size,
                              args.num_layers, args.num_heads, args.num_key_value_heads,
                              args.intermediate_size, args.num_local_experts,
                              args.num_experts_per_tok, router_aux_loss_coef=0.0,
                              seed=args.seed)
    config.output_router_logits = False
    if args.attn_implementation == "flash_cute":
        from train.flash_attn_patch import install_flash_cute_attention
        install_flash_cute_attention()
    set_seed(args.seed)
    model = AutoModelForCausalLM.from_config(config, attn_implementation=args.attn_implementation)

    # One seed per layer, independent of the number of GPUs, so ep_size=1 and ep_size=E
    # start from identical weights.
    rng_state = torch.get_rng_state()
    for i, layer in enumerate(model.model.layers):
        layer.block_sparse_moe = EPScatterMoEBlock(
            config, rank=rank if ep > 1 else 0, ep_size=ep, low_rank=args.low_rank,
            r=args.r, router_init=args.router_init, lowrank_impl=args.lowrank_impl,
            lb_shards=args.lb_shards, seed=args.seed + 1000 * (i + 1))
    torch.set_rng_state(rng_state)
    set_seed(args.seed)
    return model.to(device), config


def classify_params(model):
    """(replicated, expert) parameter lists. Only the replicated ones are all-reduced."""
    expert_ids = set()
    for m in model.modules():
        if isinstance(m, EPScatterMoEBlock):
            expert_ids.update(id(p) for p in m.moe_mlp.parameters())
    rep, exp = [], []
    for p in model.parameters():
        (exp if id(p) in expert_ids else rep).append(p)
    return rep, exp


def param_names(model, params):
    ids = {id(p) for p in params}
    return [n for n, p in model.named_parameters() if id(p) in ids]


def build_optimizer(model, args):
    """The groups of train/moe_model.MoETrainer, with weight decay on every parameter."""
    r1_lr = args.router_lr_r1 or args.router_lr or args.lr
    r2_lr = args.router_lr_r2 or args.router_lr or args.lr
    split = r1_lr != r2_lr
    r1, r2, other = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "block_sparse_moe.gate" in name:
            (r2 if split and ".gate.0." in name else r1).append(p)
        else:
            other.append(p)
    groups = [{"params": other, "lr": args.lr}]
    if r1:
        groups.append({"params": r1, "lr": r1_lr})
    if r2:
        groups.append({"params": r2, "lr": r2_lr})
    return torch.optim.AdamW(groups, lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
                             eps=args.adam_epsilon, weight_decay=args.weight_decay, fused=True)


def ep_clip_grad_norm(replicated, expert, max_norm, world, device):
    """Clip on the GLOBAL gradient norm. Replicated gradients are identical on every rank
    after the SUM all-reduce and are counted once. Expert gradients are disjoint across
    ranks, so their squared norms are summed."""
    def sq(params):
        t = [(p.grad.float() ** 2).sum() for p in params if p.grad is not None]
        return torch.stack(t).sum() if t else torch.zeros((), device=device)

    rep_sq, exp_sq = sq(replicated), sq(expert)
    if world > 1:
        dist.all_reduce(exp_sq, op=dist.ReduceOp.SUM)
    total = torch.sqrt(rep_sq + exp_sq)
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for p in replicated + expert:
        if p.grad is not None:
            p.grad.mul_(coef.to(p.grad.dtype))
    return total


def collate(batch):
    ids = [b["input_ids"] if isinstance(b, dict) else b for b in batch]
    return torch.stack([torch.as_tensor(i, dtype=torch.long) for i in ids])


class PermSampler(torch.utils.data.Sampler):
    """One torch.randperm per epoch from seed + epoch. Every rank walks the same order,
    and a resumed run skips the samples an earlier process already used. `skip` applies
    to the first epoch this object iterates."""

    def __init__(self, n: int, seed: int, skip: int = 0, epoch: int = 0):
        self.n, self.seed, self.skip, self.epoch = n, seed, skip, epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.n, generator=g)
        start, self.skip, self.epoch = self.skip, 0, self.epoch + 1
        for i in range(start, self.n, 1 << 20):
            yield from perm[i:i + (1 << 20)].tolist()

    def __len__(self):
        return self.n - self.skip


class RankBatchSampler(torch.utils.data.Sampler):
    """Global batches of `batch` consecutive PermSampler indices, of which this rank loads
    only its own `batch // world` rows (the rows it trains on)."""

    def __init__(self, perm: PermSampler, batch: int, rank: int, world: int):
        self.perm, self.batch, self.rank, self.world = perm, batch, rank, world
        self.per = batch // world

    def __iter__(self):
        buf = []
        for i in self.perm:
            buf.append(i)
            if len(buf) == self.batch:
                yield buf[self.rank * self.per:(self.rank + 1) * self.per]
                buf = []

    def __len__(self):
        return len(self.perm) // self.batch


@torch.no_grad()
def evaluate(fwd, loader, rank, world, device):
    """Mean token cross entropy over all targets of the validation batches."""
    fwd.eval()
    tot, n = 0.0, 0
    for ids in loader:
        ids = ids.to(device, non_blocking=True)
        per = ids.shape[0] // world
        local = ids[rank * per:(rank + 1) * per]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(input_ids=local).logits
        ls = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             local[:, 1:].reshape(-1), reduction="sum")
        tot += float(ls)
        n += local[:, 1:].numel()
    fwd.train()
    t = torch.tensor([tot, float(n)], device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t[0] / t[1])


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_path", type=str, required=True,
                   help="mixture .npy written by data/tokenize_mixture.py")
    p.add_argument("--num_train_tokens", type=int, default=60_000_000_000)
    p.add_argument("--num_val_tokens", type=int, default=5_120_000)
    p.add_argument("--tokenizer_name", type=str, default="gpt2")
    p.add_argument("--output_dir", type=str, required=True)
    # Optimization
    p.add_argument("--max_steps", type=int, default=152_584)
    p.add_argument("--batch_size", type=int, default=256, help="GLOBAL sequences per step")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--router_lr", type=float, default=None)
    p.add_argument("--router_lr_r1", type=float, default=None)
    p.add_argument("--router_lr_r2", type=float, default=None)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    # Architecture
    p.add_argument("--hidden_size", type=int, default=512)
    p.add_argument("--intermediate_size", type=int, default=64)
    p.add_argument("--num_local_experts", type=int, default=1024)
    p.add_argument("--num_experts_per_tok", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=12)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_key_value_heads", type=int, default=2)
    p.add_argument("--vocab_size", type=int, default=50257)
    p.add_argument("--low_rank", action="store_true")
    # --router_rank, not --r: torchrun's option abbreviation makes a bare --r ambiguous.
    p.add_argument("--router_rank", dest="r", type=int, default=64)
    p.add_argument("--router_init", type=str, default="special_init")
    p.add_argument("--lowrank_impl", type=str, default="fused_switch", choices=["fused_switch", "unfused"])
    p.add_argument("--router_aux_loss_coef", type=float, default=0.001)
    p.add_argument("--lb_shards", type=int, default=4,
                   help="number of data-parallel shards the balancing loss is averaged over; "
                        "must equal the GPU count when more than one GPU is used")
    # Speed
    p.add_argument("--attn_implementation", type=str, default="sdpa",
                   choices=["sdpa", "flash_attention_2", "flash_cute", "eager"])
    p.add_argument("--torch_compile", type=int, default=1, choices=[0, 1])
    p.add_argument("--num_workers", type=int, default=8, help="loader workers per rank")
    # Logging and checkpoints
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=19_073)
    p.add_argument("--save_every", type=int, default=10_000,
                   help="steps between exact resume states; 0 = never")
    p.add_argument("--keep_resume", type=int, default=1, help="resume states kept")
    p.add_argument("--final_save_dtype", type=str, default="fp32", choices=["bf16", "fp32"])
    p.add_argument("--resume", type=str, default="auto",
                   help="auto: newest resume state in output_dir; none; or a resume directory")
    p.add_argument("--stop_after_hours", type=float, default=0.0,
                   help="save a resume state and exit after this much wall time; 0 = off")
    return p.parse_args()


def main():
    args = get_args()
    t_proc = time.time()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    outdir = Path(args.output_dir)
    done_marker = outdir / "DONE"
    if args.resume != "none" and done_marker.exists():
        if rank == 0:
            print(f"[done] already complete: {done_marker.read_text().strip()}", flush=True)
        return
    ep = world
    if world > 1:
        assert args.lb_shards == world, "each GPU is one balancing shard: set --lb_shards to the GPU count"
    assert args.batch_size % world == 0, "batch_size must divide across GPUs"
    assert args.batch_size % args.lb_shards == 0, "batch_size must divide into lb_shards"
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model, config = build_model(args, rank, device, ep)
    replicated, expert = classify_params(model)
    opt = build_optimizer(model, args)
    warmup = math.ceil(args.max_steps * args.warmup_ratio)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup,
                                            num_training_steps=args.max_steps)
    rep_names, exp_names = param_names(model, replicated), param_names(model, expert)
    outdir.mkdir(parents=True, exist_ok=True)
    # Everything a resume must agree on: the model, the schedule and the data order.
    ckpt_meta = {k: getattr(args, k) for k in (
        "num_local_experts", "intermediate_size", "hidden_size", "num_layers", "num_heads",
        "num_key_value_heads", "vocab_size", "low_rank", "r", "batch_size", "max_length",
        "max_steps", "warmup_ratio", "lr", "seed", "lb_shards", "num_train_tokens")}
    ckpt_meta["ep_size"] = ep
    start_step = 0
    if args.resume != "none":
        rpath = latest_resume(outdir) if args.resume == "auto" else Path(args.resume)
        if rpath is not None:
            start_step = load_resume(rpath, model, opt, sched, rep_names, exp_names,
                                     rank, world, device, ckpt_meta)
    fwd = torch.compile(model) if args.torch_compile else model

    if rank == 0:
        print(f"[setup] ep_size={ep} replicated={sum(p.numel() for p in replicated)/1e6:.1f}M "
              f"experts(local)={sum(p.numel() for p in expert)/1e6:.1f}M "
              f"experts/GPU={args.num_local_experts // ep} "
              f"router={'low-rank r=' + str(args.r) if args.low_rank else 'standard'} "
              f"warmup={warmup} start_step={start_step}", flush=True)

    train_ds, val_ds = build_mixture_train_val(
        args.data_path, max_length=args.max_length, num_train_tokens=args.num_train_tokens,
        num_val_tokens=args.num_val_tokens, seed=args.seed)
    consumed = start_step * args.batch_size
    n_epoch_seqs = (len(train_ds) // args.batch_size) * args.batch_size
    sampler = PermSampler(len(train_ds), args.seed, skip=consumed % n_epoch_seqs,
                          epoch=consumed // n_epoch_seqs)
    loader = DataLoader(train_ds, batch_sampler=RankBatchSampler(sampler, args.batch_size, rank, world),
                        collate_fn=collate, num_workers=args.num_workers, pin_memory=True,
                        prefetch_factor=4 if args.num_workers else None)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            drop_last=True, collate_fn=collate, num_workers=1)

    logf = outdir / "train_log.jsonl"
    if rank == 0:
        with logf.open("a" if start_step else "w") as f:
            if start_step:
                f.write(json.dumps({"resumed_from": start_step}) + "\n")

    # Per-rank token-CE sum over the GLOBAL target count; the SUM all-reduce gives the mean.
    denom = args.batch_size * (args.max_length - 1)
    blocks = [m for m in model.modules() if isinstance(m, EPScatterMoEBlock)]
    step, t0, t_win, s_win = start_step, time.time(), time.time(), 0
    model.train()
    stopped = False
    while step < args.max_steps and not stopped:
        for ids in loader:
            if step >= args.max_steps:
                break
            local = ids.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(input_ids=local).logits
            ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                 local[:, 1:].reshape(-1), reduction="sum")
            loss = ce / denom
            aux = [m._aux_loss for m in blocks if m._aux_loss is not None]
            if aux:
                loss = loss + args.router_aux_loss_coef * torch.stack(aux).mean()
            loss.backward()

            if world > 1:
                for prm in replicated:
                    if prm.grad is not None:
                        dist.all_reduce(prm.grad, op=dist.ReduceOp.SUM)
            if args.max_grad_norm:
                ep_clip_grad_norm(replicated, expert, args.max_grad_norm, world, device)
            opt.step()
            sched.step()

            shown = loss.detach().clone()
            if world > 1:
                dist.all_reduce(shown, op=dist.ReduceOp.SUM)
            step += 1
            s_win += 1

            if rank == 0 and (step % args.log_every == 0 or step == 1):
                torch.cuda.synchronize()
                now = time.time()
                rec = {"step": step, "loss": float(shown), "lr": opt.param_groups[0]["lr"],
                       "elapsed_s": round(now - t0, 2),
                       "step_s": round((now - t_win) / max(1, s_win), 4)}
                t_win, s_win = now, 0
                print(f"[train] {rec}", flush=True)
                with logf.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            if args.eval_every and step % args.eval_every == 0:
                vl = evaluate(fwd, val_loader, rank, world, device)
                if rank == 0:
                    rec = {"step": step, "val_loss": vl, "val_ppl": math.exp(vl)}
                    print(f"[eval] {rec}", flush=True)
                    with logf.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
            if args.save_every and step % args.save_every == 0 and step < args.max_steps:
                save_resume(outdir, step, model, opt, sched, rep_names, exp_names, rank,
                            world, device, ckpt_meta, keep=args.keep_resume)
            # End of a segment: every rank must decide the same way, so rank 0's clock rules.
            if step < args.max_steps and args.stop_after_hours and step % 50 == 0:
                want = (time.time() - t_proc) / 3600 >= args.stop_after_hours
                flag = torch.tensor([int(want)], device=device)
                if world > 1:
                    dist.broadcast(flag, src=0)
                if int(flag):
                    save_resume(outdir, step, model, opt, sched, rep_names, exp_names, rank,
                                world, device, ckpt_meta, keep=args.keep_resume)
                    stopped = True
                    if rank == 0:
                        print(f"[stop] step={step}: resume state saved, exiting", flush=True)
                    break

    # A segment that starts at max_steps trains nothing and keeps an existing hf_final.
    if step >= args.max_steps and not stopped and (step > start_step or not (outdir / "hf_final").exists()):
        save_hf(outdir, step, model, config, args, exp_names, rank, ep, device,
                torch.bfloat16 if args.final_save_dtype == "bf16" else torch.float32,
                tag="hf_final")
    if step >= args.max_steps and not stopped and rank == 0:
        done_marker.write_text(f"step {step} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    if rank == 0:
        print(f"[done] {step} steps in {time.time()-t0:.0f}s "
              f"peak_mem_gb={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
    if world > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
