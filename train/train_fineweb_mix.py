"""Pretrain an MoE or MoRE Transformer on the 60B-token mixture (Table 1, first three groups).

Usage (4 GPUs, data parallel; the mixture file comes from data/tokenize_mixture.py):
    torchrun --standalone --nproc_per_node=4 train/train_fineweb_mix.py \
        --data_path /data/mixture_len1024_tok64000000000_uint16.npy \
        --hidden_size 512 --num_heads 8 --num_key_value_heads 2 --num_layers 12 \
        --num_local_experts 1792 --intermediate_size 56 --num_experts_per_tok 4 \
        --low_rank --router_rank 64 \
        --batch_size 64 --max_steps 152584 --lr 1e-3 --router_lr_r1 1e-3 --router_lr_r2 1e-3 \
        --eval_steps 19073 --save_steps 19073 --output_dir runs/more1792_s56_h512

train/run_table1.sh holds the exact commands of all Table 1 models.

Recipe of the paper (the defaults of this script): 152,584 steps of 64 sequences x 4 GPUs x
1,024 tokens = 40B tokens; AdamW (beta1 0.9, beta2 0.95, eps 1e-8), weight decay 0.01 on
every parameter, gradient clipping at 1.0; cosine schedule with 5% warmup, decaying to
zero; fp32 master weights with bf16 autocast and TF32; Switch load-balancing loss with
coefficient 0.001 on each GPU's own batch; renormalized top-k combine weights. MoE uses
the unfused standard router, MoRE the fused Switch-loss kernel in bf16. The runs of the
paper used --attn_implementation flash_cute (FlashAttention 4 on B200, see
train/flash_attn_patch.py) and --torch_compile. The attention kernel changes the speed,
not the model.

The <|endoftext|> token is the padding token of the collator, so the loss excludes every
target that is <|endoftext|> (document boundaries), in training and in evaluation. The
evaluation loss at --eval_steps is on the 5,000 held-out sequences and includes
0.001 x the Switch loss. Its exponential is the Val PPL of Table 1 (eval/val_ppl.py
recomputes it from a saved checkpoint). Metrics are printed and appended to
<output_dir>/metrics.jsonl.
"""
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
import torch._dynamo
from transformers import AutoTokenizer, DataCollatorForLanguageModeling, TrainerCallback, TrainingArguments

from train.data import build_mixture_train_val
from train.moe_model import MoETrainer, build_moe_model

# Treat per-layer integer attributes (layer_idx) as dynamic, so torch.compile builds one
# graph for all layers instead of recompiling per layer.
torch._dynamo.config.allow_unspec_int_on_nn_module = True
torch._dynamo.config.recompile_limit = 32


class MetricsCallback(TrainerCallback):
    """Print the evaluation loss and perplexity, and append all logs to metrics.jsonl."""

    def __init__(self, out_path):
        self.out_path = out_path
        self._t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        rec = {"step": state.global_step, **logs,
               "elapsed_h": round((time.time() - self._t0) / 3600, 4) if self._t0 else None}
        if "eval_loss" in logs:
            rec["eval_ppl"] = math.exp(min(logs["eval_loss"], 20))
            print(f"[eval] step {state.global_step}: eval_loss={logs['eval_loss']:.4f} "
                  f"PPL={rec['eval_ppl']:.2f}", flush=True)
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data
    p.add_argument("--data_path", type=str, required=True,
                   help="mixture .npy written by data/tokenize_mixture.py")
    p.add_argument("--num_train_tokens", type=int, default=60_000_000_000,
                   help="size of the sampled training pool (the run length is --max_steps)")
    p.add_argument("--num_val_tokens", type=int, default=5_120_000,
                   help="5,120,000 tokens = the 5,000 held-out sequences")
    p.add_argument("--tokenizer_name", type=str, default="gpt2")
    p.add_argument("--vocab_size", type=int, default=50257)
    p.add_argument("--max_length", type=int, default=1024)
    # Optimization
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--router_lr", type=float, default=None,
                   help="router learning rate; default: the global learning rate")
    p.add_argument("--router_lr_r1", type=float, default=None, help="learning rate of R_1 (M x r)")
    p.add_argument("--router_lr_r2", type=float, default=None, help="learning rate of R_2 (r x h)")
    p.add_argument("--max_steps", type=int, default=152_584)
    p.add_argument("--batch_size", type=int, default=64, help="sequences per GPU")
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--lr_scheduler", type=str, default="cosine",
                   choices=["cosine", "constant", "constant_with_warmup", "linear"])
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    # Architecture
    p.add_argument("--hidden_size", type=int, default=512)
    p.add_argument("--intermediate_size", type=int, default=64, help="expert width s")
    p.add_argument("--num_local_experts", type=int, default=256, help="number of experts M")
    p.add_argument("--num_experts_per_tok", type=int, default=4, help="active experts k")
    p.add_argument("--num_layers", type=int, default=12)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_key_value_heads", type=int, default=2)
    p.add_argument("--low_rank", action="store_true", help="MoRE: use the low-rank router")
    p.add_argument("--router_rank", "--r", dest="r", type=int, default=64)
    p.add_argument("--router_init", type=str, default="special_init",
                   choices=["special_init", "standard_init"])
    p.add_argument("--lowrank_impl", type=str, default="fused_switch",
                   choices=["fused_switch", "unfused"])
    p.add_argument("--router_aux_loss_coef", type=float, default=0.001)
    # Speed
    p.add_argument("--attn_implementation", type=str, default="sdpa",
                   choices=["sdpa", "flash_attention_2", "flash_cute", "eager"],
                   help="flash_cute = FlashAttention 4 (B200), used for the paper runs")
    p.add_argument("--torch_compile", action="store_true")
    p.add_argument("--num_workers", type=int, default=2)
    # Logging and checkpoints
    p.add_argument("--output_dir", type=str, default="./runs/fineweb_mix")
    p.add_argument("--log_steps", type=int, default=200)
    p.add_argument("--eval_steps", type=int, default=19_073,
                   help="152,584 = 8 x 19,073, so the last evaluation falls on the last step")
    p.add_argument("--save_strategy", type=str, default="steps", choices=["no", "steps"])
    p.add_argument("--save_steps", type=int, default=19_073)
    p.add_argument("--save_total_limit", type=int, default=1)
    p.add_argument("--resume_from_checkpoint", type=str, default=None,
                   help="a checkpoint directory, or 'auto' for the newest one in --output_dir")
    return p.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token      # <|endoftext|>, see the docstring
    assert tokenizer.vocab_size == args.vocab_size

    if args.attn_implementation == "flash_cute":
        from train.flash_attn_patch import install_flash_cute_attention
        install_flash_cute_attention()

    model, _ = build_moe_model(
        vocab_size=args.vocab_size, max_length=args.max_length, hidden_size=args.hidden_size,
        num_layers=args.num_layers, num_heads=args.num_heads,
        num_key_value_heads=args.num_key_value_heads, intermediate_size=args.intermediate_size,
        num_local_experts=args.num_local_experts, num_experts_per_tok=args.num_experts_per_tok,
        low_rank=args.low_rank, r=args.r, router_init=args.router_init,
        router_aux_loss_coef=args.router_aux_loss_coef, seed=args.seed,
        attn_implementation=args.attn_implementation, lowrank_impl=args.lowrank_impl)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'MoRE' if args.low_rank else 'MoE'}: {n_params:,} trainable parameters")

    train_dataset, val_dataset = build_mixture_train_val(
        args.data_path, max_length=args.max_length, num_train_tokens=args.num_train_tokens,
        num_val_tokens=args.num_val_tokens, seed=args.seed)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.log_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit if args.save_strategy != "no" else None,
        bf16=True,
        tf32=True,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.num_workers > 0,
        dataloader_prefetch_factor=4 if args.num_workers > 0 else None,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        torch_compile=args.torch_compile,
        report_to="none",
        seed=args.seed,
    )

    trainer = MoETrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        router_lr=args.router_lr,
        router_lr_r1=args.router_lr_r1,
        router_lr_r2=args.router_lr_r2,
        callbacks=[MetricsCallback(os.path.join(args.output_dir, "metrics.jsonl"))],
    )

    resume = args.resume_from_checkpoint
    if resume is not None and resume.lower() == "auto":
        resume = True
    trainer.train(resume_from_checkpoint=resume)
    if torch.cuda.is_available():
        print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB "
              f"(rank {os.environ.get('RANK', '0')})", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
