"""Validation perplexity of a checkpoint on the 5,000 held-out mixture sequences (Table 1, Val PPL).

Usage (one GPU):
    python eval/val_ppl.py --ckpt runs/s64h512_more1792/checkpoint-152584 --low_rank --r 64 \
        --data_path /data/mixture_len1024_tok64000000000_uint16.npy \
        --output_json runs/s64h512_more1792/eval/val_ppl.json

    --low_rank --r 64   for MoRE checkpoints; leave both out for MoE checkpoints

The held-out set is the one train/data.py samples with the training arguments of the
paper (60B training tokens, 5,120,000 validation tokens, seed 42). The loss is the one
the Hugging Face Trainer of train/train_fineweb_mix.py reports as eval_loss:

  * per batch of 64 sequences, the mean token cross entropy over all targets except
    <|endoftext|> (the collator masks the padding token, which is <|endoftext|>),
  * plus 0.001 x the mean over layers of the Switch balancing loss,
  * averaged over batches with weights equal to the batch size,
  * bf16 autocast with TF32, the routers of training.

Val PPL = exp(loss). For the Trainer-trained models of Table 1 this reproduces the logged
evaluation loss to within 0.001 nats. For MoE-1024 and MoRE-8192, whose expert-parallel
training loop logs a loss over all targets, this script gives the Table 1 value. The
output also holds the cross entropy over all targets for comparison.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import torch
import torch.nn.functional as F

from train.data import build_mixture_train_val
from train.moe_model import build_model_from_checkpoint

EOT = 50256    # <|endoftext|> of the GPT-2 tokenizer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint directory")
    p.add_argument("--low_rank", action="store_true", help="MoRE checkpoint")
    p.add_argument("--r", type=int, default=64)
    p.add_argument("--data_path", required=True, help="mixture .npy from data/tokenize_mixture.py")
    p.add_argument("--num_train_tokens", type=int, default=60_000_000_000)
    p.add_argument("--num_val_tokens", type=int, default=5_120_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=64, help="per-device eval batch of training")
    p.add_argument("--router_aux_loss_coef", type=float, default=0.001)
    p.add_argument("--output_json", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    model, _ = build_model_from_checkpoint(args.ckpt, low_rank=args.low_rank, r=args.r,
                                           router_aux_loss_coef=args.router_aux_loss_coef)
    model.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, val = build_mixture_train_val(args.data_path, max_length=1024,
                                     num_train_tokens=args.num_train_tokens,
                                     num_val_tokens=args.num_val_tokens, seed=args.seed)
    n = len(val)

    acc = {"masked": 0.0, "all": 0.0, "aux": 0.0, "eot_frac": 0.0}
    seen = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n, args.batch_size):
            ids = torch.stack([val[j]["input_ids"] for j in range(i, min(i + args.batch_size, n))]).cuda()
            out = model(input_ids=ids)
            logits = out.logits[:, :-1].float()
            tgt = ids[:, 1:].reshape(-1)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt, reduction="none")
            keep = tgt != EOT
            b = ids.shape[0]
            acc["masked"] += float(ce[keep].mean()) * b
            acc["all"] += float(ce.mean()) * b
            acc["aux"] += float(out.aux_loss) * b
            acc["eot_frac"] += float((~keep).float().mean()) * b
            seen += b
    m = {k: v / seen for k, v in acc.items()}
    loss = m["masked"] + args.router_aux_loss_coef * m["aux"]
    res = {"ckpt": args.ckpt, "n_sequences": seen,
           "val_loss": round(loss, 5), "val_ppl": round(math.exp(loss), 3),
           "ce_eot_masked": round(m["masked"], 5), "mean_switch_loss": round(m["aux"], 4),
           "ce_all_targets": round(m["all"], 5), "eot_target_frac": round(m["eot_frac"], 5)}
    print("[val] " + json.dumps(res), flush=True)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
