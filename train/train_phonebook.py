"""Train an MoE or MoRE Transformer to memorize a phonebook (Figure 5 of the paper).

Usage (one GPU; datasets from data/generate_phonebook.py):
    # MoE, standard router: h=128, s=8, M=32, k=4, L=6
    python train/train_phonebook.py \
        --phone_path datasets/phonebook_30000_seed42 \
        --hidden_size 128 --intermediate_size 8 --num_local_experts 32 \
        --num_experts_per_tok 4 --num_layers 6 --num_heads 4 --num_key_value_heads 4 \
        --batch_size 1024 --num_epochs 1500 --lr 1e-3 --lr_scheduler constant_with_warmup \
        --warmup_ratio 0.05 --weight_decay 0.01 --adam_beta2 0.95 --eval_steps 200 \
        --output_dir runs/phonebook_moe_h128_s8
    # MoRE: same, with the low-rank router (r=16), the matched expert count M'=192, lr 5e-4
    python train/train_phonebook.py ... --num_local_experts 192 --low_rank --r 16 --lr 5e-4 \
        --output_dir runs/phonebook_more_h128_s8
    # train/run_phonebook.sh holds every configuration of Figure 5 with its learning rate.

Each example is "$abcde|12345678.": a five-letter name and an eight-digit number, 16
tokens over a 40-symbol vocabulary. The test set is 1,000 examples of the training set,
so the task is memorization. Every --eval_steps steps the callback measures, with teacher
forcing, the exact-string accuracy of the eight digits (str_acc) and the per-digit
accuracy (char_acc). Training stops once str_acc exceeds 0.9, the pass criterion of the
paper. The largest phonebook size that passes is the memorization capacity of a
configuration. The configurations of Figure 5 are listed in the paper's appendix (Tables 5
and 6). The learning rate of each was picked by char_acc on short runs.

Both arms use the Switch load-balancing loss with coefficient --router_aux_loss_coef.
MoRE uses the fused Switch-loss kernel by default, which needs r to be a power of two
and r >= 16. Pass --lowrank_impl unfused for other ranks.

Metrics are printed and appended to <output_dir>/metrics.jsonl. With --save_strategy steps
the model that stopped training is also written to <output_dir>/final.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import numpy as np
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from train.data import PhoneDataset
from train.moe_model import MoETrainer, build_moe_model

# Token positions in "$abcde|12345678.": the separator is at 6, the digits at 7..14.
DIGITS = slice(7, 15)
PRED_DIGITS = slice(6, 14)     # the prediction at position t is for token t + 1


class PhonebookEvalCallback(TrainerCallback):
    """Teacher-forced digit accuracy on the test set; stops training at str_acc > 0.9."""

    def __init__(self, test_path, eval_steps, out_path, batch_size=512):
        self.eval_steps = eval_steps
        self.batch_size = batch_size
        self.out_path = out_path
        with open(test_path, "r") as f:
            data = json.load(f)
        self.input_ids = torch.tensor(data["input_ids"], dtype=torch.long).cuda()
        self.gt_digits = self.input_ids[:, DIGITS]
        self.n = len(self.input_ids)
        self._t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()

    @torch.no_grad()
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_steps != 0 or state.global_step == 0:
            return
        model.eval()
        str_correct, char_correct, aux = [], [], []
        for start in range(0, self.n, self.batch_size):
            batch = self.input_ids[start:start + self.batch_size]
            outputs = model(batch, labels=batch)
            pred = outputs.logits.argmax(dim=-1)[:, PRED_DIGITS]
            eq = self.gt_digits[start:start + self.batch_size] == pred
            str_correct.append(eq.all(dim=1).sum())
            char_correct.append(eq.float().mean(dim=1).sum())
            # Mean over layers of the Switch loss of this batch, read from the MoE blocks.
            layer_aux = [layer.block_sparse_moe._aux_loss for layer in model.model.layers
                         if getattr(layer.block_sparse_moe, "_aux_loss", None) is not None]
            if layer_aux:
                aux.append(torch.stack(layer_aux).mean().detach())
        model.train()

        rec = {"step": state.global_step,
               "str_acc": torch.stack(str_correct).sum().item() / self.n,
               "char_acc": torch.stack(char_correct).sum().item() / self.n,
               "aux_loss": torch.stack(aux).mean().item() if aux else None,
               "elapsed_h": round((time.time() - self._t0) / 3600, 4)}
        print(f"[eval] {rec}", flush=True)
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if rec["str_acc"] > 0.9:
            print(f"str_acc {rec['str_acc']:.4f} > 0.9, stopping training.", flush=True)
            control.should_training_stop = True


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phone_path", type=str, required=True,
                   help="directory with train.json and test.json from data/generate_phonebook.py")
    p.add_argument("--output_dir", type=str, default="./runs/phonebook")
    # Optimization
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--num_epochs", type=int, default=1500)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--lr_scheduler", type=str, default="constant_with_warmup",
                   choices=["cosine", "constant", "constant_with_warmup", "linear"])
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    # Architecture
    p.add_argument("--vocab_size", type=int, default=40, help="10 digits + 4 symbols + 26 letters")
    p.add_argument("--max_length", type=int, default=512, help="maximum position of the model")
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--intermediate_size", type=int, default=8, help="expert width s")
    p.add_argument("--num_local_experts", type=int, default=32, help="number of experts M")
    p.add_argument("--num_experts_per_tok", type=int, default=4, help="active experts k")
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_key_value_heads", type=int, default=4)
    # Router
    p.add_argument("--low_rank", action="store_true", help="MoRE: use the low-rank router")
    p.add_argument("--r", "--router_rank", dest="r", type=int, default=16, help="router rank")
    p.add_argument("--router_init", type=str, default="special_init",
                   choices=["special_init", "standard_init"])
    p.add_argument("--lowrank_impl", type=str, default="fused_switch",
                   choices=["fused_switch", "unfused"],
                   help="fused Switch-loss kernel, or the PyTorch reference for any rank")
    p.add_argument("--router_aux_loss_coef", type=float, default=0.001,
                   help="coefficient of the Switch load-balancing loss")
    p.add_argument("--router_lr", type=float, default=None,
                   help="router learning rate; default: the global learning rate")
    p.add_argument("--router_lr_r1", type=float, default=None, help="learning rate of R_1 (M x r)")
    p.add_argument("--router_lr_r2", type=float, default=None, help="learning rate of R_2 (r x h)")
    # Logging and checkpoints
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--log_steps", type=int, default=50)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_strategy", type=str, default="no", choices=["no", "steps", "epoch"])
    p.add_argument("--save_steps", type=int, default=5000)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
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

    model, _ = build_moe_model(
        vocab_size=args.vocab_size, max_length=args.max_length, hidden_size=args.hidden_size,
        num_layers=args.num_layers, num_heads=args.num_heads,
        num_key_value_heads=args.num_key_value_heads, intermediate_size=args.intermediate_size,
        num_local_experts=args.num_local_experts, num_experts_per_tok=args.num_experts_per_tok,
        low_rank=args.low_rank, r=args.r, router_init=args.router_init,
        router_aux_loss_coef=args.router_aux_loss_coef, seed=args.seed,
        lowrank_impl=args.lowrank_impl)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'MoRE' if args.low_rank else 'MoE'}: {n_params:,} trainable parameters")

    train_dataset = PhoneDataset(os.path.join(args.phone_path, "train.json"))
    test_path = os.path.join(args.phone_path, "test.json")
    val_dataset = PhoneDataset(test_path)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.log_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy=args.save_strategy,
        bf16=True,
        tf32=True,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.num_workers > 0,
        dataloader_prefetch_factor=4 if args.num_workers > 0 else None,
        max_grad_norm=args.max_grad_norm,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=args.seed,
    )
    callbacks = [PhonebookEvalCallback(test_path, args.eval_steps,
                                       os.path.join(args.output_dir, "metrics.jsonl"))]

    common = dict(model=model, args=training_args, train_dataset=train_dataset,
                  eval_dataset=val_dataset, callbacks=callbacks)
    if args.router_lr is not None or args.router_lr_r1 is not None or args.router_lr_r2 is not None:
        trainer = MoETrainer(**common, router_lr=args.router_lr,
                             router_lr_r1=args.router_lr_r1, router_lr_r2=args.router_lr_r2)
    else:
        trainer = Trainer(**common)

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # The run stops when str_acc crosses 0.9, which rarely falls on a save step, so the
    # weights that passed are saved separately.
    if args.save_strategy != "no":
        trainer.save_model(os.path.join(args.output_dir, "final"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
