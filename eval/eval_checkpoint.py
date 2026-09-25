"""Zero-shot downstream evaluation of a trained checkpoint with lm-evaluation-harness (Table 1).

Usage (one GPU):
    python eval/eval_checkpoint.py --ckpt runs/s64h512_more1792/checkpoint-152584 \
        --low_rank --r 64 \
        --tasks triviaqa_f1,nq_open_f1,hellaswag,arc_easy,sciq,winogrande \
        --limit 0 --num_fewshot 0 --batch_size auto \
        --output_json runs/s64h512_more1792/eval/all_tasks.json

    --low_rank --r 64   for MoRE checkpoints; leave both out for MoE checkpoints
    --limit 0           the full evaluation sets, as in the paper (N > 0 caps each task)

eval/run_table1_eval.sh splits the tasks over 4 GPUs and adds the validation perplexity.

The checkpoint is a Hugging Face directory written by train/train_fineweb_mix.py
(checkpoint-*) or by train/train_fineweb_mix_ep.py (hf_final). The model is rebuilt from
its config.json with the ScatterMoE blocks of train/moe_model.py, loaded, cast to bf16
and wrapped in lm-eval's HFLM. By default both routers run their fused inference kernels
(router_kernel/inference/), as in the evaluation of the paper. They select the same
experts as the training kernels up to bf16 rounding on near-ties.

Metrics reported in Table 1: TriviaQA and NQ-Open token F1 (custom tasks in
eval/lm_eval_custom/, SQuAD-style F1 against every accepted answer, greedy decoding),
HellaSwag acc_norm, ARC-Easy acc, SciQ acc and WinoGrande acc. The +/- values of the
table are the stderr fields of the output JSON. With --log_samples the per-example
predictions go to <output_json with .samples.jsonl>.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import torch
from transformers import AutoTokenizer

from train.moe_model import build_model_from_checkpoint

TABLE1_TASKS = "triviaqa_f1,nq_open_f1,hellaswag,arc_easy,sciq,winogrande"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint directory")
    p.add_argument("--low_rank", action="store_true", help="MoRE checkpoint")
    p.add_argument("--r", type=int, default=64, help="router rank of a MoRE checkpoint")
    p.add_argument("--router_impl", type=str, default="fused_topk",
                   choices=["fused_topk", "training"],
                   help="fused_topk: inference kernels; training: the kernels used in training")
    p.add_argument("--tasks", type=str, default=TABLE1_TASKS)
    p.add_argument("--limit", type=int, default=0,
                   help="examples per task; <= 0 evaluates the FULL dataset")
    p.add_argument("--batch_size", type=str, default="auto",
                   help="an integer, or 'auto' to let lm-eval search the largest batch")
    p.add_argument("--num_fewshot", type=int, default=0)
    p.add_argument("--include_path", type=str,
                   default=str(Path(__file__).resolve().parent / "lm_eval_custom"))
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--log_samples", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.router_impl == "fused_topk":
        impls = dict(dense_impl="fused_topk", lowrank_impl="fused_topk")
    else:
        impls = dict(dense_impl="unfused", lowrank_impl="fused_switch")
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    model, _ = build_model_from_checkpoint(args.ckpt, low_rank=args.low_rank, r=args.r, **impls)
    print(f"loaded {args.ckpt} ({'MoRE' if args.low_rank else 'MoE'})", flush=True)
    model = model.to("cuda").eval().to(torch.bfloat16)

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f">>> tasks={tasks} limit={args.limit or 'full'} num_fewshot={args.num_fewshot}", flush=True)
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=(args.limit if args.limit and args.limit > 0 else None),
        num_fewshot=args.num_fewshot,
        task_manager=TaskManager(include_path=args.include_path),
        log_samples=args.log_samples,
    )

    print("\n=== RESULTS ===")
    for task_name, task_results in results["results"].items():
        print(f"\n{task_name}:")
        for metric, value in task_results.items():
            if not metric.startswith("alias"):
                print(f"  {metric} = {value}")

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump({"ckpt": args.ckpt, "limit": args.limit, "tasks": tasks,
                       "num_fewshot": args.num_fewshot,
                       "results": {k: dict(v) for k, v in results["results"].items()}},
                      f, indent=2, default=str)
        print(f"\nwrote {args.output_json}")
        if args.log_samples and results.get("samples"):
            samples_path = args.output_json.replace(".json", ".samples.jsonl")
            with open(samples_path, "w") as f:
                for task_name, task_samples in results["samples"].items():
                    for s in task_samples:
                        f.write(json.dumps({
                            "task": task_name, "doc_id": s.get("doc_id"), "doc": s.get("doc"),
                            "target": s.get("target"), "resps": s.get("resps"),
                            "filtered_resps": s.get("filtered_resps"),
                            "metrics": {k: v for k, v in s.items() if k not in {
                                "doc_id", "doc", "target", "resps", "filtered_resps", "arguments"}},
                        }, default=str) + "\n")
            print(f"wrote {samples_path}")


if __name__ == "__main__":
    main()
