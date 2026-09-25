# MoRE: Scaling mixture of experts with hardware-aware low-rank routing

This folder holds the code behind the main results of the paper: the fused low-rank router
kernels, the phonebook and pretraining experiments, the evaluation of Table 1, and the
wall-clock measurements of Figures 3 and 4.

| Folder | Contents | Paper results |
|---|---|---|
| `router_kernel/inference/` | Triton kernel that fuses both low-rank matmuls with a running top-k (one sweep over the experts), and a matmul + top-k kernel for the standard router and the second low-rank matmul | Figures 3, 4, evaluation |
| `router_kernel/training/` | Triton kernel for training: top-k plus the Switch load-balancing statistic in two sweeps, with its backward | all MoRE training runs |
| `router_kernel/router.py` | The standard (MoE) and low-rank (MoRE) router modules that call the kernels | all experiments |
| `scattermoe/` | Vendored ScatterMoE with our change for fast decoding, explained in `scattermoe/DECODE_FIX.md` | all experiments |
| `data/` | Phonebook generator, and the two scripts that build the 60B-token pretraining mixture | Figure 5, Table 1 |
| `train/` | Phonebook training, pretraining on the mixture (data parallel and expert parallel), and the launch commands of Figure 5 and Table 1 | Figure 5, Table 1 |
| `eval/` | Zero-shot downstream evaluation, validation perplexity, and a script that prints a row of Table 1 | Table 1 |
| `wall_clock/` | Benchmarks and plot scripts of Figures 3 (router alone and whole layer) and 4 (whole layer), with our B200 measurements | Figures 3, 4 |

## Setup

```bash
uv sync                         # or: pip install -e .
```

The dependencies are pinned in `pyproject.toml` (PyTorch 2.9.1 with Triton 3.5.1,
transformers 4.57.3, lm-eval 0.4.11). The kernels need an NVIDIA GPU. All numbers in the
paper were measured on NVIDIA B200 GPUs, and the kernels also run on A100 GPUs. The 40B-token
runs used FlashAttention 4 (`pip install --pre flash-attn-4`, B200 only) through
`--attn_implementation flash_cute`. Other GPUs can use `--attn_implementation sdpa`, which
computes the same attention more slowly. Run every script from the root of this folder.
The scripts put the root and `scattermoe/` on the Python path themselves.

## The router

The routing logits of MoRE are `l = R_1 R_2 x` with `R_2` of shape `(r, h)` and `R_1` of
shape `(M, r)`. The kernels never write the `(N, M)` logits to GPU memory.

- At inference, `fused_low_rank_topk` keeps `z = R_2 x` in on-chip memory and sweeps the
  experts once, with a running top-k buffer (paper Figure 12).
- In training, the Switch loss needs the softmax over all `M` experts summed over tokens.
  `fused_switch_topk` takes `z` from cuBLAS, sweeps the experts twice (top-k and online
  softmax first, then the normalized column sums), and has a fused backward (paper
  Figure 13).

`router_kernel/router.py` wraps both in `LowRankRouter`, and `DenseRouter` is the standard
router of the MoE baselines. Both routers return renormalized top-k weights and the Switch
loss `M * sum_i f_i p_i`, which enters the objective with coefficient 0.001.

## Data

```bash
# Phonebook datasets (Figure 5 uses sizes from 2K to 5M records, seed 42)
python data/generate_phonebook.py --num_examples_train 300000 --seed 42 --save_path datasets/

# Pretraining mixture: two FineWeb-edu pools of 30B tokens, then the 60B-token mixture
python data/tokenize_fineweb.py --cache_dir /data --pool_tokens 30000000000
python data/tokenize_fineweb.py --cache_dir /data --pool_tokens 30000000000 --skip_tokens 30000000000
python data/tokenize_mixture.py --cache_dir /data
```

The mixture file holds 37B tokens of FineWeb-edu, Cosmopedia, Wikipedia (three copies),
and the train splits of the 13 question-answering and commonsense datasets listed in
`data/tokenize_mixture.py` (three copies each). Building it needs about 400 GB of disk
space.

## Phonebook memorization

```bash
bash train/run_phonebook.sh more 256 8 300000     # MoRE, h=256, s=8, M'=384, r=16
bash train/run_phonebook.sh moe 256 8 300000      # MoE,  h=256, s=8, M=32
```

`train/run_phonebook.sh` holds the 14 configurations of Figure 5 with the learning rates
our calibration picked. A run passes when the exact-string accuracy of the phone numbers
exceeds 0.9, and the largest phonebook that passes is the capacity of a configuration.
Both arms use the Switch load-balancing loss.

## Pretraining and Table 1

```bash
# 4 GPUs per run; setups: s32h1024, s64h512, s128h512, s64h512_large; arms: moe, more
DATA=/data/mixture_len1024_tok64000000000_uint16.npy \
    bash train/run_table1.sh s64h512 more

# Evaluation of the final checkpoint on 4 GPUs: six tasks 0-shot, and Val PPL
DATA=/data/mixture_len1024_tok64000000000_uint16.npy \
    bash eval/run_table1_eval.sh runs/s64h512_more1792/checkpoint-152584 more
```

Every run trains for 40B tokens (152,584 steps of 256 sequences of 1,024 tokens) with
the recipe in the docstring of `train/train_fineweb_mix.py`, and takes between about 7 and 17
hours on 4 NVIDIA B200 GPUs. The MoE-1024 / MoRE-8192 pair uses expert parallelism
(`train/train_fineweb_mix_ep.py`), because MoRE-8192 does not fit on one GPU with fp32
master weights. `eval/run_table1_eval.sh` prints the row of Table 1: Val PPL on the
5,000 held-out sequences, and TriviaQA F1, NQ-Open F1, HellaSwag, ARC-Easy, SciQ and
WinoGrande with their standard errors.

## Wall-clock measurements

```bash
# Redraw Figures 3 and 4 from our B200 measurements (no GPU needed)
python wall_clock/plot_fig3.py
python wall_clock/plot_fig4.py --json wall_clock/paper_results/fig4_prefill_b200.json

# Measure both figures again on one GPU, then plot them
bash wall_clock/run_fig3_fig4.sh
```

Figure 3 times the router alone (`wall_clock/fig3_router_bench.py`: the unfused router,
the router with its top-k fused, and the fused standard router) and one whole layer with
and without fusing, for MoE and MoRE (`wall_clock/fig3_layer_bench.py`). Figure 4 times one
whole layer over a grid of hidden sizes and expert counts (`wall_clock/fig4_prefill_heatmap.py`).
`wall_clock/paper_results/` holds our B200 measurements, from which the plot scripts redraw
both figures.
