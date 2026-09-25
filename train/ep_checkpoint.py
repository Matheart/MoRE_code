"""Checkpoints of train/train_fineweb_mix_ep.py: exact resume states and the evaluation format.

Usage (called by the training script; every rank takes part):
    path = latest_resume(outdir)                       # newest complete resume state or None
    step = load_resume(path, model, opt, sched, rep_names, exp_names, rank, world, device, meta)
    save_resume(outdir, step, model, opt, sched, rep_names, exp_names, rank, world, device, meta)
    save_hf(outdir, step, model, config, args, exp_names, rank, ep, device, torch.float32,
            tag="hf_final")

Two directory formats under the output directory:

  resume_step0001234/  The exact training state. rank{r}.pt holds rank r's expert shard
                       and its Adam moments; rank0.pt also holds the replicated parameters,
                       their moments, the scheduler and the learning rates. meta.json is
                       written last, after a barrier, so a directory without it is
                       incomplete and is never used. A resume must use the same number of
                       GPUs and the same model shape.
  hf_final/            Weights only, in the Hugging Face layout that eval/eval_checkpoint.py
                       and eval/val_ppl.py read, the same layout as the checkpoints of
                       train/train_fineweb_mix.py: config.json, generation_config.json,
                       (sharded) safetensors, the GPT-2 tokenizer files and
                       trainer_state.json. Expert shards are all-gathered one tensor at a
                       time, so the full model is never resident on one GPU.

Nothing random happens inside a training step (no dropout, deterministic routing), so no
RNG state is saved. The training script draws the data order from a fixed seed, so a
resumed run sees the same batches as an uninterrupted one.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

RESUME_PREFIX = "resume_step"
HF_PREFIX = "hf_step"
SHARD_BYTES = 4 * 2**30
EOT_ID = 50256          # <|endoftext|> of the GPT-2 tokenizer (vocab 50,257)


def _barrier(device):
    if dist.is_initialized():
        dist.barrier(device_ids=[device.index])


def _step_of(d: Path) -> int:
    return int(d.name[len(RESUME_PREFIX):])


def latest_resume(outdir: Path) -> Path | None:
    """The newest complete resume directory under outdir, or None."""
    done = [d for d in outdir.glob(f"{RESUME_PREFIX}[0-9]*") if (d / "meta.json").exists()]
    return max(done, key=_step_of) if done else None


def _opt_entry(opt, p):
    st = opt.state.get(p)          # .get does not insert into the defaultdict
    if not st:
        return None
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in st.items()}


def _load(f: Path):
    try:
        return torch.load(f, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:               # torch without mmap=
        return torch.load(f, map_location="cpu", weights_only=False)


def save_resume(outdir: Path, step: int, model, opt, sched, rep_names, exp_names,
                rank: int, world: int, device, meta: dict, keep: int = 1) -> Path:
    """Write outdir/resume_step{step}. Each rank writes its own file straight from the
    GPU tensors (torch.save copies one storage at a time). Rank 0 writes meta.json after
    the barrier, renames the temporary directory into place and removes older resume
    directories beyond `keep`, so free space must hold `keep + 1` states."""
    t0 = time.time()
    tmp = outdir / f"{RESUME_PREFIX}tmp"
    final = outdir / f"{RESUME_PREFIX}{step:07d}"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    _barrier(device)
    params = dict(model.named_parameters())
    blob = {"step": step, "rank": rank,
            "exp": {n: {"param": params[n].detach(), "opt": _opt_entry(opt, params[n])}
                    for n in exp_names}}
    if rank == 0:
        blob["rep"] = {n: {"param": params[n].detach(), "opt": _opt_entry(opt, params[n])}
                       for n in rep_names}
        blob["sched"] = sched.state_dict()
        blob["lrs"] = [g["lr"] for g in opt.param_groups]
    mine = tmp / f"rank{rank}.pt"
    torch.save(blob, mine)
    nbytes = torch.tensor([mine.stat().st_size], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(nbytes, op=dist.ReduceOp.SUM)
    _barrier(device)
    if rank == 0:
        meta = dict(meta, step=step, world=world, files=[f"rank{r}.pt" for r in range(world)])
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        older = sorted(outdir.glob(f"{RESUME_PREFIX}[0-9]*"), key=_step_of)[:-keep]
        for d in older:
            shutil.rmtree(d, ignore_errors=True)
        print(f"[save] kind=resume step={step} dir={final} gb={float(nbytes)/2**30:.1f} "
              f"secs={time.time()-t0:.0f} removed={[d.name for d in older]}", flush=True)
    _barrier(device)
    return final


def load_resume(path: Path, model, opt, sched, rep_names, exp_names, rank: int,
                world: int, device, expect: dict) -> int:
    """Restore the state written by save_resume into model/opt/sched and return the
    step. Every key of `expect` must match the saved meta. Rank 0 reads the replicated
    state and broadcasts it, so the other ranks' files hold only their expert shard."""
    t0 = time.time()
    meta = json.loads((path / "meta.json").read_text())
    for k, v in expect.items():
        assert meta.get(k) == v, f"resume mismatch on {k}: checkpoint {meta.get(k)!r}, run {v!r}"
    assert meta["world"] == world, f"checkpoint written by {meta['world']} ranks, run has {world}"
    blob = _load(path / f"rank{rank}.pt")
    assert blob["rank"] == rank and blob["step"] == meta["step"]
    params = dict(model.named_parameters())

    def restore(entries, names):
        assert set(entries) == set(names), \
            f"parameter names differ from the checkpoint: {set(entries) ^ set(names)}"
        for n in names:
            e, p = entries[n], params[n]
            assert e["param"].shape == p.shape and e["param"].dtype == p.dtype, \
                f"{n}: checkpoint {e['param'].shape}/{e['param'].dtype}, run {p.shape}/{p.dtype}"
            p.data.copy_(e["param"].to(device, non_blocking=True))
            if e["opt"] is not None:
                opt.state[p] = {k: (v.to(device) if torch.is_tensor(v) else v)
                                for k, v in e["opt"].items()}

    restore(blob["exp"], exp_names)
    if rank == 0:
        restore(blob["rep"], rep_names)
        sched.load_state_dict(blob["sched"])
        lrs = blob["lrs"]
        spec = {n: {k: (tuple(v.shape), str(v.dtype)) for k, v in opt.state[params[n]].items()
                    if torch.is_tensor(v)} if params[n] in opt.state else None
                for n in rep_names}
        payload = [spec, blob["sched"], lrs]
    else:
        payload = [None, None, None]
    if world > 1:
        dist.broadcast_object_list(payload, src=0)
        spec, sched_state, lrs = payload
        if rank != 0:
            sched.load_state_dict(sched_state)
        for n in rep_names:
            p = params[n]
            dist.broadcast(p.data, src=0)
            if spec[n] is None:
                continue
            if rank != 0:
                opt.state[p] = {k: torch.empty(shape, dtype=getattr(torch, dt.split(".")[-1]),
                                               device=device)
                                for k, (shape, dt) in spec[n].items()}
            for k in spec[n]:
                dist.broadcast(opt.state[p][k], src=0)
    for g, lr in zip(opt.param_groups, lrs):
        g["lr"] = lr
    # The scheduler must agree with the saved learning rates, or the resumed run would
    # continue on a different schedule.
    own = [base * lam(sched.last_epoch) for base, lam in zip(sched.base_lrs, sched.lr_lambdas)]
    assert all(abs(a - b) <= 1e-12 + 1e-9 * abs(b) for a, b in zip(own, lrs)), (own, lrs)
    del blob
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if rank == 0:
        print(f"[resume] step={meta['step']} dir={path} secs={time.time()-t0:.0f}", flush=True)
    _barrier(device)
    return meta["step"]


def save_hf(outdir: Path, step: int, model, config, args, exp_names, rank: int, ep: int,
            device, dtype: torch.dtype, tag: str | None = None) -> Path:
    """Write outdir/hf_step{step} (or outdir/{tag}) in the HF Trainer layout. All ranks
    take part in the expert all-gathers; rank 0 writes. Shards are at most 4 GiB."""
    from safetensors.torch import save_file
    t0 = time.time()
    hf_dir = outdir / (tag or f"{HF_PREFIX}{step:07d}")
    exp_set = set(exp_names)
    sd = model.state_dict()
    names = list(sd.keys())
    itemsize = torch.empty((), dtype=dtype).element_size()

    def full_shape(n):
        s = list(sd[n].shape)
        if n in exp_set and ep > 1:
            s[0] *= ep
        return s

    sizes = {n: math.prod(full_shape(n)) * itemsize for n in names}
    shards, cur, cur_bytes = [], [], 0
    for n in names:
        if cur and cur_bytes + sizes[n] > SHARD_BYTES:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(n)
        cur_bytes += sizes[n]
    if cur:
        shards.append(cur)
    n_files = len(shards)
    fname = lambda i: (f"model-{i+1:05d}-of-{n_files:05d}.safetensors" if n_files > 1
                       else "model.safetensors")
    if rank == 0:
        if hf_dir.exists():
            shutil.rmtree(hf_dir)
        hf_dir.mkdir(parents=True)
    _barrier(device)
    weight_map = {}
    for i, group in enumerate(shards):
        tensors = {}
        for n in group:
            t = sd[n].detach()
            if n in exp_set and ep > 1:
                full = torch.empty(full_shape(n), dtype=t.dtype, device=device)
                dist.all_gather_into_tensor(full, t.contiguous())
                t = full
            if rank == 0:
                tensors[n] = t.to(dtype).cpu().contiguous()
                weight_map[n] = fname(i)
            del t
        if rank == 0:
            save_file(tensors, str(hf_dir / fname(i)), metadata={"format": "pt"})
        del tensors
    if rank == 0:
        total = sum(sizes.values())
        if n_files > 1:
            (hf_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
        cfg = copy.deepcopy(config)
        cfg.router_aux_loss_coef = 0.0          # as in the Trainer checkpoints (see train/moe_model.py)
        cfg.seed = args.seed
        # GPT-2 special tokens, as the Hugging Face Trainer writes them. The model is built
        # without them (MixtralConfig defaults are bos=1, eos=2), and without an
        # <|endoftext|> eos, greedy generation in the QA evaluations runs past the answer.
        cfg.bos_token_id = cfg.eos_token_id = cfg.pad_token_id = EOT_ID
        cfg.architectures = ["MixtralForCausalLM"]
        for attr in ("dtype", "torch_dtype"):
            if hasattr(cfg, attr):
                try:
                    setattr(cfg, attr, str(dtype).split(".")[-1])
                except Exception:
                    pass
        cfg.save_pretrained(hf_dir)
        (hf_dir / "generation_config.json").write_text(json.dumps(
            {"_from_model_config": True, "bos_token_id": EOT_ID, "eos_token_id": [EOT_ID, 2],
             "pad_token_id": EOT_ID, "use_cache": False}, indent=2))
        (hf_dir / "trainer_state.json").write_text(json.dumps(
            {"global_step": step, "max_steps": args.max_steps, "log_history": [],
             "ep_train": True}, indent=1))
        (hf_dir / "ep_args.json").write_text(json.dumps(vars(args), indent=1, default=str))
        # The tokenizer of the Hugging Face Trainer checkpoints: GPT-2 with pad = <|endoftext|>.
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.save_pretrained(hf_dir)
        print(f"[save] kind=hf step={step} dir={hf_dir} dtype={str(dtype).split('.')[-1]} "
              f"files={n_files} gb={total/2**30:.1f} "
              f"secs={time.time()-t0:.0f}", flush=True)
    _barrier(device)
    return hf_dir
