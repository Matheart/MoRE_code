"""Build the 60B-token pretraining mixture (the natural-language recipe of Mixture of Parrots).

Usage (after the two FineWeb-edu pools of data/tokenize_fineweb.py exist in --cache_dir):
    python data/tokenize_mixture.py --cache_dir /data --total_tokens 64000000000 --num_proc 32
    # writes /data/mixture_len1024_tok64000000000_uint16.npy (128 GB)

The training scripts read this file with --data_path.

Sources, written one after another (block-ordered) into one uint16 memmap of 1,024-token
rows; train/data.py samples random rows, so the order on disk does not matter:
    FineWeb-edu        37B tokens, copied from the pools of data/tokenize_fineweb.py
    Cosmopedia         web_samples_v1 (target 12B) and web_samples_v2 (target 2B)
    Wikipedia          20231101.en, 4B unique tokens, written 3 times
    13 task datasets   the train splits of TriviaQA, NQ-Open, HotpotQA, WebQuestions,
                       ComplexWebQuestions, ARC-Easy, ARC-Challenge, HellaSwag,
                       OpenBookQA, PIQA, SciQ, SocialIQA and WinoGrande, each written 3
                       times, as "Question: ...\nAnswer: ..." text where applicable
Only train splits are used, so no evaluation example enters the mixture.

Every document is followed by <|endoftext|> (GPT-2 tokenizer). Cosmopedia web_samples_v1
holds fewer tokens than its target, so the file holds 60,350,334,524 tokens and its last
rows are zeros; train/data.py samples only the first 58,936,654 rows. A mixture that
already exists is not rebuilt.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenize_fineweb import _init_tokenize_worker, _tokenize_chunk


# FineWeb-edu: the first 37B tokens of the two int32 pools of data/tokenize_fineweb.py,
# tokenized with the same GPT-2 tokenizer and 1,024-token packing, cast to uint16.
FINEWEB_POOLS = [
    "fineweb_pool_HuggingFaceFW_fineweb-edu_sample-100BT_len1024_tok30000000000.npy",
    "fineweb_pool_HuggingFaceFW_fineweb-edu_sample-100BT_len1024_tok30000000000_skip30000000000.npy",
]
FINEWEB_REUSE_TOKENS = 37_000_000_000

# Source recipe: (tag, hf_dataset, hf_config, target_unique_tokens, num_copies, extractor)
# target_unique_tokens=None: load the whole train split (small QA sets), tokenize once, copy.
# target_unique_tokens=int: stream and pack exactly that many unique tokens, then copy.
# FineWeb-edu is not in this list; it is copied from the pools (see above).
SOURCES = [
    # ---- Bulk streaming sources ----
    ("cosmopedia_v1", "HuggingFaceTB/cosmopedia", "web_samples_v1",
        12_000_000_000, 1, "text"),
    ("cosmopedia_v2", "HuggingFaceTB/cosmopedia", "web_samples_v2",
         2_000_000_000, 1, "text"),
    ("wikipedia",     "wikimedia/wikipedia",     "20231101.en",
         4_000_000_000, 3, "text"),
    # ---- Train splits of the task datasets (loaded whole, written 3 times) ----
    ("triviaqa",     "trivia_qa",                       "rc.nocontext",  None, 3, "triviaqa"),
    ("nq_open",      "google-research-datasets/nq_open", None,           None, 3, "nq_open"),
    ("hotpotqa",     "hotpotqa/hotpot_qa",              "distractor",    None, 3, "hotpotqa"),
    ("webqs",        "stanfordnlp/web_questions",        None,           None, 3, "web_questions"),
    ("complexwebqs", "divi7007/ComplexWebQuestions_train", None,           None, 3, "text"),
    ("arc_easy",     "allenai/ai2_arc",                  "ARC-Easy",     None, 3, "arc"),
    ("arc_chal",     "allenai/ai2_arc",                  "ARC-Challenge",None, 3, "arc"),
    ("hellaswag",    "Rowan/hellaswag",                  None,           None, 3, "hellaswag"),
    ("openbookqa",   "allenai/openbookqa",               "main",         None, 3, "openbookqa"),
    ("piqa",         "lighteval/piqa",                   "plain_text",   None, 3, "piqa"),
    ("sciq",         "allenai/sciq",                     None,           None, 3, "sciq"),
    ("siqa",         "lighteval/siqa",                   None,           None, 3, "siqa"),
    ("winogrande",   "allenai/winogrande",               "winogrande_xl",None, 3, "winogrande"),
]


def _extract(ex: dict, kind: str) -> str:
    """Render a HF example as a single text string."""
    if kind == "text":
        return ex["text"]
    if kind == "triviaqa":
        ans = ex["answer"].get("value") or ""
        return f"Question: {ex['question']}\nAnswer: {ans}"
    if kind == "nq_open":
        ans = ex["answer"][0] if ex["answer"] else ""
        return f"Question: {ex['question']}\nAnswer: {ans}"
    if kind == "hotpotqa":
        return f"Question: {ex['question']}\nAnswer: {ex['answer']}"
    if kind == "web_questions":
        ans = ex["answers"][0] if ex["answers"] else ""
        return f"Question: {ex['question']}\nAnswer: {ans}"
    if kind == "complexwebqs":
        ans = ex.get("answer") or ""
        return f"Question: {ex['question']}\nAnswer: {ans}"
    if kind == "arc":
        choices = ex["choices"]
        try:
            i = choices["label"].index(ex["answerKey"])
            ans = choices["text"][i]
        except (ValueError, KeyError):
            ans = ""
        return f"Question: {ex['question']}\nAnswer: {ans}"
    if kind == "hellaswag":
        return f"{ex['ctx']} {ex['endings'][int(ex['label'])]}"
    if kind == "openbookqa":
        choices = ex["choices"]
        i = choices["label"].index(ex["answerKey"])
        ans = choices["text"][i]
        return f"Question: {ex['question_stem']}\nAnswer: {ans}"
    if kind == "piqa":
        ans = [ex["sol1"], ex["sol2"]][ex["label"]]
        return f"Question: {ex['goal']}\nAnswer: {ans}"
    if kind == "sciq":
        return f"Question: {ex['question']}\nAnswer: {ex['correct_answer']}"
    if kind == "siqa":
        keys = {"1": "answerA", "2": "answerB", "3": "answerC"}
        ans = ex[keys[ex["label"].strip()]]
        return f"Context: {ex['context']}\nQuestion: {ex['question']}\nAnswer: {ans}"
    if kind == "winogrande":
        return ex["sentence"].replace("_", ex[f"option{ex['answer']}"])
    raise ValueError(f"Unknown extractor: {kind}")


def _pack_bulk_to_memmap(
    flat, start, n_target, dataset_name, dataset_config, extractor,
    tokenizer_name, num_proc, doc_chunk_size, hf_cache, log_prefix,
):
    """Stream-tokenize a bulk source into the memmap. Returns tokens written."""
    from datasets import load_dataset
    ds = load_dataset(
        dataset_name, dataset_config, split="train", streaming=True, cache_dir=hf_cache,
    )

    def doc_chunks():
        chunk = []
        for ex in ds:
            chunk.append(_extract(ex, extractor))
            if len(chunk) >= doc_chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    pos = start
    end = start + n_target
    last_report = pos
    t0 = time.time()
    with Pool(num_proc, initializer=_init_tokenize_worker, initargs=(tokenizer_name,)) as pool:
        for token_list in pool.imap(_tokenize_chunk, doc_chunks(), chunksize=1):
            n = len(token_list)
            remaining = end - pos
            if n >= remaining:
                flat[pos:pos + remaining] = token_list[:remaining]
                pos = end
                break
            flat[pos:pos + n] = token_list
            pos += n
            if pos - last_report >= 500_000_000:
                elapsed = time.time() - t0
                rate = (pos - start) / elapsed / 1e6
                eta_h = (end - pos) / max(1.0, (pos - start) / elapsed) / 3600
                print(f"  [{log_prefix}] {(pos-start)/1e9:.2f}/{n_target/1e9:.2f}B "
                      f"| {rate:.1f} M tok/s | ETA {eta_h:.2f} h", flush=True)
                last_report = pos

    written = pos - start
    elapsed = time.time() - t0
    print(f"  [{log_prefix}] DONE {written:,} tokens in {elapsed/60:.1f} min "
          f"({written/elapsed/1e6:.2f} M tok/s)", flush=True)
    return written


def _pack_qa_to_memmap(
    flat, start, dataset_name, dataset_config, extractor, num_copies,
    tokenizer_name, hf_cache, log_prefix,
):
    """Tokenize a small QA dataset fully, then write num_copies replicas."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = tok.eos_token_id

    ds = load_dataset(dataset_name, dataset_config, split="train", cache_dir=hf_cache)
    texts = [_extract(ex, extractor) for ex in ds]
    print(f"  [{log_prefix}] {len(texts):,} examples, tokenizing...", flush=True)

    id_lists = tok(texts, add_special_tokens=False)["input_ids"]
    flat_tokens: list[int] = []
    for ids in id_lists:
        flat_tokens.extend(ids)
        flat_tokens.append(eos)

    n_unique = len(flat_tokens)
    arr_unique = np.asarray(flat_tokens, dtype=flat.dtype)
    pos = start
    for _ in range(num_copies):
        flat[pos:pos + n_unique] = arr_unique
        pos += n_unique
    print(f"  [{log_prefix}] DONE {n_unique:,} unique x {num_copies} "
          f"= {n_unique*num_copies:,} tokens", flush=True)
    return pos - start


def _copy_fineweb_pools_to_memmap(flat, start, max_length, n_tokens, cache_dir, log_prefix):
    """Slice n_tokens from the existing int32 FineWeb-edu pools and cast to flat.dtype.

    Operates row-by-row using the open_memmap of each source pool. Verifies all token
    IDs fit in the destination dtype (gpt2 vocab=50257 < uint16 max=65535).
    """
    pools = [np.load(str(Path(cache_dir) / fname), mmap_mode="r") for fname in FINEWEB_POOLS]
    n_rows_target = n_tokens // max_length
    available = sum(len(p) for p in pools)
    if n_rows_target > available:
        raise ValueError(f"need {n_rows_target} rows but pools have {available}")

    pos = start
    rows_remaining = n_rows_target
    t0 = time.time()
    last_report = 0
    chunk_rows = 65536  # 64K rows x 1024 = 64M tokens per chunk
    written_rows = 0
    for p in pools:
        if rows_remaining <= 0:
            break
        take = min(rows_remaining, len(p))
        for r0 in range(0, take, chunk_rows):
            r1 = min(r0 + chunk_rows, take)
            block = p[r0:r1]
            if flat.dtype != block.dtype:
                if block.max() > np.iinfo(flat.dtype).max:
                    raise OverflowError(
                        f"token id {block.max()} exceeds {flat.dtype} max {np.iinfo(flat.dtype).max}"
                    )
                block = block.astype(flat.dtype, copy=False)
            n = (r1 - r0) * max_length
            flat[pos:pos + n] = block.reshape(-1)
            pos += n
            written_rows += (r1 - r0)
            if written_rows - last_report >= 1_000_000:
                elapsed = time.time() - t0
                done_tok = written_rows * max_length
                rate = done_tok / elapsed / 1e6
                print(f"  [{log_prefix}] {done_tok/1e9:.2f}/{n_tokens/1e9:.2f}B "
                      f"copied | {rate:.0f} M tok/s", flush=True)
                last_report = written_rows
        rows_remaining -= take
    written = pos - start
    print(f"  [{log_prefix}] DONE {written:,} tokens in {(time.time()-t0)/60:.1f} min",
          flush=True)
    return written


def build_mixture(
    tokenizer_name, max_length, total_tokens, cache_dir,
    num_proc, doc_chunk_size, dtype_name,
):
    dtype = {"uint16": np.uint16, "int32": np.int32}[dtype_name]
    bytes_per_tok = np.dtype(dtype).itemsize

    cache_path = Path(cache_dir) / f"mixture_len{max_length}_tok{total_tokens}_{dtype_name}.npy"
    if cache_path.exists():
        print(f"Mixture pool already cached at {cache_path}")
        return cache_path

    target_rows = total_tokens // max_length
    actual_tokens = target_rows * max_length
    disk_gb = actual_tokens * bytes_per_tok / 1e9
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print("Building the pretraining mixture")
    print(f"  shape   = ({target_rows:,}, {max_length})  {dtype_name}  {disk_gb:.1f} GB")
    print(f"  output  = {cache_path}")
    print(f"  workers = {num_proc}")

    arr = np.lib.format.open_memmap(
        str(cache_path), mode="w+", dtype=dtype, shape=(target_rows, max_length)
    )
    flat = arr.reshape(-1)
    hf_cache = str(Path(cache_dir) / "hf_datasets")

    pos = 0
    # ---- FineWeb-edu: reuse existing int32 pools (no retokenize) ----
    print(f"\n=== fineweb_edu (reuse from {FINEWEB_POOLS}) ===", flush=True)
    pos += _copy_fineweb_pools_to_memmap(
        flat, pos, max_length, FINEWEB_REUSE_TOKENS, cache_dir, log_prefix="fineweb_edu",
    )

    for tag, ds_name, ds_cfg, n_tok, n_copies, extractor in SOURCES:
        print(f"\n=== {tag} ({ds_name} / {ds_cfg}) ===", flush=True)
        if n_tok is None:
            written = _pack_qa_to_memmap(
                flat, pos, ds_name, ds_cfg, extractor, n_copies,
                tokenizer_name, hf_cache, log_prefix=tag,
            )
        else:
            unique_start = pos
            unique_n = _pack_bulk_to_memmap(
                flat, pos, n_tok, ds_name, ds_cfg, extractor,
                tokenizer_name, num_proc, doc_chunk_size, hf_cache,
                log_prefix=tag,
            )
            for c in range(1, n_copies):
                copy_pos = unique_start + c * unique_n
                flat[copy_pos:copy_pos + unique_n] = flat[unique_start:unique_start + unique_n]
                print(f"  [{tag}] copy {c+1}/{n_copies} written at offset {copy_pos:,}",
                      flush=True)
            written = unique_n * n_copies
        pos += written
        if pos > actual_tokens:
            print(f"  WARN: pos {pos:,} > target {actual_tokens:,}, truncating", flush=True)
            pos = actual_tokens
            break

    arr.flush()
    print(f"\nDone: wrote {pos:,} / {actual_tokens:,} tokens to {cache_path}")
    return cache_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer_name", default="gpt2")
    p.add_argument("--total_tokens", type=int, default=64_000_000_000)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--num_proc", type=int, default=16)
    p.add_argument("--doc_chunk_size", type=int, default=64)
    p.add_argument("--cache_dir", required=True,
                   help="directory with the two FineWeb-edu pools; the mixture is written here")
    p.add_argument("--dtype", choices=["uint16", "int32"], default="uint16",
                   help="uint16 halves disk + I/O; safe for vocab<65536 (gpt2=50257).")
    args = p.parse_args()

    cache_dir = args.cache_dir
    print(f"Cache dir: {cache_dir}")
    t0 = time.time()
    cache_path = build_mixture(
        tokenizer_name=args.tokenizer_name,
        max_length=args.max_length,
        total_tokens=args.total_tokens,
        cache_dir=cache_dir,
        num_proc=args.num_proc,
        doc_chunk_size=args.doc_chunk_size,
        dtype_name=args.dtype,
    )
    print(f"\nTotal wall time: {(time.time()-t0)/3600:.2f} h")
    print(f"Output: {cache_path}")


if __name__ == "__main__":
    main()
