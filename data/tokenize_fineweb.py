"""Tokenize FineWeb-edu into packed int32 token pools, the first stage of the pretraining mixture.

Usage (the two pools the mixture reads, about 120 GB each):
    python data/tokenize_fineweb.py --cache_dir /data --pool_tokens 30000000000 --num_proc 32
    python data/tokenize_fineweb.py --cache_dir /data --pool_tokens 30000000000 \
        --skip_tokens 30000000000 --num_proc 32
    # writes /data/fineweb_pool_HuggingFaceFW_fineweb-edu_sample-100BT_len1024_tok30000000000.npy
    #    and /data/fineweb_pool_HuggingFaceFW_fineweb-edu_sample-100BT_len1024_tok30000000000_skip30000000000.npy

Then run data/tokenize_mixture.py with the same --cache_dir, which copies the first 37B
tokens of these two pools into the mixture.

Documents of HuggingFaceFW/fineweb-edu (config sample-100BT, train split) are streamed in
order, tokenized in parallel with the GPT-2 tokenizer, each followed by <|endoftext|>,
and packed contiguously into rows of 1,024 tokens of an int32 numpy memmap. Documents
cross row boundaries. --skip_tokens streams and discards that many tokens first, which
gives a pool that continues an earlier one without overlap. A pool that already exists
is not rebuilt.
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np


# Worker globals, set by _init_tokenize_worker in each process
_WORKER_TOKENIZER = None
_WORKER_EOS = None


def _init_tokenize_worker(tokenizer_name: str):
    global _WORKER_TOKENIZER, _WORKER_EOS
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _WORKER_TOKENIZER = tok
    _WORKER_EOS = tok.eos_token_id


def _tokenize_chunk(texts: list[str]) -> list[int]:
    """Tokenize a batch of docs, concat with EOS between each. Returns flat list."""
    tok = _WORKER_TOKENIZER
    eos = _WORKER_EOS
    # Batched call is faster than per-doc calls
    id_lists = tok(texts, add_special_tokens=False)["input_ids"]
    out: list[int] = []
    for ids in id_lists:
        out.extend(ids)
        out.append(eos)
    return out


def build_fineweb_pool(
    tokenizer_name: str,
    max_length: int,
    pool_tokens: int,
    cache_dir: str,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-100BT",
    num_proc: int = 16,
    doc_chunk_size: int = 64,
    skip_tokens: int = 0,
) -> Path:
    """Build a large packed token pool from FineWeb-edu, using a multiprocessing pool.

    Streams docs from HF, tokenizes in parallel, packs contiguously into an
    np.lib.format.open_memmap array on disk. Builds once; subsequent runs load
    the cached file and slice for train/val.

    skip_tokens: stream-and-discard the first N tokens before packing. Use to
    build non-overlapping pools that extend an earlier pool (e.g. tokens 30B-60B
    of sample-100BT). Tagged into the cache filename so pools with different
    offsets cache to distinct paths.
    """
    ds_tag = dataset_name.replace("/", "_")
    cfg_tag = dataset_config or "default"
    skip_tag = f"_skip{skip_tokens}" if skip_tokens > 0 else ""
    cache_path = Path(cache_dir) / f"fineweb_pool_{ds_tag}_{cfg_tag}_len{max_length}_tok{pool_tokens}{skip_tag}.npy"

    if cache_path.exists():
        print(f"FineWeb pool already cached at {cache_path}")
        return cache_path

    from datasets import load_dataset

    target_rows = pool_tokens // max_length
    total_tokens = target_rows * max_length
    disk_gb = total_tokens * 4 / 1e9

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Building FineWeb pool")
    print(f"  dataset = {dataset_name} / {dataset_config}")
    print(f"  shape   = ({target_rows:,}, {max_length})   int32   {disk_gb:.1f} GB on disk")
    print(f"  output  = {cache_path}")
    print(f"  workers = {num_proc}")
    if skip_tokens > 0:
        print(f"  skip    = {skip_tokens:,} tokens before packing")

    arr = np.lib.format.open_memmap(
        str(cache_path), mode="w+", dtype=np.int32, shape=(target_rows, max_length),
    )
    flat = arr.reshape(-1)

    hf_cache = str(Path(cache_dir) / "hf_datasets")
    ds = load_dataset(
        dataset_name, dataset_config, split="train", streaming=True, cache_dir=hf_cache,
    )

    def doc_chunks():
        chunk: list[str] = []
        for ex in ds:
            chunk.append(ex["text"])
            if len(chunk) >= doc_chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    pos = 0
    last_report = 0
    skipped = 0
    skip_last_report = 0
    t0 = time.time()
    try:
        with Pool(num_proc, initializer=_init_tokenize_worker, initargs=(tokenizer_name,)) as pool:
            for token_list in pool.imap(_tokenize_chunk, doc_chunks(), chunksize=1):
                if skipped < skip_tokens:
                    n_avail = len(token_list)
                    if skipped + n_avail <= skip_tokens:
                        skipped += n_avail
                        if skipped - skip_last_report >= 500_000_000:
                            elapsed = time.time() - t0
                            rate = skipped / elapsed / 1e6
                            print(f"  skip: {skipped/1e9:.2f}B / {skip_tokens/1e9:.2f}B "
                                  f"({skipped/skip_tokens:.1%}) | {rate:.1f} M tok/s",
                                  flush=True)
                            skip_last_report = skipped
                        continue
                    keep_from = skip_tokens - skipped
                    token_list = token_list[keep_from:]
                    skipped = skip_tokens
                    print(f"  skip done: discarded {skipped:,} tokens, starting pool fill", flush=True)
                n = len(token_list)
                remaining = total_tokens - pos
                if n >= remaining:
                    flat[pos:pos + remaining] = token_list[:remaining]
                    pos = total_tokens
                    break
                flat[pos:pos + n] = token_list
                pos += n
                if pos - last_report >= 500_000_000:  # log every 500M tokens
                    elapsed = time.time() - t0
                    rate = pos / elapsed / 1e6
                    eta_h = (total_tokens - pos) / (pos / elapsed) / 3600
                    print(f"  {pos/1e9:.2f}B / {total_tokens/1e9:.2f}B "
                          f"({pos/total_tokens:.1%}) | {rate:.1f} M tok/s | ETA {eta_h:.2f} h",
                          flush=True)
                    last_report = pos
    finally:
        arr.flush()

    elapsed = time.time() - t0
    print(f"Done: wrote {pos:,} tokens in {elapsed/3600:.2f} h "
          f"({pos/elapsed/1e6:.2f} M tok/s)")
    print(f"Saved pool to {cache_path}")
    return cache_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache_dir", required=True, help="output directory of the pools")
    parser.add_argument("--tokenizer_name", default="gpt2")
    parser.add_argument("--dataset_name", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset_config", default="sample-100BT")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--pool_tokens", type=int, default=30_000_000_000)
    parser.add_argument("--skip_tokens", type=int, default=0,
                        help="stream and discard this many tokens before packing")
    parser.add_argument("--num_proc", type=int, default=16)
    parser.add_argument("--doc_chunk_size", type=int, default=64, help="documents per worker task")
    args = parser.parse_args()

    t0 = time.time()
    path = build_fineweb_pool(
        tokenizer_name=args.tokenizer_name,
        max_length=args.max_length,
        pool_tokens=args.pool_tokens,
        cache_dir=args.cache_dir,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        num_proc=args.num_proc,
        doc_chunk_size=args.doc_chunk_size,
        skip_tokens=args.skip_tokens,
    )
    print(f"wrote {path} in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
