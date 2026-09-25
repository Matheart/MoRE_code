"""Datasets for training and evaluation: the phonebook JSON files and the 60B-token mixture.

Usage:
    from train.data import PhoneDataset, build_mixture_train_val
    train = PhoneDataset("datasets/phonebook_300000_seed42/train.json")
    train, val = build_mixture_train_val("/data/mixture_len1024_tok64000000000_uint16.npy",
                                         num_train_tokens=60_000_000_000,
                                         num_val_tokens=5_120_000, seed=42)

PhoneDataset reads the files written by data/generate_phonebook.py. Labels equal the
input ids, with padding positions set to -100.

build_mixture_train_val samples disjoint training and validation rows of the memory-mapped
mixture file written by data/tokenize_mixture.py. The file is block-ordered by source
(FineWeb-edu, then Cosmopedia, Wikipedia and the QA training sets), so a contiguous slice
would contain one source only. We draw one random permutation of the valid rows with
numpy.random.default_rng(seed), take the first rows for training and the next ones for
validation, and sort each index set so that reads from the memory map stay sequential.
The data loader shuffles the order during training. With the arguments of the paper
(60B training tokens, 5,120,000 validation tokens, seed 42) the validation set is the
5,000-sequence held-out set of Table 1.
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

# Rows of the mixture file that hold data. The builder wrote 60,350,334,524 of the
# 64B-token target (one Cosmopedia split holds fewer tokens than requested), so the
# last rows of the file are zeros and must not be sampled.
MIXTURE_VALID_ROWS = 58_936_654


class PhoneDataset(Dataset):
    """Phonebook examples "$abcde|12345678." as token ids, loss on the unpadded part."""

    def __init__(self, data_path: str):
        with open(data_path, "r") as f:
            data = json.load(f)
        self.input_ids = [torch.tensor(x, dtype=torch.long) for x in data["input_ids"]]
        self.masks = [torch.tensor(x, dtype=torch.long) for x in data["mask"]]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        input_ids = self.input_ids[idx]
        labels = input_ids.clone()
        labels[self.masks[idx] == 0] = -100
        return {"input_ids": input_ids, "labels": labels}


class IndexedMmapDataset(Dataset):
    """Rows `indices` of a (rows, seq_len) memory-mapped token array."""

    def __init__(self, data: np.ndarray, indices: np.ndarray):
        self.data = data
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        row = self.data[int(self.indices[idx])]
        input_ids = torch.from_numpy(row.astype(np.int64))
        return {"input_ids": input_ids, "labels": input_ids.clone()}


def build_mixture_train_val(data_path: str, max_length: int = 1024,
                            num_train_tokens: int = 60_000_000_000,
                            num_val_tokens: int = 5_120_000,
                            valid_rows: int | None = MIXTURE_VALID_ROWS,
                            seed: int = 42) -> tuple[Dataset, Dataset]:
    """Disjoint random training and validation rows of the mixture file."""
    data = np.load(str(data_path), mmap_mode="r")
    n_total = min(valid_rows or len(data), len(data))
    perm = np.random.default_rng(seed).permutation(n_total)

    n_train_rows = num_train_tokens // max_length
    n_val_rows = num_val_tokens // max_length
    if n_train_rows + n_val_rows > n_total:
        raise ValueError(f"requested {n_train_rows + n_val_rows} rows but the mixture has "
                         f"only {n_total} valid rows")

    train_idx = np.sort(perm[:n_train_rows])
    val_idx = np.sort(perm[n_train_rows:n_train_rows + n_val_rows])
    print(f"mixture: {n_total:,} valid rows, sampled {len(train_idx):,} train + "
          f"{len(val_idx):,} val (seed={seed})")
    return IndexedMmapDataset(data, train_idx), IndexedMmapDataset(data, val_idx)
