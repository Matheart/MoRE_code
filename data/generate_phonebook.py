"""Generate a phonebook memorization dataset (train.json and test.json) for train/train_phonebook.py.

Usage:
    python data/generate_phonebook.py --num_examples_train 300000 --num_examples_test 1000 \
        --sequence_length 16 --seed 42 --save_path datasets/
    # writes datasets/phonebook_300000_seed42/{train,test}.json

The paper uses sizes from 2K to 5M records, all with seed 42 and 1,000 test records.

Each record is the string "$abcde|12345678.": a five-letter lowercase name, the separator,
an eight-digit number and the end symbol. That is exactly 16 tokens, so no padding is
needed at --sequence_length 16. The vocabulary has 40 symbols: digits 0-9 (ids 0-9),
"$" (10, begin), "." (11, end), "|" (12, separator), "*" (13, padding) and a-z (14-39).

Names are taken in lexicographic order (aaaaa, aaaab, ...), and the numbers are the first
N entries of a random permutation of all 10^8 eight-digit strings, so names and numbers
are both unique. The records are then shuffled. The test set is 1,000 records drawn from
the training set, because the task is memorization: a model passes when it reproduces the
numbers of the records it was trained on.

Output format (JSON): "input" (strings), "input_ids" (lists of token ids) and "mask"
(1 for the tokens that enter the loss, 0 for padding).

The permutation of the 10^8 numbers is held in memory as Python strings, which needs
about 8 GB of RAM. The random calls follow the original generator exactly, so a given
seed gives the same files.
"""
import argparse
import itertools
import json
import os
import random
import string
from pathlib import Path

import numpy as np


def build_vocab():
    digits = {str(i): i for i in range(10)}
    symbols = {"$": 10, ".": 11, "|": 12, "*": 13}
    letters = {c: 14 + i for i, c in enumerate(string.ascii_lowercase)}
    to_token = {**digits, **symbols, **letters}
    to_char = {v: k for k, v in to_token.items()}
    return to_token, to_char


def create_phonebook(num_train: int, num_test: int, sequence_length: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    to_token, to_char = build_vocab()
    pad = to_token["*"]

    names = ["".join(t) for t in itertools.product(string.ascii_lowercase, repeat=5)]
    numbers = ["".join(t) for t in itertools.product([str(i) for i in range(10)], repeat=8)]
    random.shuffle(numbers)
    if num_train > len(names):
        raise ValueError(f"at most {len(names)} unique names")

    inputs, input_ids, masks = [], [], []
    for i in range(num_train):
        ids = [to_token[c] for c in f"${names[i]}|{numbers[i]}."]
        if len(ids) > sequence_length:
            raise ValueError(f"a record has {len(ids)} tokens; use --sequence_length >= {len(ids)}")
        full = ids + [pad] * (sequence_length - len(ids))
        inputs.append("".join(to_char[t] for t in full))
        input_ids.append(full)
        masks.append([1] * len(ids) + [0] * (sequence_length - len(ids)))

    rows = list(zip(inputs, input_ids, masks))
    random.shuffle(rows)
    inputs, input_ids, masks = zip(*rows)

    test_indices = set(random.sample(range(num_train), num_test))
    test_rows = [i for i in range(num_train) if i in test_indices]     # training order
    train = {"input": inputs, "input_ids": input_ids, "mask": masks}
    test = {"input": [inputs[i] for i in test_rows],
            "input_ids": [input_ids[i] for i in test_rows],
            "mask": [masks[i] for i in test_rows]}
    return train, test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_examples_train", type=int, default=20_000)
    p.add_argument("--num_examples_test", type=int, default=1_000)
    p.add_argument("--sequence_length", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_path", type=str, default="datasets/")
    args = p.parse_args()

    train, test = create_phonebook(args.num_examples_train, args.num_examples_test,
                                   args.sequence_length, args.seed)
    out = Path(args.save_path) / f"phonebook_{args.num_examples_train}_seed{args.seed}"
    os.makedirs(out, exist_ok=True)
    for name, data in (("train.json", train), ("test.json", test)):
        with open(out / name, "w") as f:
            json.dump(data, f)
        print(f"saved {out / name}", flush=True)


if __name__ == "__main__":
    main()
