"""Merge the evaluation outputs of one model into its Table 1 row.

Usage:
    python eval/summarize_table1.py runs/s64h512_more1792/eval

Reads every JSON written by eval/eval_checkpoint.py in the directory, and val_ppl.json
written by eval/val_ppl.py if present. Prints Val PPL and the six downstream scores of
Table 1 in percent, each with its standard error from lm-eval, and writes the same
numbers to table1_row.json in the directory.
"""
import json
import sys
from pathlib import Path

# (task, metric, column name) in the order of Table 1.
COLUMNS = [
    ("triviaqa_f1", "token_f1", "TriviaQA F1"),
    ("nq_open_f1", "token_f1", "NQ-Open F1"),
    ("hellaswag", "acc_norm", "HellaSwag acc_norm"),
    ("arc_easy", "acc", "ARC-e acc"),
    ("sciq", "acc", "SciQ acc"),
    ("winogrande", "acc", "WinoGrande acc"),
]


def metric(result: dict, name: str):
    """lm-eval keys look like 'acc,none' or 'token_f1,remove_whitespace'."""
    for key, value in result.items():
        if key.split(",")[0] == name and isinstance(value, (int, float)):
            return float(value)
    return None


def main():
    out_dir = Path(sys.argv[1])
    results = {}
    for f in sorted(out_dir.glob("*.json")):
        if f.name in ("val_ppl.json", "table1_row.json"):
            continue
        results.update(json.loads(f.read_text()).get("results", {}))

    row = {}
    val = out_dir / "val_ppl.json"
    if val.exists():
        v = json.loads(val.read_text())
        row["Val PPL"] = {"value": v["val_ppl"], "val_loss": v["val_loss"]}
        print(f"{'Val PPL':20s} {v['val_ppl']:.2f}   (loss {v['val_loss']:.4f})")
    for task, name, column in COLUMNS:
        if task not in results:
            print(f"{column:20s} missing")
            continue
        value = metric(results[task], name)
        stderr = metric(results[task], f"{name}_stderr")
        row[column] = {"value": round(100 * value, 2),
                       "stderr": None if stderr is None else round(100 * stderr, 2)}
        se = "" if stderr is None else f" +/- {100 * stderr:.2f}"
        print(f"{column:20s} {100 * value:.2f}{se}")
    (out_dir / "table1_row.json").write_text(json.dumps(row, indent=1))
    print(f"wrote {out_dir / 'table1_row.json'}")


if __name__ == "__main__":
    main()
