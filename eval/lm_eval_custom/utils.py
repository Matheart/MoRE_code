"""Token F1 metric for the open-domain QA tasks of Table 1 (TriviaQA and NQ-Open).

Usage: referenced by triviaqa_f1.yaml and nq_open_f1.yaml as
    process_results: !function utils.triviaqa_token_f1
    process_results: !function utils.nq_open_token_f1
lm-eval calls these once per example with the document and the generated answer.

Both answers are normalized as in SQuAD (lowercase, remove articles, punctuation and
extra whitespace). The F1 of the token overlap is computed against every accepted answer
of the example, and the maximum is returned.
"""

import re
import string
from collections import Counter


def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(s.split())


def _f1_pair(pred: str, gold: str) -> float:
    pt = _normalize(pred).split()
    gt = _normalize(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2 * p * r / (p + r)


def triviaqa_token_f1(doc, results):
    """process_results: max F1 over TriviaQA answer.aliases, read from the document.

    doc_to_target stays the single canonical answer, and the metric still accepts every
    alias.
    """
    pred = results[0] if results else ""
    aliases = doc.get("answer", {}).get("aliases", []) or []
    if not aliases:
        return {"token_f1": 0.0}
    return {"token_f1": max((_f1_pair(pred, a) for a in aliases), default=0.0)}


def nq_open_token_f1(doc, results):
    """process_results: max F1 over the NQ-Open answer list, read from the document."""
    pred = results[0] if results else ""
    aliases = doc.get("answer", []) or []
    if not aliases:
        return {"token_f1": 0.0}
    return {"token_f1": max((_f1_pair(pred, a) for a in aliases), default=0.0)}
