# No data contamination

The pretraining mixture contains the downstream benchmarks only through their train
splits. `data/tokenize_mixture.py` loads every question-answering and commonsense source
with `split="train"`, and the evaluation of Table 1 scores held-out splits, which are not
part of the mixture:

| Task in Table 1 | Split in the pretraining mixture | Split we evaluate on (examples) |
|---|---|---|
| TriviaQA (rc.nocontext) | train | validation (17,944) |
| NQ-Open | train | validation (3,610) |
| HellaSwag | train | validation (10,042) |
| ARC-Easy | train | test (2,376) |
| SciQ | train | test (1,000) |
| WinoGrande (winogrande_xl) | train | validation (1,267) |

The test splits of TriviaQA, HellaSwag and WinoGrande have no public labels, and NQ-Open
has no test split, so these four tasks are scored on their validation splits. The
mixture also holds the train splits of HotpotQA, WebQuestions, ComplexWebQuestions,
ARC-Challenge, OpenBookQA, PIQA and SocialIQA, which are not evaluated.

The validation perplexity (Val PPL) is measured on 5,000 sequences of the mixture that
`train/data.py` holds out from training: the training rows and the validation rows are
disjoint parts of one random permutation of the mixture.
