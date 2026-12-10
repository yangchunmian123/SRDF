# TCSE-AASIST reference results

The following values are reported in the accompanying AAAI 2027 paper for the
canonical seed-42 run. They are reference values, not measurements produced
during repository preparation. The author-provided epoch-12 paper checkpoint
has been exported and checked for tensor/output compatibility. A completed
release validation, including a new training run, is reported separately in
[REPRODUCTION.md](REPRODUCTION.md), with measured differences preserved.

All table entries are **EER (%)**, lower is better. Scores are higher for
bona fide audio. Overall, Seen and Unseen pool the corresponding spoof scores
against all bona fide scores; each per-system EER uses that system's spoofs
against all bona fide scores. Each reported EER has its own operating threshold.

## Strict source-disjoint evaluation (71,504 utterances)

| Representation / detector | Overall | Seen | Unseen | S0 | S1 | S2 | S3 | S4 | S5 | S6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TCSE-AASIST** | **2.332** | 0.011 | **3.323** | 0.000 | 0.011 | 0.000 | 1.924 | 6.366 | 0.269 | 0.257 |
| ILD + wrapped IPD, AASIST | 2.554 | 0.045 | 3.846 | - | - | - | 2.350 | 8.167 | 0.257 | 0.313 |

## Full unseen-generator stress test (391,724 utterances)

| Representation / detector | Overall | Seen | Unseen | S0 | S1 | S2 | S3 | S4 | S5 | S6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TCSE-AASIST** | **3.178** | 0.011 | **3.310** | 0.000 | 0.011 | 0.000 | 1.939 | 6.366 | 0.269 | 0.239 |
| ILD + wrapped IPD, AASIST | 3.659 | 0.045 | 3.873 | 0.045 | 0.045 | 0.011 | 2.355 | 8.302 | 0.267 | 0.366 |

The Strict TCSE row and Full overall/unseen TCSE entries come from the paper's
Table 1. The complete TCSE rows also appear in the supplementary table
"Complete EER of TCSE-AASIST under the strict source-disjoint protocol and the
full unseen-generator stress test" (`tab:supp_tcse_protocols`).
Wrapped-IPD Strict aggregates come from Table 2; remaining wrapped-IPD entries
are retained from the original repository results. Baseline per-utterance scores and
checkpoints are not included, so those baseline entries have not been
independently recomputed.

## Interpretation

Strict retains held-out sources for every generator. S3-S6 are also absent
from training. Full additionally includes S3-S6 reconstructions of train/dev
sources and serves as a complementary generator stress test. Their overall
EERs are not interchangeable because the evaluation mixtures differ.

The paper's multi-seed analysis reports comparable mean overall EER for
unit-circle and wrapped IPD; the seed-42 improvement is not a universal
accuracy gain across random initializations. Generator-wise advantages also
vary. See the paper for the full detector comparison and multi-seed analysis.

## Recomputing results

```bash
python -m src.eval_full --checkpoint checkpoints/tcse_aasist.pt --dataset_root /path/to/SRDF_AUDIO --protocol data/protocol_eval.tsv.gz --output_dir runs/eval
python -m src.eval_strict --scores runs/eval/scores.tsv --protocol data/protocol_eval.tsv.gz
```

`summary.json` stores EER as a fraction; `summary_strict.json` stores percent.
No score is discarded. Misaligned protocols or non-finite scores are errors.
