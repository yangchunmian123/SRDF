# Release validation

Completed 2026-12-05 (UTC) on the fixed `SRDF_fixed_20261027` snapshot.
All 711,944 audio files passed ZIP CRC and manifest SHA-256 checks. The
training/development/Full/Strict protocols contain 295,024/25,196/391,724/71,504
rows. Protocol hashes match the indexes in this release.

## Measured EER

All entries are EER (%). The paper checkpoint is the author-provided epoch-12
model. The retrained model was initialized from scratch with seed 42.

| Protocol | Metric | Paper | Paper checkpoint rerun | Retrained |
| --- | --- | ---: | ---: | ---: |
| Strict | overall | 2.332 | 2.333536 | 2.506154 |
| Strict | seen | 0.011 | 0.011188 | 0.022376 |
| Strict | unseen | 3.323 | 3.322891 | 3.543858 |
| Strict | S0 | 0.000 | 0.000000 | 0.022376 |
| Strict | S1 | 0.011 | 0.011188 | 0.033565 |
| Strict | S2 | 0.000 | 0.000000 | 0.000000 |
| Strict | S3 | 1.924 | 1.924368 | 2.226449 |
| Strict | S4 | 6.366 | 6.366077 | 6.735288 |
| Strict | S5 | 0.269 | 0.268516 | 0.391586 |
| Strict | S6 | 0.257 | 0.257328 | 0.514657 |
| Full | overall | 3.178 | 3.178277 | 3.421233 |
| Full | unseen | 3.310 | 3.309530 | 3.557843 |

Comparison uses the paper's three-decimal precision (0.0005 percentage points).
The paper-checkpoint rerun differs for Strict overall by +0.001535786 percentage points.

### Additional Full generator metrics

The supplied camera-ready supplement includes the complete Full TCSE row
(`tab:supp_tcse_protocols`). Its reference values are compared here with the
measured results; no historical measurement has been changed.

| Full metric | Paper supplement | Paper checkpoint rerun | Retrained |
| --- | ---: | ---: | ---: |
| seen | 0.011 | 0.011188 | 0.022376 |
| S0 | 0.000 | 0.000000 | 0.022376 |
| S1 | 0.011 | 0.011188 | 0.033565 |
| S2 | 0.000 | 0.000000 | 0.000000 |
| S3 | 1.939 | 1.940602 | 2.263099 |
| S4 | 6.366 | 6.366077 | 6.935377 |
| S5 | 0.269 | 0.268516 | 0.402775 |
| S6 | 0.239 | 0.239345 | 0.537033 |

Full S3 differs by +0.001602070 percentage points. Of the 20 unique TCSE EER
cells across Strict and Full, 18 agree with the supplied paper/supplement at
three decimals; Strict overall and Full S3 differ. This is distinct from the
12 main-table cells, of which 11 agree.

Full inference was followed by Strict slicing with validated row identities and
100% alignment; every score was finite. The independent direct-Strict run was
also aligned by audio path: 71,488/71,504 scores were exactly equal;
the maximum score difference was 0.116798401.

The score differences were confined to direct Strict's final 16-sample partial
batch. Both routes produced the same Strict EER metrics.

## Training and environment

The unchanged recipe used batch 256, balanced weighted sampling, cross-entropy,
Adam with lr 1e-4 and weight decay 1e-5, a 0.5 lr multiplier every 10 epochs,
a 30-epoch limit and patience 5. No training or development subset was used.
The run completed 15 epochs and selected epoch 10 by development EER.
The selected model was evaluated on all Full scores and the complete Strict subset.

Python 3.10.22, PyTorch 2.1.2,
TorchAudio 2.1.2, CUDA 12.1,
cuDNN 8902, NumPy 1.26.3 and RTX 3090 24 GB.
Training and paper-model testing used separate GPUs. The account RAM limit was
64 GiB. Evaluation used batch 64 and four data-loader workers. Matmul TF32 was
disabled, cuDNN TF32 enabled, and cuDNN benchmark disabled, as in the recorded defaults.

Concurrent Full evaluations approached the account's shared-memory limit. The
partial retrained-model pass was stopped, and that model was subsequently
evaluated from the start with the same batch size, workers, protocol and device
after the paper-model pass completed. The table uses complete evaluations.

### Evaluation memory fix

The release evaluator stores independent NumPy score/label arrays. Earlier
NumPy views kept Torch tensor storage alive across batches. The ownership fix
preserves score dtype, labels and model arithmetic. A synthetic 128-batch
diagnostic produced identical score and label hashes before/after the change.
The paper checkpoint was then evaluated again on all 391,724 Full utterances:
the complete score file was byte-identical to the baseline, and every Full/Strict
metric was exactly equal. All 19 unit tests also passed after the change.
The sampled account shared-memory peak during the fixed full evaluation was 0.362 GiB
(two-second sampling); the account limit remained 64 GiB.

## Numerical observations

The original training implementation compares raw development EER using strict
`<`. Near-zero floating-point differences (around 1e-17) updated the best model
and reset early stopping in this run. The supplied selection rule was retained
throughout this validation; the selected epoch is recorded above.

This release normalizes metric input arrays to float64; the historical training
helper passed float32 arrays to the earlier metric implementation. The finite-threshold
interpolation formula is retained. This validation used the metric implementation
in the supplied code archive throughout, with the raw selection history retained.

The same-GPU, same-batch replay of 16 near-threshold clips reproduced the
scores exactly. Disabling TF32 changed one cross-class ranking in that diagnostic
set. Recomputing the direct-Strict scores with the original EER implementation
and six-decimal score text preserved the resulting EER. The historical paper
per-utterance scores were unavailable for comparison, so the cause of any
remaining paper/rerun difference is unresolved. These diagnostics used the
specified subset; the benchmark table above uses complete evaluations.

## Checkpoint identity and retained evidence

The 246 state tensors match the author's original training checkpoint.
The paper weights retain their original identity and role. The new model is
saved separately as `retrained_seed42.pt` in the reproduction evidence bundle.
The validation archive retains both Full score files, the direct-Strict scores,
summaries, training history, commands, environment and per-file hashes.

To repeat the release recipe, follow the training and evaluation commands in
[README.md](README.md). [RESULTS.md](RESULTS.md) preserves published reference values.

## Final code-and-checkpoint packaging check

On 2026-12-07, the public source was narrowed to the paper's AASIST models.
Unused FFN/attention-pooling, FBSA, spatial-consistency and focal-loss branches
were removed. The paper checkpoint binary and all protocol files were preserved.
Training now selects the TCSE JSON recipe by default; the explicit paper recipe
and its model arithmetic are unchanged.

Against the fully evaluated source version, CPU checks confirmed identical
seed-42 initial tensors and RNG state, training logits, gradients, and model
state after one Adam update. The bundled paper model produced bit-identical
features and logits for the checked batch sizes 1 and 2. All 246 state tensors
remain compatible. The four provided feature recipes produced finite outputs
with the documented dimensions. This check covers the source cleanup; the
complete GPU benchmark measurements remain the completed runs reported above.
