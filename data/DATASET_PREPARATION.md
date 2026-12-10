# SRDF data and protocols

## Included indexes and audio access

This repository includes the original train/dev/Full/Strict protocol indexes
and `systems.tsv`. The gzip files decompress byte-for-byte to the original
`metadata/split/` TSV files in the SRDF preparation archive. SHA-256 values and
row counts are recorded in [protocols.json](protocols.json).

Audio is distributed separately through the paper's
[SRDF dataset landing page](https://huggingface.co/datasets/yangchunmian123/SRDF).
Use the fixed SRDF waveform package and follow the access information there.
The source repository and indexes alone do not reproduce the waveform
generation pipeline. Original rendering scripts, conditioning inputs,
checkpoint versions and generation seeds are not included here, so rerunning
the seven upstream generators is not an exact substitute for the fixed audio.

Use the extracted package root as `--dataset_root`; keep each indexed path
unchanged. The loader reads `.tsv` and `.tsv.gz` directly. Do not extract audio
inside Git-tracked folders.

```bash
python -m src.check_data --verify_bundled
python -m src.check_data --protocol data/protocol_eval.tsv.gz --dataset_root /path/to/SRDF_AUDIO --check_files --audio_checks 8
```

The second command verifies file existence for every row and the sample rate,
channel count and nonempty audio for the first eight rows. It does not claim
to validate every audio payload or every sample's provenance.

## Audio format and provenance

The benchmark contains 88,993 physical stereo segments from CHiME and EasyCom,
paired with seven reconstructions per segment: 622,951 spoof files and 711,944
unique audio files in total. Model inputs are 16 kHz stereo, cropped/padded to
4 seconds. Evaluation uses a center crop.

| Source | Access / terms |
| --- | --- |
| CHiME-6 / underlying CHiME-5 recordings | [CHiME data access](https://chimechallenge.github.io/chime6/download.html) and [OpenSLR 150](https://www.openslr.org/150/); follow the terms for the exact source package |
| EasyCom binaural recordings | [Official dataset](https://github.com/facebookresearch/EasyComDataset); [CC BY-NC 4.0 license](https://github.com/facebookresearch/EasyComDataset/blob/main/LICENSE) |

Upstream audio, generated audio, pretrained generator assets and detector
weights have separate provenance and terms. The repository's MIT code license
does not relicense those materials.

## Reconstruction system IDs

| ID | `system_name` | Generator | Subset |
| --- | --- | --- | --- |
| S0 | `binaural_speech` | Binaural Speech Synthesis | seen |
| S1 | `diff_stereo` | DiffStereo | seen |
| S2 | `nfs_binaural` | NFS binaural | seen |
| S3 | `ambisonizer` | Ambisonizer | unseen |
| S4 | `bewo` | Both Ears Wide Open (BEWO) | unseen |
| S5 | `binaural_grad` | BinauralGrad | unseen |
| S6 | `point2sound` | Points2Sound | unseen |

The machine-readable mapping is [systems.tsv](systems.tsv).

## Protocol schema

Each TSV has a header and these 11 columns:

```text
path  dataset  split  source_id  duration  sample_rate  channels  label  system_id  system_name  method_subset
```

Columns are separated by tabs. `path` is relative to `dataset_root`;
`label` is `bonafide` or `spoof`; `system_id` is `bonafide` or S0-S6;
`method_subset` is `-`, `seen` or `unseen`. `split` identifies the original
source partition, even when that row is used in the Full evaluation set.
Do not interpret the spoof `source_id` field as a speaker identity or as a
globally unique recording identifier. Keep the original row order when
evaluating legacy score files; the new evaluator records both row index and
full relative path to avoid basename collisions.

| Index | Bona fide | Seen spoof S0-S2 | Unseen spoof S3-S6 | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 73,756 | 221,268 | 0 | 295,024 |
| Dev | 6,299 | 18,897 | 0 | 25,196 |
| Full eval | 8,938 | 26,814 | 355,972 | 391,724 |
| Strict eval | 8,938 | 26,814 | 35,752 | 71,504 |

Train/dev contain bona fide audio and S0-S2 only. Class-balanced sampling is
part of the supplied TCSE training recipe.

## Evaluation settings

**Strict source-disjoint** uses `protocol_eval_strict.tsv.gz`: all 8,938
evaluation-source bona fide segments and their seven reconstructions. S3-S6
are held-out generators. Source partitioning does not imply speaker-disjoint
or corpus-disjoint evaluation.

**Full unseen-generator stress test** uses `protocol_eval.tsv.gz` and also
includes S3-S6 reconstructions from train/dev sources. It is generator-disjoint
for S3-S6 and includes source overlap by construction.

The supplied Strict file is exactly the ordered Full subset satisfying:

```python
label == "bonafide" or method_subset == "seen" or split == "eval"
```

The source archive's standalone Strict index was checked against this rule
before compression. Full and Strict use the same development-selected model;
their aggregate EERs describe different evaluation mixtures.
