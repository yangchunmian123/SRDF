# Maintainer release notes

## Source release

- Preserve the AAAI 2027 citation; add proceedings DOI/pages only when assigned.
- Run `python -m unittest discover -s tests -v` and
  `python -m src.check_data --verify_bundled`.
- Run `python -m scripts.check_release` to inspect source paths, documentation
  links, syntax and accidental binary/audio inclusion.
- Retain the AASIST MIT notice in `THIRD_PARTY_NOTICES.md`. The release contains
  the AASIST backend and paper input-feature variants. Unused FFN/attention-pool,
  FBSA, spatial-consistency and focal-loss research branches are excluded.
- The dataset landing page is the one listed in the camera-ready paper.
  Keep source corpora and generator terms with the separately distributed audio.

## Pretrained model release

- The author-provided paper checkpoint is recovered and exported as
  `checkpoints/tcse_aasist.pt`; see `checkpoints/README.md` for its provenance.
- Keep the original author archive outside Git. Its folder remains ignored.
  The small public inference checkpoint and JSON sidecar are explicitly allowed
  by `.gitignore` and belong in the code-and-checkpoint release.
- Full/Strict tests of the paper model and a complete fresh training run are
  recorded in `REPRODUCTION.md`; retain their measured differences from the paper.
- Commit the bundled weight, metadata and manifest together. `status: bundled`
  means the release is self-contained for model loading; no download URL is needed.
- Run `python -m scripts.check_release --require_checkpoint` to verify the local
  artifact hash. If a future release uses an external model asset, fill its actual
  URL and add `--require_download`. These checks do not verify benchmark EER.

The compressed protocol files are byte-preserving copies of the original
indexes. `data/protocols.json` records both compressed and decompressed hashes.
The standalone Strict file matches the ordered Full subset under the paper's
rule. Never rebuild splits by randomly partitioning generated audio.

## Validation boundaries

The source recipe's recorded hyperparameters match the recovered checkpoint
configuration. Export metadata retains the supplied path-free training config,
original run identifier, source-file SHA-256, epoch and seed. Model arithmetic
and state dictionary keys remain unchanged. Release fixes address imports, paths,
entry points, protocol reading, score identity and numerical boundary cases.

The loader now rejects non-stereo/invalid audio rather than duplicating mono
channels or truncating multichannel input. EER rejects non-finite scores and
handles constant/reversed-score boundaries without NaN. These validation
changes do not alter valid stereo model inputs or the finite-score
interpolated EER definition.

Completed full-data release validation is recorded in [REPRODUCTION.md](REPRODUCTION.md).
Metric inputs in this release are normalized to float64. The historical training
helper supplied float32 score arrays to its metric function. The finite-threshold
interpolation formula is retained, while strict comparisons of near-zero EER
remain sensitive to numerical details. Retain the exact metric code and selection
history when reporting a new training run.
