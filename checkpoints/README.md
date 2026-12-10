# TCSE-AASIST paper checkpoint

The author-provided checkpoint has been recovered from
`TCSE-AASIST_paper_20260624/TCSE.pt` and exported for inference. Its embedded
run identifier is `cossin_aasist_ild_ipd_ce_20260624_133031`, matching the
historical paper release. It is the **epoch-12, seed-42** checkpoint, with
1539 input features and 513,162 model parameters.

The original author file is preserved locally and ignored by Git. It contains
optimizer state and historical machine paths. The portable export retains
the exact model tensors and inference settings:

| File | Size | Purpose |
| --- | ---: | --- |
| Original `TCSE.pt` | 6,403,898 bytes | Author's training checkpoint |
| `tcse_aasist.pt` | 2,144,028 bytes | Portable inference checkpoint |
| `tcse_aasist.json` | Small JSON sidecar | Hashes, original run/config and validation metadata |

## Included model

`tcse_aasist.pt` and `tcse_aasist.json` are included directly in the code
release. The inference checkpoint is only about 2.14 MB, so it is explicitly
allowed by `.gitignore` and can be committed with the code. No Git LFS setup or
separate model download is needed.

```text
checkpoints/
  README.md
  manifest.json
  tcse_aasist.pt
  tcse_aasist.json
```

Verify the installed file:

```bash
python -m scripts.download_checkpoint
python -m scripts.check_release --require_checkpoint
```

SHA-256 of `tcse_aasist.pt`:

```text
405ce4138260fe749a6b6e3792d7d22ed89a458c79a42eb7f84cb140947ccd2a
```

`manifest.json` has `status: bundled` and the verified hash. The verification
commands read the bundled file without network access. If it is missing,
restore it from the complete code-and-checkpoint package. The optional
downloader also supports an explicit published HTTPS model asset in future
releases; this distribution does not depend on such an asset.

## Validation performed

- The original checkpoint loads with `weights_only=True` and a strict state
  dictionary load. Its supplied sidecar config agrees with its embedded config.
- All **246 state tensors**, including buffers, are identical after export.
- Original/exported outputs are bit-identical for random inputs and
  **20 real clips** from the fixed SRDF archive, covering bona fide audio,
  S0-S6 and additional train-source unseen-generator reconstructions.
- The 16-clip Strict subset produces matching results by direct inference
  and slicing the corresponding Full-smoke score file.
- Export and CLI inference were checked on PyTorch 2.1.2+cpu.

Complete tests on the 391,724-row Full protocol and its 71,504-row Strict
subset have also been completed on RTX 3090. [REPRODUCTION.md](../REPRODUCTION.md)
records the observed metrics, environment and differences from the paper.
The values in [RESULTS.md](../RESULTS.md) remain the published reference values.

## Publishing the model (maintainers)

Commit this directory together with the code and tag the validated release.
Keep the original training checkpoint outside the public repository: the
inference export above is the intended public artifact. The freshly retrained
model is a separate validation artifact and does not replace the paper model.

Retain the complete records described in [REPRODUCTION.md](../REPRODUCTION.md).
Repeat benchmark evaluation when changing weights, audio, feature arithmetic
or numerical settings. If moving the weights to a release asset later, record
its actual HTTPS `.pt` URL, set `status: available`, and check downloading to
a fresh directory before removing the bundled copy.

The weights retain the MIT license specified in the original supplied release
README; see [LICENSE](../LICENSE). AASIST retains its upstream MIT notice in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Corpus audio and generator
assets retain their own terms.

## Re-exporting the original file

```bash
python -m scripts.prepare_checkpoint --input TCSE-AASIST_paper_20260624/TCSE.pt --config TCSE-AASIST_paper_20260624/config.json --output checkpoints/new_export.pt
```

The exporter removes optimizer state and local paths, checks serialization
compatibility, and generates SHA-256 metadata. A fresh export may have a
different file hash due to serialization metadata; compare tensor identity
and record the actual hash of the file being distributed.
