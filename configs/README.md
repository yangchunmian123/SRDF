# TCSE and controlled AASIST inputs

All supplied recipes share the paper's optimizer, sampling, cropping and
development-EER selection rule. Only input representation changes:

| Recipe | Input sequence | Features/frame |
| --- | --- | ---: |
| [tcse_aasist.json](tcse_aasist.json) | ILD + cos(IPD) + sin(IPD) | 1539 |
| [stereo_mel.json](stereo_mel.json) | Left/right log-Mel concatenation | 256 |
| [ild.json](ild.json) | ILD | 513 |
| [ild_wrapped_ipd.json](ild_wrapped_ipd.json) | ILD + wrapped scalar IPD | 1026 |

For example:

```bash
python -m src.train --config configs/ild_wrapped_ipd.json --dataset_root /path/to/SRDF_AUDIO --output_dir runs/ild_wrapped_seed42
```

The included checkpoint belongs to **tcse_aasist.json**. The other recipes are
input-feature variants and require their own training. Their checkpoints are
not bundled, and the release validation did not repeat all ablations or the
paper's eight-seed experiment.

`SpatialExtractor` retains the original feature switches for other controlled
combinations: `no_mel`, `no_ild`, `no_ipd`, `no_ipd_stats`, and `ipd_cos_sin`.
Edit a full recipe JSON to enable/disable these boolean settings. Wrapped-IPD
statistics retain the research implementation's `torch.var` default (sample
variance); the supplement writes the statistic with a population denominator.
This detail affects the statistical-feature variants, which TCSE does not use.
The capacity-matched duplicated-IPD control is not implemented in this package.

The backend is fixed to AASIST and the loss to cross-entropy. Legacy configuration
fields `hidden_dim`, `dropout`, and `enable_fbsa: false` are retained to load the
author's checkpoint configuration. AASIST uses its own fixed dimensions and
dropout settings; FBSA and FFN configurations are rejected.
