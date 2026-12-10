# Contributing

Use a separate output directory for each run and include the command,
environment, seed and protocol hash when reporting a reproducibility issue.
Keep corpus audio, additional training checkpoints, credentials and private
dataset links out of issues and pull requests. The verified paper inference
checkpoint is intentionally included in this repository.

Run the CPU tests and bundled-protocol checks before proposing changes:

```bash
python -m unittest discover -s tests -v
python -m src.check_data --verify_bundled
```

Preserve checkpoint key compatibility and the fixed evaluation partitions.
Changes to feature definitions, cropping, training conditions or EER
semantics should be identified separately from packaging fixes.
