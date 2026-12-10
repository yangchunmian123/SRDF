"""Export a verified inference checkpoint without optimizer state or local paths."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.checkpoint import MODEL_DEFAULTS, load_checkpoint, model_from_config


def export_checkpoint(source, output, config_path=None, allow_pickle=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}; choose a new destination")
    if output.with_suffix(".json").exists():
        raise FileExistsError(f"Export metadata already exists: {output.with_suffix('.json')}")
    model, config, original = load_checkpoint(source, config_path, allow_pickle)
    public_config = {key: config.get(key, value) for key, value in MODEL_DEFAULTS.items()}
    public_model = model_from_config(public_config).eval()
    public_model.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        waveform = torch.zeros(1, 2, int(public_config["sample_rate"] * public_config["target_seconds"]))
        expected = model(waveform)
        actual = public_model(waveform)
        if not torch.isfinite(actual).all() or not torch.equal(expected, actual):
            raise ValueError("Checkpoint export did not preserve model outputs")
    payload = {
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": public_config, "format_version": 1,
    }
    if isinstance(original.get("epoch"), int):
        payload["epoch"] = original["epoch"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Temporary output exists: {temporary}")
    try:
        torch.save(payload, temporary)
        # Read the serialized file with the public loader before publishing it.
        restored, _, _ = load_checkpoint(temporary)
        with torch.no_grad():
            if not torch.equal(restored(waveform), expected):
                raise ValueError("Serialized export changed model outputs")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata = {
        "filename": output.name, "sha256": digest, "bytes": output.stat().st_size,
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "config": public_config,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Original development-EER-selected best.pt")
    parser.add_argument("--output", default="checkpoints/tcse_aasist.pt")
    parser.add_argument("--config", help="Required for a raw state_dict without embedded configuration")
    parser.add_argument("--allow_pickle_checkpoint", action="store_true",
                        help="Permit pickle objects only in your trusted original checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export_checkpoint(args.input, args.output, args.config, args.allow_pickle_checkpoint), indent=2))


if __name__ == "__main__":
    main()
