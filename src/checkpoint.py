"""Checkpoint loading shared by evaluation and release export."""
import json
from pathlib import Path

import torch

if __package__:
    from .model import BaselineModel
else:
    from model import BaselineModel

MODEL_DEFAULTS = {
    "feature_mode": "spatial", "n_fft": 1024, "hop_length": 512,
    "win_length": 1024, "n_mels": 128, "sample_rate": 16000,
    "hidden_dim": 128, "dropout": 0.5, "no_mel": True, "no_ild": False,
    "no_ipd": False, "no_ipd_stats": True, "classifier": "aasist",
    "enable_fbsa": False, "ipd_cos_sin": True, "target_seconds": 4.0,
}


def model_from_config(config):
    cfg = {**MODEL_DEFAULTS, **config}
    return BaselineModel(
        feature_mode=cfg["feature_mode"], n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"], win_length=cfg["win_length"],
        n_mels=cfg["n_mels"], sample_rate=cfg["sample_rate"],
        hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"],
        enable_mel=not cfg["no_mel"], enable_ild=not cfg["no_ild"],
        enable_ipd=not cfg["no_ipd"], enable_ipd_stats=not cfg["no_ipd_stats"],
        classifier_type=cfg["classifier"], enable_fbsa=cfg["enable_fbsa"],
        enable_ipd_cos_sin=cfg["ipd_cos_sin"],
    )


def load_checkpoint(path, config_path=None, allow_pickle=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}. See checkpoints/README.md.")
    payload = torch.load(path, map_location="cpu", weights_only=not allow_pickle)
    if not isinstance(payload, dict):
        raise ValueError("Expected a checkpoint dictionary or a raw model state_dict")
    config = payload.get("config")
    if config_path is not None:
        supplied = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        if config is not None:
            conflicts = [key for key in MODEL_DEFAULTS
                         if key in config and key in supplied and config[key] != supplied[key]]
            if conflicts:
                raise ValueError(f"Configuration disagrees with checkpoint: {conflicts}")
        else:
            config = supplied
    if not isinstance(config, dict) or not config:
        raise ValueError("Checkpoint has no configuration. Supply its original config with --config.")
    state = payload.get("model_state_dict", payload)
    model = model_from_config(config)
    model.load_state_dict(state, strict=True)
    return model.eval(), config, payload


def build_model_from_checkpoint(path, device="cpu", config_path=None, allow_pickle=False):
    model, config, _ = load_checkpoint(path, config_path, allow_pickle)
    return model.to(device).eval(), config, config.get("feature_mode", "spatial")
