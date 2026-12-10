"""Evaluate an SRDF detector and save scores with exact protocol row identity."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

if __package__:
    from .checkpoint import build_model_from_checkpoint
    from .dataset import StereoSpoofDataset
    from .metrics import compute_accuracy, compute_eer
    from .protocols import SEEN, UNSEEN
else:
    from checkpoint import build_model_from_checkpoint
    from dataset import StereoSpoofDataset
    from metrics import compute_accuracy, compute_eer
    from protocols import SEEN, UNSEEN


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", "--eval_protocol", default="data/protocol_eval.tsv.gz")
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="Original model config, required for raw state_dict files")
    parser.add_argument("--allow_pickle_checkpoint", action="store_true",
                        help="Allow legacy pickle objects; use only for a trusted checkpoint")
    parser.add_argument("--output_dir", default="runs/eval")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--target_seconds", type=float, default=None,
                        help="Override the checkpoint crop length (changes evaluation conditions)")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index]")
    parser.add_argument("--max_items", type=int, help="Evaluate a prefix for debugging")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("batch_size must be positive and num_workers must be nonnegative")
    return args


@torch.no_grad()
def run_inference(model, loader, device):
    scores, labels = [], []
    for wav, label in tqdm(loader, desc="eval"):
        logits = model(wav.to(device, non_blocking=True))
        score = (logits[:, 0] - logits[:, 1]).cpu().numpy()
        if not np.isfinite(score).all():
            raise ValueError("Model produced non-finite scores; evaluation stopped without dropping rows")
        # NumPy views keep Torch/pinned storage alive for the entire evaluation.
        # Own these small arrays so each batch's tensor storage can be reused.
        scores.append(score.copy())
        labels.append(label.numpy().copy())
    return np.concatenate(scores), np.concatenate(labels)


def summarize(scores, labels, rows):
    bona = scores[labels == 0]
    spoof = scores[labels == 1]
    eer, threshold = compute_eer(bona, spoof)
    systems = np.array([row["system_id"] for row in rows])

    def group(mask):
        values = scores[mask & (labels == 1)]
        value, cut = compute_eer(bona, values)
        return {"n_spoof": len(values), "eer": value, "threshold": cut}

    return {
        "n_eval": len(scores), "n_bonafide": len(bona), "n_spoof": len(spoof),
        "eer_unit": "fraction", "score_direction": "higher_is_bonafide",
        "overall": {"eer": eer, "threshold": threshold,
                    "accuracy": compute_accuracy(scores, labels, threshold)},
        "seen": group(np.isin(systems, sorted(SEEN))),
        "unseen": group(np.isin(systems, sorted(UNSEEN))),
        "per_system": {sid: group(systems == sid) for sid in sorted(set(systems) - {"bonafide"})},
    }


def json_safe(value):
    """Encode unavailable metrics as standard JSON null rather than NaN."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu for a smoke test.")
    model, config, feature_mode = build_model_from_checkpoint(
        args.checkpoint, device, args.config, args.allow_pickle_checkpoint,
    )
    target_seconds = args.target_seconds if args.target_seconds is not None else config.get("target_seconds", 4.0)
    dataset = StereoSpoofDataset(
        args.protocol, args.dataset_root, target_seconds=target_seconds,
        sample_rate=config.get("sample_rate", 16000), mode="eval", max_items=args.max_items,
    )
    output_dir = Path(args.output_dir)
    if (output_dir / "scores.tsv").exists():
        raise FileExistsError(f"Scores already exist in {output_dir}; choose a new --output_dir.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.startswith("cuda"))
    print(f"device={device}, feature_mode={feature_mode}, input_dim={model.input_dim}, n={len(dataset)}")
    scores, labels = run_inference(model, loader, device)
    summary = summarize(scores, labels, dataset.items)
    summary.update({
        "checkpoint": args.checkpoint, "feature_mode": feature_mode,
        "protocol": args.protocol, "target_seconds": target_seconds,
        "partial_evaluation": args.max_items is not None,
        "protocol_sha256": hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest(),
        "n_parameters": sum(parameter.numel() for parameter in model.parameters()),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("protocol_index", "path", "utt_id", "label", "system_id", "system_name", "score"))
        for index, (row, score) in enumerate(zip(dataset.items, scores)):
            writer.writerow((index, row["path"], Path(row["path"]).stem, row["label"],
                             row["system_id"], row["system_name"], format(float(score), ".17g")))
    (output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Overall EER: {summary['overall']['eer'] * 100:.3f}%")
    print(f"Saved {output_dir / 'scores.tsv'} and {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
