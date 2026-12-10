"""Compute Full/Strict EER from one scores.tsv and its original Full protocol.

New scores contain protocol_index and path. Legacy 3/5-column scores must have
exactly the same row order as the protocol. Any identity mismatch is an error.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .metrics import compute_eer
    from .protocols import SEEN, UNSEEN, is_strict, read_protocol
else:
    from metrics import compute_eer
    from protocols import SEEN, UNSEEN, is_strict, read_protocol


def load_and_align(scores_path, protocol_path, allow_partial=False):
    ordered = read_protocol(protocol_path)
    with open(scores_path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"system_id", "label", "score"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Scores must contain columns {sorted(required)}")
        records = list(reader)
    if not records:
        raise ValueError("Scores file is empty")
    if len(records) > len(ordered) or (len(records) != len(ordered) and not allow_partial):
        raise ValueError(f"Score/protocol length mismatch: {len(records)}/{len(ordered)}. "
                         "For a debug prefix use --allow_partial.")
    scores, labels = [], []
    for index, (record, row) in enumerate(zip(records, ordered)):
        expected = {"system_id": row["system_id"], "label": row["label"],
                    "path": row["path"], "utt_id": Path(row["path"]).stem,
                    "protocol_index": str(index), "system_name": row["system_name"]}
        for key, value in expected.items():
            if key in record and record[key] != value:
                raise ValueError(f"Score/protocol mismatch at row {index + 1}, {key}: "
                                 f"{record[key]!r} != {value!r}")
        score = float(record["score"])
        if not np.isfinite(score):
            raise ValueError(f"Non-finite score at row {index + 1}; no rows were discarded")
        scores.append(score)
        labels.append(record["label"])
    return np.asarray(scores), np.asarray(labels), ordered[:len(records)]


def compute_all(scores, labels, aligned, mask):
    is_bona = labels == "bonafide"
    bona = scores[mask & is_bona]
    systems = np.array([row["system_id"] for row in aligned])

    def eer(group):
        value = compute_eer(bona, scores[mask & ~is_bona & group])[0]
        return float(value * 100) if np.isfinite(value) else None

    return {
        "n_bona": int((mask & is_bona).sum()),
        "n_spoof": int((mask & ~is_bona).sum()),
        "overall": eer(np.ones(len(scores), dtype=bool)),
        "seen": eer(np.isin(systems, sorted(SEEN))),
        "unseen": eer(np.isin(systems, sorted(UNSEEN))),
        **{sid: eer(systems == sid) for sid in sorted(SEEN | UNSEEN)},
    }


def process_one(scores_path, protocol_path="data/protocol_eval.tsv.gz", allow_partial=False, output_path=None):
    scores, labels, aligned = load_and_align(scores_path, protocol_path, allow_partial)
    strict_mask = np.array([is_strict(row) for row in aligned], dtype=bool)
    result = {
        "n_scores": len(scores), "eer_unit": "percent",
        "partial_evaluation": allow_partial,
        "align": {"mode": "validated-row-order", "match_rate": 1.0},
        "Full": compute_all(scores, labels, aligned, np.ones(len(scores), dtype=bool)),
        "Strict": compute_all(scores, labels, aligned, strict_mask),
    }
    target = Path(output_path) if output_path else Path(scores_path).with_name("summary_strict.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--protocol", default="data/protocol_eval.tsv.gz",
                        help="The same protocol passed to eval_full.py")
    parser.add_argument("--output", help="Default: summary_strict.json beside scores.tsv")
    parser.add_argument("--allow_partial", action="store_true", help="Allow an evaluated debug prefix")
    args = parser.parse_args()
    print(json.dumps(process_one(args.scores, args.protocol, args.allow_partial, args.output), indent=2))


if __name__ == "__main__":
    main()
