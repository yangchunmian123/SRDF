"""Read the original SRDF TSV protocols, including gzip-compressed indexes."""
import csv
import gzip
from pathlib import Path, PurePosixPath

FIELDS = (
    "path", "dataset", "split", "source_id", "duration", "sample_rate",
    "channels", "label", "system_id", "system_name", "method_subset",
)
SEEN = frozenset(("S0", "S1", "S2"))
UNSEEN = frozenset(("S3", "S4", "S5", "S6"))


def iter_protocol(protocol_path):
    path = Path(protocol_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Protocol not found: {path}. Use the indexes in data/; "
            "see data/DATASET_PREPARATION.md."
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing protocol columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(row.get(key) is None for key in FIELDS):
                raise ValueError(f"{path}:{line}: malformed TSV row")
            relpath = PurePosixPath(row["path"])
            if (not row["path"] or "\\" in row["path"] or relpath.is_absolute()
                    or ".." in relpath.parts or ":" in row["path"]):
                raise ValueError(f"{path}:{line}: path must be relative to dataset_root")
            if row["split"] not in {"train", "dev", "eval"}:
                raise ValueError(f"{path}:{line}: unknown source split {row['split']!r}")
            label, system, subset = row["label"], row["system_id"], row["method_subset"]
            valid = (
                label == "bonafide" and system == "bonafide" and subset == "-"
            ) or (
                label == "spoof" and system in SEEN and subset == "seen"
            ) or (
                label == "spoof" and system in UNSEEN and subset == "unseen"
            )
            if not valid:
                raise ValueError(f"{path}:{line}: inconsistent label/system/subset")
            if row["sample_rate"] != "16000" or row["channels"] != "2":
                raise ValueError(f"{path}:{line}: SRDF requires 16000 Hz, 2 channels")
            yield row


def read_protocol(protocol_path):
    rows = list(iter_protocol(protocol_path))
    if not rows:
        raise ValueError(f"Protocol is empty: {protocol_path}")
    return rows


def is_strict(row):
    """Keep the held-out-source subset of the Full evaluation protocol."""
    return (row["label"] == "bonafide" or row["method_subset"] == "seen"
            or row["split"] == "eval")
