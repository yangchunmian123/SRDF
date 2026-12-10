"""Validate SRDF protocol hashes/schema and optionally local audio files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

if __package__:
    from .protocols import is_strict, iter_protocol
else:
    from protocols import is_strict, iter_protocol


def check_protocol(path, dataset_root=None, check_files=False, audio_checks=0):
    counts, labels, systems, splits = 0, Counter(), Counter(), Counter()
    strict_count = 0
    for row in iter_protocol(path):
        counts += 1
        labels[row["label"]] += 1
        systems[row["system_id"]] += 1
        splits[row["split"]] += 1
        strict_count += int(is_strict(row))
        if check_files or counts <= audio_checks:
            audio_path = Path(dataset_root) / row["path"]
            if not audio_path.is_file():
                raise FileNotFoundError(f"Missing audio: {audio_path}")
            if counts <= audio_checks:
                import soundfile as sf
                info = sf.info(str(audio_path))
                if info.samplerate != 16000 or info.channels != 2 or info.frames == 0:
                    raise ValueError(f"Invalid stereo audio: {audio_path}: {info}")
    if not counts:
        raise ValueError(f"Empty protocol: {path}")
    return {"rows": counts, "labels": dict(labels), "systems": dict(systems),
            "source_splits": dict(splits), "strict_rule_rows": strict_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", action="append", help="TSV or TSV.GZ; may be repeated")
    parser.add_argument("--verify_bundled", action="store_true", help="Verify all bundled indexes and SHA-256")
    parser.add_argument("--dataset_root")
    parser.add_argument("--check_files", action="store_true", help="Require every indexed audio file to exist")
    parser.add_argument("--audio_checks", type=int, default=0, help="Also inspect the first N audio headers")
    args = parser.parse_args()
    if args.audio_checks < 0:
        parser.error("audio_checks must be nonnegative")
    if (args.check_files or args.audio_checks) and not args.dataset_root:
        parser.error("--dataset_root is required to inspect audio")
    paths = args.protocol or []
    manifest = None
    root = Path(__file__).resolve().parents[1]
    if args.verify_bundled:
        manifest = json.loads((root / "data/protocols.json").read_text(encoding="utf-8"))
        paths.extend(str(root / "data" / name) for name in manifest["files"])
    if not paths:
        parser.error("Specify --protocol or --verify_bundled")
    for path in paths:
        report = check_protocol(path, args.dataset_root, args.check_files, args.audio_checks)
        if manifest and Path(path).name in manifest["files"]:
            expected = manifest["files"][Path(path).name]
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest != expected["sha256"] or report["rows"] != expected["rows"]:
                raise ValueError(f"Bundled protocol checksum/count mismatch: {path}")
        print(json.dumps({"protocol": str(path), **report}, indent=2))


if __name__ == "__main__":
    main()
