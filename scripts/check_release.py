"""Inspect source-package syntax, local links and accidental private/binary files."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re


def check(root, require_checkpoint=False, require_download=False):
    errors = []
    manifest = json.loads((root / "checkpoints/manifest.json").read_text(encoding="utf-8"))
    expected_weight = "checkpoints/" + manifest["filename"]
    forbidden = {".wav", ".flac", ".mp3", ".pt", ".pth", ".ckpt", ".safetensors"}
    text_suffixes = {".py", ".sh", ".md", ".txt", ".json", ".cff", ".yml", ".yaml"}
    for path in root.rglob("*"):
        if not path.is_file() or set(path.relative_to(root).parts) & {
                ".git", "__pycache__", ".venv", "runs", "TCSE-AASIST_paper_20260624"}:
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix in forbidden and relative != expected_weight:
            errors.append(f"Unexpected binary/audio in source package: {relative}")
        if path.stat().st_size > 50 * 1024 * 1024:
            errors.append(f"Large file in source package: {relative}")
        if path.suffix not in text_suffixes:
            continue
        content = path.read_text(encoding="utf-8-sig")
        if "\ufffd" in content:
            errors.append(f"Invalid replacement character: {relative}")
        if re.search(r"/(?:nas[0-9]+_)[^/\s]+/|[A-Za-z]:[\\/](?:Users|filement)[\\/]", content):
            errors.append(f"Machine-specific path: {relative}")
        if path.suffix == ".py":
            try:
                ast.parse(content, filename=relative)
            except SyntaxError as error:
                errors.append(str(error))
        if path.suffix == ".json":
            json.loads(content)
        if path.suffix == ".md":
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", content):
                if re.match(r"[a-z]+://", target) or target.startswith("#"):
                    continue
                target = target.split("#", 1)[0]
                if not (path.parent / target).exists():
                    errors.append(f"Broken local link in {relative}: {target}")
    if require_checkpoint or require_download:
        weight = root / "checkpoints" / manifest["filename"]
        if manifest["status"] not in {"local", "bundled", "available"}:
            errors.append("Paper checkpoint has not been prepared")
        if not weight.is_file() or hashlib.sha256(weight.read_bytes()).hexdigest() != manifest.get("sha256"):
            errors.append("Checkpoint is absent locally or its SHA-256 does not match")
        elif weight.stat().st_size != manifest.get("bytes"):
            errors.append("Checkpoint size does not match the manifest")
        sidecar = root / "checkpoints" / (Path(manifest["filename"]).stem + ".json")
        if not sidecar.is_file():
            errors.append("Checkpoint metadata sidecar is absent")
        else:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("sha256") != manifest.get("sha256"):
                errors.append("Checkpoint metadata SHA-256 disagrees with the manifest")
    if require_download:
        if manifest["status"] != "available" or not str(manifest.get("url", "")).startswith("https://"):
            errors.append("Public checkpoint download URL is pending")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require_checkpoint", action="store_true")
    parser.add_argument("--require_download", action="store_true",
                        help="Also require an available public HTTPS download URL")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    errors = check(root, args.require_checkpoint, args.require_download)
    if errors:
        raise SystemExit("\n".join(errors))
    print("Source syntax, local documentation links, paths and package sizes: OK")
    if args.require_checkpoint or args.require_download:
        print("Local paper checkpoint SHA-256: OK")
    if not args.require_download:
        print("Public download availability and full benchmark EER are separate checks.")


if __name__ == "__main__":
    main()
