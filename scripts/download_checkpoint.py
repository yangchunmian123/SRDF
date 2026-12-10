"""Verify a local checkpoint or download published weights using SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request


def download(manifest_path, output_dir):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    filename = manifest.get("filename", "tcse_aasist.pt")
    checksum = manifest.get("sha256")
    if filename != Path(filename).name or "/" in filename or "\\" in filename:
        raise ValueError("Invalid checkpoint filename in manifest")
    target = Path(output_dir) / filename
    if target.exists():
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("A full SHA-256 is required to verify the existing checkpoint")
        if hashlib.sha256(target.read_bytes()).hexdigest() == checksum:
            print(f"Already verified: {target}")
            return target
        raise FileExistsError(f"Existing file has a different checksum: {target}")
    if manifest.get("status") != "available" or not manifest.get("url") or not checksum:
        raise ValueError("A standalone checkpoint download has not been published. "
                         "Restore the bundled model from the complete code release; "
                         "see checkpoints/README.md.")
    url = manifest["url"]
    if not url.startswith("https://") or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Release manifest must contain an HTTPS URL and a full lowercase SHA-256")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Temporary download exists: {temporary}")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("xb") as stream:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
        if digest.hexdigest() != checksum:
            raise ValueError("Checkpoint checksum mismatch; download discarded")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f"Downloaded and verified: {target}")
    return target


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(root / "checkpoints/manifest.json"))
    parser.add_argument("--output_dir", default=str(root / "checkpoints"))
    args = parser.parse_args()
    download(args.manifest, args.output_dir)


if __name__ == "__main__":
    main()
