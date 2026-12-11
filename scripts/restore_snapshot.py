"""Restore and verify the historical RagRag data in a new directory."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

REPOSITORY = "Sanssssssssssssssss/RagRag-archive"
TAG = "snapshot-2026-12-12"
MANIFEST_SHA256 = "a8dd7cbf5301e2acd81b38257365738b215d5d00c0bae63c668feb468dd35c4a"
CORPUS_URL = "https://sail-moe.oss-cn-hangzhou.aliyuncs.com/open_data/hackathon_chatglm_fintech/alltxt.zip"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
        raise ValueError(f"SHA-256 or size mismatch: {path}")


def unpack(destination, downloads):
    manifest = downloads / "snapshot.json"
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError("Recovery manifest differs from the version pinned in this repository")
    snapshot = json.loads(manifest.read_text(encoding="utf-8"))
    if (snapshot["format"], snapshot["repository"], snapshot["tag"]) != (1, REPOSITORY, TAG):
        raise ValueError("Unexpected recovery manifest")
    assets = {entry["name"]: entry for entry in snapshot["assets"]}
    for asset in assets.values():
        if Path(asset["name"]).name != asset["name"]:
            raise ValueError("Invalid asset name")
        verify(downloads / asset["name"], asset)

    by_asset = {name: set() for name in assets}
    for relative, entry in snapshot["files"].items():
        path = PurePosixPath(relative)
        if path.is_absolute() or path.as_posix() != relative or not path.parts or any(
            part in {".", ".."} or ":" in part or "\\" in part for part in path.parts
        ) or not (destination / relative).resolve().is_relative_to(destination):
            raise ValueError(f"Invalid manifest path: {relative}")
        by_asset[entry["asset"]].add(relative)
    if len({p.casefold() for p in snapshot["files"]}) != len(snapshot["files"]):
        raise ValueError("Manifest has duplicate paths on Windows")

    destination.mkdir(parents=True, exist_ok=False)
    for name, paths in by_asset.items():
        source = downloads / name
        if name == "alltxt.zip":
            if paths != {"data/raw/alltxt.zip"}:
                raise ValueError("Unexpected corpus path")
            corpus = destination / "data/raw/alltxt.zip"
            corpus.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, corpus)
        else:
            if not name.endswith(".tar.zst"):
                raise ValueError(f"Unknown snapshot asset: {name}")
            listing = subprocess.check_output(["tar", "-tf", str(source)], text=True, encoding="utf-8").splitlines()
            if len(listing) != len(paths) or set(listing) != paths:
                raise ValueError(f"Archive inventory mismatch: {name}")
            subprocess.run(["tar", "-xf", str(source), "-C", str(destination)], check=True)
        for relative in paths:
            verify(destination / relative, snapshot["files"][relative])
        print(f"Verified {name}: {len(paths):,} files", flush=True)
    restored = {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}
    if restored != set(snapshot["files"]):
        raise ValueError("Restored tree differs from the manifest")
    return {"files": len(restored), "bytes": snapshot["inventory_bytes"], "assets": len(assets),
            "manifest_sha256": MANIFEST_SHA256, "destination": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A path that does not yet exist")
    parser.add_argument("--downloads", type=Path, help="Use assets already downloaded from the pinned release")
    options = parser.parse_args()
    destination = options.destination.resolve()
    if destination.exists():
        parser.error("Destination must be a new path")
    if options.downloads:
        result = unpack(destination, options.downloads.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="ragrag-release-", dir=destination.parent) as temporary:
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPOSITORY,
                            "--pattern", "snapshot.json", "--pattern", "*.tar.zst",
                            "--dir", temporary], check=True)
            downloads = Path(temporary)
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output",
                            str(downloads / "alltxt.zip"), CORPUS_URL], check=True)
            result = unpack(destination, downloads)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
