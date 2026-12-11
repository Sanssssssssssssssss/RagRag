"""Execute an experiment from an immutable source copy while sharing local data."""

import argparse
import hashlib
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--source-runtime", help="Reuse a previously frozen and hash-verified source tree")
    parser.add_argument("script")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    source_root = workspace
    if args.source_runtime:
        source_root = (workspace / args.source_runtime).resolve()
        if not source_root.is_relative_to(workspace / "runs"):
            raise ValueError("Prior runtime must be inside this workspace's runs directory")
        prior = json.loads((source_root / "runtime.json").read_text(encoding="utf-8"))
        actual = {str(path.relative_to(source_root)).replace("\\", "/")
                  for folder in ("src", "scripts") for path in (source_root / folder).rglob("*.py")}
        if actual != set(prior["source_files"]):
            raise ValueError("The previously frozen source file inventory changed")
        for relative, expected in prior["source_files"].items():
            path = (source_root / relative).resolve()
            if not path.is_relative_to(source_root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("A previously frozen source file changed")
    target = (source_root / args.script).resolve()
    if not target.is_relative_to(source_root / "scripts") or target.suffix != ".py":
        raise ValueError("Expected a Python experiment script under this workspace's scripts directory")
    runtime = (workspace / args.runtime).resolve()
    if not runtime.is_relative_to(workspace / "runs"):
        raise ValueError("Frozen runtime must be inside this workspace's runs directory")
    runtime.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for folder in ("src", "scripts"):
        for source in sorted((source_root / folder).rglob("*.py")):
            relative = source.relative_to(source_root)
            data = source.read_bytes()
            destination = runtime / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            hashes[str(relative).replace("\\", "/")] = hashlib.sha256(data).hexdigest()
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": str(target.relative_to(source_root)), "arguments": args.arguments,
        "source_runtime": args.source_runtime,
        "source_files": hashes,
        "source_hash": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "workspace_data": str(workspace), "runtime": str(runtime),
    }
    (runtime / "runtime.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    sys.path[:0] = [str(runtime / "src"), str(runtime / "scripts")]
    import ragrag.settings
    ragrag.settings.ROOT = workspace
    sys.argv = [str(runtime / target.relative_to(source_root)), *args.arguments]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
