"""Resume interrupted experiments without replacing completed non-rate-limit outcomes."""

import hashlib
import json
from pathlib import Path

from ragrag.artifacts import fingerprint
from ragrag.settings import ROOT


def original_review_cases(previous, current_cases):
    """Keep old serialized requests when a newer script adds source metadata."""
    if not previous:
        return current_cases, None
    root = (ROOT / previous).resolve()
    if not root.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Resume input must stay under runs")
    prior = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    original = [json.loads(line) for line in (root / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if fingerprint(original) != prior["case_hash"]:
        raise ValueError("Original serialized review requests changed")
    if len(original) != len(current_cases):
        raise ValueError("Review request inventory changed")
    compatible = json.loads(json.dumps(current_cases))
    stripped = 0
    for old, new in zip(original, compatible, strict=True):
        if len(old["sources"]) != len(new["sources"]):
            raise ValueError("Review source inventory changed")
        for old_source, new_source in zip(old["sources"], new["sources"], strict=True):
            if "extraction" not in old_source and "extraction" in new_source:
                new_source.pop("extraction")
                stripped += 1
    if compatible != original:
        raise ValueError("Question, answer, order or original source text changed")
    return original, {"original_request_hash": prior["case_hash"], "added_source_metadata_omitted": stripped,
                      "policy": "Send the exact saved original requests, without new extraction metadata."}


def preserved_results(previous, identity, files, key_fields, *, legacy_defaults=None, allowed_keys=None):
    if not previous:
        return {}, None
    root = (ROOT / previous).resolve()
    if not root.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Resume input must be an existing experiment under runs")
    prior = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    defaults_used = {key: value for key, value in (legacy_defaults or {}).items() if key not in prior}
    prior = {**defaults_used, **prior}
    different = [key for key, value in identity.items() if prior.get(key) != value]
    if different:
        raise ValueError(f"Resume experiment identity changed: {different}")
    records, hashes, tails = {}, {}, []
    retryable = set()
    for relative in files:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Resume record path escaped its experiment")
        if not path.exists():
            continue
        data = path.read_bytes()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        lines = data.splitlines(keepends=True)
        for number, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if number == len(lines) and not line.endswith((b"\n", b"\r")):
                    tails.append({"file": relative, "line": number, "bytes": len(line),
                                  "sha256": hashlib.sha256(line).hexdigest()})
                    continue
                raise ValueError(f"Malformed completed resume row at {relative}:{number}") from None
            key = tuple(row[field] for field in key_fields)
            if allowed_keys is not None and key not in allowed_keys:
                raise ValueError("Prior result is outside the declared experiment jobs")
            if key in records or key in retryable:
                raise ValueError("Duplicate prior experiment key")
            if row.get("error") == "RateLimitError":
                retryable.add(key)
            else:
                records[key] = row
    receipt = {
        "previous_output": str(root.relative_to(ROOT)), "input_file_sha256": hashes,
        "identity_hash": fingerprint(identity), "preserved_records": len(records),
        "legacy_defaults_used": defaults_used,
        "rate_limit_records_to_retry": len(retryable), "retryable_keys": sorted(retryable),
        "incomplete_final_lines": tails,
        "policy": "Preserve every completed record except RateLimitError unchanged, including wrong answers, "
                  "parse failures, length failures and content filters. Retry rate limits and missing jobs only. "
                  "An unterminated malformed final line has no recoverable outcome; its hash is retained.",
    }
    return records, receipt


def verify_runtime_sources(reference_runtime, paths, *, required=False):
    """Verify the request-producing modules, while permitting new orchestration/logging."""
    if not reference_runtime:
        if required:
            raise ValueError("Resuming requires the original frozen runtime")
        return None
    runtime = (ROOT / reference_runtime).resolve()
    if not runtime.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Reference runtime must be under runs")
    receipt = json.loads((runtime / "runtime.json").read_text(encoding="utf-8"))
    current = Path(__file__).resolve().parents[1]
    hashes = {}
    for relative in paths:
        expected = receipt["source_files"][relative]
        if hashlib.sha256((runtime / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Reference runtime was modified")
        actual = hashlib.sha256((current / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Request-producing source changed: {relative}")
        hashes[relative] = actual
    return {"reference_runtime": reference_runtime, "verified_sources": hashes}
