"""Download the pinned public corpus and labels; never overwrite a complete file."""

import hashlib
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
ZIP_URL = "https://sail-moe.oss-cn-hangzhou.aliyuncs.com/open_data/hackathon_chatglm_fintech/alltxt.zip"
ZIP_SHA256 = "45b252582375f170c81305c4e226dcffebf143397d1b4bb6379088427121a0ef"
CFQA_SHA = "61c9ec3c4335d0411a1735cd228af8b3ead114fc"


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    partial = path.with_suffix(path.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            raise ValueError("Server does not support resuming this partial download")
        with partial.open("ab" if offset else "wb") as stream:
            for block in response.iter_bytes(4 * 1024 * 1024):
                stream.write(block)
    partial.rename(path)


if __name__ == "__main__":
    archive = ROOT / "data/raw/alltxt.zip"
    download(ZIP_URL, archive)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ZIP_SHA256:
        raise ValueError("Annual-report archive SHA-256 differs from the verified dataset")
    for split in ("train", "dev", "test"):
        name = f"split_by_company_{split}.json"
        download(f"https://raw.githubusercontent.com/ygan/CFQA/{CFQA_SHA}/dataset/split_by_company/{name}",
                 ROOT / "data/raw/cfqa" / name)
    download(f"https://raw.githubusercontent.com/ygan/CFQA/{CFQA_SHA}/LICENSE", ROOT / "data/raw/cfqa/LICENSE")
    print(json.dumps({"archive_bytes": archive.stat().st_size, "sha256": digest, "cfqa_sha": CFQA_SHA}))
