#!/usr/bin/env python3
"""Download Flickr8k parquet files from Hugging Face (jxie/flickr8k)."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "jxie/flickr8k"
FILES = [
    "data/train-00000-of-00002-2f8f6bfa852eac4b.parquet",
    "data/train-00001-of-00002-2173151d8cd6c7fb.parquet",
    "data/validation-00000-of-00001-7025a2b596f14b7b.parquet",
    "data/test-00000-of-00001-42a2661d12c73e48.parquet",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/flickr8k")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        dest = out_dir / Path(filename).name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already present: {dest}")
            continue
        print(f"downloading {filename}")
        cached = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset",
        )
        dest.write_bytes(Path(cached).read_bytes())
        print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
