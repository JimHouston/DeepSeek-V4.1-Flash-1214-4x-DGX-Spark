#!/usr/bin/env python3
"""Extract the 266 unmodified DeepSeek-V4.1-Flash-1214 BF16 vision/aligner/image tensors
into a standalone ~970 MB vision.safetensors + model.safetensors.index.json directory.

Works either from a local 48-shard HuggingFace checkpoint (--from-local) or directly
over HTTP Range requests from HuggingFace (--repo / --revision), downloading only the
266 vision tensors (~970 MB) plus tokenizer/config/inference metadata instead of 510 GB.

Both deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522 and
Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351f7e1c579df7a09a947a4c27e98e1e3
contain the exact same 266 unmodified vision tensors across 34 shards.

MIT License — zero external dependencies (Python 3 stdlib only).
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path

VISION_EXACT = {"image_start", "image_end", "image_newline"}
META_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "inference/vision.py",
    "inference/image_processor.py",
]


def is_vision_key(k: str) -> bool:
    return k.startswith(("vision.", "aligner.")) or k in VISION_EXACT


def http_get(url: str, headers=None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_range(url: str, start: int, end_exclusive: int, timeout: int = 180) -> bytes:
    headers = {"Range": f"bytes={start}-{end_exclusive - 1}"}
    return http_get(url, headers=headers, timeout=timeout)


def read_local_header(path: Path):
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def read_remote_header(url: str):
    hlen = struct.unpack("<Q", http_range(url, 0, 8))[0]
    hdr = json.loads(http_range(url, 8, 8 + hlen).decode("utf-8"))
    return 8 + hlen, hdr


def main():
    ap = argparse.ArgumentParser(description="Extract 266 vision tensors into vision.safetensors + index.")
    ap.add_argument("--out", required=True, help="Output checkpoint metadata/vision directory (e.g. ~/deepseek-1214/data/ckpt-official)")
    ap.add_argument("--from-local", default="", help="Optional local 48-shard HF checkpoint directory (skips HTTP download)")
    ap.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1214", help="HuggingFace repo ID")
    ap.add_argument("--revision", default="1589ebaad349c28fa53ee02584ff0b48c1728522", help="Exact HuggingFace commit SHA")
    args = ap.parse_args()

    out_dir = Path(os.path.expanduser(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inference").mkdir(parents=True, exist_ok=True)

    local_dir = Path(os.path.expanduser(args.from_local)) if args.from_local else None
    base_url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"

    # 1. Load source index & copy/download metadata files
    if local_dir:
        index = json.loads((local_dir / "model.safetensors.index.json").read_text())
        for rel in META_FILES:
            src = local_dir / rel
            if src.exists():
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    else:
        index = json.loads(http_get(f"{base_url}/model.safetensors.index.json").decode("utf-8"))
        for rel in META_FILES:
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(http_get(f"{base_url}/{rel}"))

    weight_map = index["weight_map"]
    by_shard = defaultdict(list)
    for k, shard in weight_map.items():
        if is_vision_key(k):
            by_shard[shard].append(k)

    total_keys = sum(len(v) for v in by_shard.values())
    print(f"Found {total_keys} vision/aligner/image tensors across {len(by_shard)} shards.")
    if total_keys != 266:
        raise RuntimeError(f"Expected 266 vision tensors, found {total_keys}")

    # 2. Fetch tensor metadata and raw bytes shard-by-shard (zero re-quantization / byte-exact)
    tensors = {}  # key -> (dtype, shape, raw_bytes)
    for idx_i, shard in enumerate(sorted(by_shard), 1):
        keys = sorted(by_shard[shard])
        if local_dir:
            shard_path = local_dir / shard
            data_off, hdr = read_local_header(shard_path)
            with shard_path.open("rb") as f:
                for k in keys:
                    meta = hdr[k]
                    s0, s1 = meta["data_offsets"]
                    f.seek(data_off + s0)
                    raw = f.read(s1 - s0)
                    tensors[k] = (meta["dtype"], meta["shape"], raw)
        else:
            shard_url = f"{base_url}/{shard}"
            data_off, hdr = read_remote_header(shard_url)
            for k in keys:
                meta = hdr[k]
                s0, s1 = meta["data_offsets"]
                raw = http_range(shard_url, data_off + s0, data_off + s1)
                if len(raw) != (s1 - s0):
                    raise RuntimeError(f"Short read for {k}: {len(raw)} != {s1 - s0}")
                tensors[k] = (meta["dtype"], meta["shape"], raw)
        print(f"  [{idx_i:2d}/{len(by_shard)}] {shard}: extracted {len(keys)} tensors")

    # 3. Write standalone vision.safetensors + updated model.safetensors.index.json
    ordered_keys = sorted(tensors)
    out_header = {"__metadata__": {"format": "pt", "source_repo": args.repo, "source_revision": args.revision}}
    offset = 0
    for k in ordered_keys:
        dtype, shape, raw = tensors[k]
        out_header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)

    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad

    out_sf = out_dir / "vision.safetensors"
    h = hashlib.sha256()
    with out_sf.open("wb") as f:
        prefix = struct.pack("<Q", len(hdr_bytes))
        f.write(prefix)
        h.update(prefix)
        f.write(hdr_bytes)
        h.update(hdr_bytes)
        for k in ordered_keys:
            raw = tensors[k][2]
            f.write(raw)
            h.update(raw)

    out_idx = {
        "metadata": {"total_size": offset, "source_repo": args.repo, "source_revision": args.revision},
        "weight_map": {k: "vision.safetensors" for k in ordered_keys},
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2) + "\n")
    print(f"Wrote {out_sf} ({out_sf.stat().st_size:,} bytes, {len(ordered_keys)} tensors, sha256={h.hexdigest()})")
    print(f"Wrote {out_dir / 'model.safetensors.index.json'}")


if __name__ == "__main__":
    main()
