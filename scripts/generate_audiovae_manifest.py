#!/usr/bin/env python3
"""
Generate per-tensor SHA-256 manifest for AudioVAE V2 checkpoint.

This script computes the manifest from the original VoxCPM2 `audiovae.pth`
checkpoint in the format specified in GitHub issue #504.

Usage:
    python scripts/generate_audiovae_manifest.py <path/to/audiovae.pth> [output.tsv]

The manifest format:
    Line 1: source_sha256<tab><original file SHA-256>
    Line 2: name<tab>dtype<tab>shape<tab>sha256 (header)
    Lines 3+: one row per tensor, sorted by ASCII key name.
              Columns: name, dtype (F32/I32/...), shape (comma-separated), sha256
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from voxcpm.utils.weight_manifest import (
    compute_file_sha256,
    generate_manifest,
    load_checkpoint_tensors,
)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1

    checkpoint_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1

    print(f"Loading checkpoint: {checkpoint_path}", file=sys.stderr)
    source_hash = compute_file_sha256(checkpoint_path)
    print(f"Source file SHA-256: {source_hash}", file=sys.stderr)

    tensors = load_checkpoint_tensors(checkpoint_path)
    print(f"Loaded {len(tensors)} tensors", file=sys.stderr)

    manifest = generate_manifest(tensors, source_hash)

    if output_path:
        output_path.write_text(manifest, encoding="ascii")
        print(f"Manifest written to {output_path}", file=sys.stderr)
    else:
        sys.stdout.write(manifest)

    return 0


if __name__ == "__main__":
    sys.exit(main())
