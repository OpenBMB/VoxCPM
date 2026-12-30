"""Utilities for generating per-tensor SHA-256 manifests from model checkpoints."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute SHA-256 hash of a file's contents."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """
    Compute SHA-256 of a tensor's contiguous little-endian bytes in C order.

    Args:
        tensor: A torch.Tensor on CPU.

    Returns:
        Lowercase hex SHA-256 of the tensor's contiguous little-endian C-order bytes.
    """
    if tensor.is_cuda:
        tensor = tensor.cpu()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    arr = tensor.numpy()
    if not arr.flags["C_CONTIGUOUS"]:
        arr = arr.copy(order="C")
    sha256 = hashlib.sha256()
    sha256.update(arr.tobytes(order="C"))
    return sha256.hexdigest()


def dtype_to_str(dtype: torch.dtype) -> str:
    """Convert torch dtype to manifest string (F32, I32, etc.)."""
    if dtype == torch.float32:
        return "F32"
    if dtype == torch.int32:
        return "I32"
    if dtype == torch.int64:
        return "I64"
    if dtype == torch.float16:
        return "F16"
    if dtype == torch.bfloat16:
        return "BF16"
    if dtype == torch.uint8:
        return "U8"
    if dtype == torch.int8:
        return "I8"
    if dtype == torch.int16:
        return "I16"
    if dtype == torch.bool:
        return "BOOL"
    if dtype == torch.complex64:
        return "C64"
    if dtype == torch.complex128:
        return "C128"
    raise ValueError(f"Unsupported dtype for manifest: {dtype}")


def shape_to_str(shape: torch.Size | List[int] | Tuple[int, ...]) -> str:
    """Convert tensor shape to comma-separated string without spaces."""
    return ",".join(str(d) for d in shape)


def load_checkpoint_tensors(filepath: str | Path) -> Dict[str, torch.Tensor]:
    """
    Load tensors from a PyTorch checkpoint file (.pth, .bin, .ckpt).

    Handles both raw state_dict and wrapped {"state_dict": ...} checkpoints.
    """
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def load_safetensors_tensors(filepath: str | Path) -> Dict[str, torch.Tensor]:
    """Load tensors from a safetensors file."""
    from safetensors.torch import load_file

    return load_file(str(filepath), device="cpu")


def generate_manifest(
    tensors: Dict[str, torch.Tensor], source_file_hash: str
) -> str:
    """
    Generate per-tensor SHA-256 manifest in the specified TSV format.

    Format:
    - Line 1: source_sha256<tab><original file hash>
    - Line 2: name<tab>dtype<tab>shape<tab>sha256 (header)
    - Lines 3+: one row per tensor, sorted by ASCII key name.
      Columns: name, dtype (F32/I32/...), shape (comma-separated dims), sha256

    Args:
        tensors: Dict mapping tensor name to tensor.
        source_file_hash: SHA-256 of the original checkpoint file.

    Returns:
        Manifest string with LF line endings.
    """
    lines = []
    lines.append(f"source_sha256\t{source_file_hash}")
    lines.append("name\tdtype\tshape\tsha256")

    for name in sorted(tensors.keys()):
        tensor = tensors[name]
        dtype_str = dtype_to_str(tensor.dtype)
        shape_str = shape_to_str(tensor.shape)
        tensor_hash = tensor_sha256(tensor)
        lines.append(f"{name}\t{dtype_str}\t{shape_str}\t{tensor_hash}")

    return "\n".join(lines) + "\n"


def verify_conversion(
    original_tensors: Dict[str, torch.Tensor],
    converted_tensors: Dict[str, torch.Tensor],
) -> Tuple[List[str], List[str], List[str]]:
    """
    Verify bit-for-bit identity between original and converted tensors.

    Args:
        original_tensors: Tensors from original checkpoint.
        converted_tensors: Tensors from converted checkpoint.

    Returns:
        Tuple of (matching_keys, mismatched_keys, missing_keys).
        - matching_keys: keys present in both with identical sha256.
        - mismatched_keys: keys present in both but different sha256/dtype/shape.
        - missing_keys: keys in original but not in converted.
    """
    matching = []
    mismatched = []
    missing = []

    for name in sorted(original_tensors.keys()):
        if name not in converted_tensors:
            missing.append(name)
            continue
        orig_tensor = original_tensors[name]
        conv_tensor = converted_tensors[name]
        if (
            orig_tensor.shape == conv_tensor.shape
            and orig_tensor.dtype == conv_tensor.dtype
            and tensor_sha256(orig_tensor) == tensor_sha256(conv_tensor)
        ):
            matching.append(name)
        else:
            mismatched.append(name)

    return matching, mismatched, missing


def main_generate_manifest() -> int:
    """
    CLI entry point for generating manifest from an original checkpoint.

    Usage: python -m voxcpm.utils.weight_manifest <checkpoint.pth> [output.tsv]
    """
    if len(sys.argv) < 2:
        print(
            "Usage: python -m voxcpm.utils.weight_manifest <checkpoint.pth> [output.tsv]",
            file=sys.stderr,
        )
        return 1

    checkpoint_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1

    source_hash = compute_file_sha256(checkpoint_path)
    tensors = load_checkpoint_tensors(checkpoint_path)
    manifest = generate_manifest(tensors, source_hash)

    if output_path:
        output_path.write_text(manifest, encoding="ascii")
        print(f"Manifest written to {output_path}", file=sys.stderr)
    else:
        print(manifest, end="")

    return 0


def main_verify_conversion() -> int:
    """
    CLI entry point for verifying a conversion against original.

    Usage: python -m voxcpm.utils.weight_manifest verify <original.pth> <converted.safetensors>
    """
    if len(sys.argv) < 4 or sys.argv[1] != "verify":
        print(
            "Usage: python -m voxcpm.utils.weight_manifest verify <original.pth> <converted.safetensors>",
            file=sys.stderr,
        )
        return 1

    original_path = Path(sys.argv[2])
    converted_path = Path(sys.argv[3])

    if not original_path.exists():
        print(f"Original checkpoint not found: {original_path}", file=sys.stderr)
        return 1
    if not converted_path.exists():
        print(f"Converted checkpoint not found: {converted_path}", file=sys.stderr)
        return 1

    original_tensors = load_checkpoint_tensors(original_path)
    converted_tensors = load_safetensors_tensors(converted_path)

    matching, mismatched, missing = verify_conversion(original_tensors, converted_tensors)

    print(f"Total original tensors: {len(original_tensors)}")
    print(f"Total converted tensors: {len(converted_tensors)}")
    print(f"Matching: {len(matching)}")
    print(f"Mismatched: {len(mismatched)}")
    print(f"Missing in converted: {len(missing)}")

    if mismatched:
        print("\nMismatched tensors:", file=sys.stderr)
        for name in mismatched:
            orig = original_tensors[name]
            conv = converted_tensors[name]
            print(f"  {name}: orig={orig.dtype}{tuple(orig.shape)} converted={conv.dtype}{tuple(conv.shape)}", file=sys.stderr)

    if missing:
        print("\nMissing tensors:", file=sys.stderr)
        for name in missing:
            print(f"  {name}", file=sys.stderr)

    extra = set(converted_tensors.keys()) - set(original_tensors.keys())
    if extra:
        print("\nExtra tensors in converted:", file=sys.stderr)
        for name in sorted(extra):
            print(f"  {name}", file=sys.stderr)

    if mismatched or missing or extra:
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        sys.exit(main_verify_conversion())
    else:
        sys.exit(main_generate_manifest())
