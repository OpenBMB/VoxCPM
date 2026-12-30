"""Tests for weight manifest generation utilities."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = ROOT / "src" / "voxcpm" / "utils" / "weight_manifest.py"
spec = importlib.util.spec_from_file_location("voxcpm.utils.weight_manifest", MANIFEST_PATH)
wm = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(wm)


class TestTensorSha256:
    def test_tensor_sha256_simple(self):
        """Test SHA-256 computation for a simple 1D tensor."""
        tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        hash_val = wm.tensor_sha256(tensor)
        assert len(hash_val) == 64
        assert all(c in "0123456789abcdef" for c in hash_val)

    def test_tensor_sha256_deterministic(self):
        """Same tensor data should produce same hash."""
        tensor1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        tensor2 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        assert wm.tensor_sha256(tensor1) == wm.tensor_sha256(tensor2)

    def test_tensor_sha256_different_data(self):
        """Different tensor data should produce different hash."""
        tensor1 = torch.tensor([1.0, 2.0], dtype=torch.float32)
        tensor2 = torch.tensor([1.0, 3.0], dtype=torch.float32)
        assert wm.tensor_sha256(tensor1) != wm.tensor_sha256(tensor2)

    def test_tensor_sha256_2d_c_order(self):
        """SHA-256 for 2D tensor must use C order (row-major) bytes."""
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        hash_val = wm.tensor_sha256(tensor)
        expected_bytes = tensor.numpy().tobytes(order="C")
        expected_hash = hashlib.sha256(expected_bytes).hexdigest()
        assert hash_val == expected_hash

    def test_tensor_sha256_non_contiguous(self):
        """SHA-256 for a non-contiguous tensor view must equal its C-order content."""
        full = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)
        view = full[:, ::2]  # non-contiguous stride
        assert not view.is_contiguous()
        hash_val = wm.tensor_sha256(view)
        expected = full[:, [0, 2]].contiguous()
        expected_hash = hashlib.sha256(expected.numpy().tobytes(order="C")).hexdigest()
        assert hash_val == expected_hash

    def test_tensor_sha256_int32(self):
        """SHA-256 for int32 tensor."""
        tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
        hash_val = wm.tensor_sha256(tensor)
        expected_bytes = tensor.numpy().tobytes(order="C")
        assert hash_val == hashlib.sha256(expected_bytes).hexdigest()


class TestDtypeToStr:
    def test_common_dtypes(self):
        assert wm.dtype_to_str(torch.float32) == "F32"
        assert wm.dtype_to_str(torch.int32) == "I32"
        assert wm.dtype_to_str(torch.int64) == "I64"
        assert wm.dtype_to_str(torch.float16) == "F16"
        assert wm.dtype_to_str(torch.uint8) == "U8"
        assert wm.dtype_to_str(torch.int8) == "I8"
        assert wm.dtype_to_str(torch.int16) == "I16"
        assert wm.dtype_to_str(torch.bool) == "BOOL"

    def test_unsupported_dtype_raises(self):
        with pytest.raises(ValueError, match="Unsupported dtype"):
            wm.dtype_to_str(torch.complex64)


class TestShapeToStr:
    def test_scalar_shape(self):
        assert wm.shape_to_str(()) == ""

    def test_1d_shape(self):
        assert wm.shape_to_str((10,)) == "10"

    def test_2d_shape(self):
        assert wm.shape_to_str((3, 4)) == "3,4"

    def test_3d_shape(self):
        assert wm.shape_to_str((2, 3, 4)) == "2,3,4"

    def test_no_spaces(self):
        assert " " not in wm.shape_to_str((128, 64, 3))


class TestLoadCheckpointTensors:
    def test_raw_state_dict(self, tmp_path):
        """Loading a plain state_dict checkpoint returns the dict directly."""
        ckpt = {"w": torch.tensor([1.0]), "b": torch.tensor([0.0])}
        path = tmp_path / "raw.pth"
        torch.save(ckpt, path)
        loaded = wm.load_checkpoint_tensors(path)
        assert set(loaded.keys()) == {"w", "b"}

    def test_wrapped_state_dict(self, tmp_path):
        """Loading {'state_dict': ...} returns the inner state_dict."""
        inner = {"w": torch.tensor([1.0]), "b": torch.tensor([0.0])}
        ckpt = {"state_dict": inner, "epoch": 5}
        path = tmp_path / "wrapped.pth"
        torch.save(ckpt, path)
        loaded = wm.load_checkpoint_tensors(path)
        assert set(loaded.keys()) == {"w", "b"}


class TestGenerateManifest:
    def test_manifest_format(self):
        """Manifest lines 1/2 follow the exact TSV format."""
        tensors = {
            "decoder.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            "encoder.bias": torch.tensor([0.0], dtype=torch.float32),
        }
        source_hash = "a" * 64
        manifest = wm.generate_manifest(tensors, source_hash)

        lines = manifest.split("\n")
        # Last element is empty due to trailing LF
        assert lines[-1] == ""
        lines = lines[:-1]

        assert lines[0] == f"source_sha256\t{source_hash}"
        assert lines[1] == "name\tdtype\tshape\tsha256"
        # Sorted by ASCII: decoder.weight < encoder.bias
        assert lines[2].startswith("decoder.weight\t")
        assert lines[3].startswith("encoder.bias\t")
        for line in lines[2:]:
            fields = line.split("\t")
            assert len(fields) == 4

    def test_manifest_ends_with_single_lf(self):
        tensors = {"a": torch.tensor([1.0])}
        manifest = wm.generate_manifest(tensors, "x" * 64)
        assert manifest.endswith("\n")
        assert not manifest.endswith("\n\n")

    def test_manifest_row_content(self):
        """Data rows contain name, dtype, shape, sha256."""
        tensors = {"enc.w": torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)}
        manifest = wm.generate_manifest(tensors, "y" * 64)
        lines = manifest.rstrip("\n").split("\n")
        row = lines[2].split("\t")
        assert row[0] == "enc.w"
        assert row[1] == "F32"
        assert row[2] == "1,4"
        expected_hash = wm.tensor_sha256(tensors["enc.w"])
        assert row[3] == expected_hash

    def test_manifest_sorting_ascii(self):
        """Keys must be sorted by exact ASCII order."""
        tensors = {
            "Z": torch.tensor([1.0]),
            "a": torch.tensor([1.0]),
            "A": torch.tensor([1.0]),
            "0": torch.tensor([1.0]),
        }
        manifest = wm.generate_manifest(tensors, "x" * 64)
        lines = manifest.rstrip("\n").split("\n")
        data_lines = lines[2:]
        assert data_lines[0].startswith("0\t")
        assert data_lines[1].startswith("A\t")
        assert data_lines[2].startswith("Z\t")
        assert data_lines[3].startswith("a\t")

    def test_manifest_body_sha256_reproducible(self):
        """Hashing the manifest body (line 2 onward) is deterministic."""
        tensors = {
            "a": torch.tensor([1.0, 2.0], dtype=torch.float32),
            "b": torch.tensor([3.0, 4.0], dtype=torch.float32),
        }
        m1 = wm.generate_manifest(tensors, "z" * 64)
        m2 = wm.generate_manifest(tensors, "z" * 64)
        assert m1 == m2
        body1 = m1.split("\n", 1)[1]
        body2 = m2.split("\n", 1)[1]
        assert body1 == body2
        assert hashlib.sha256(body1.encode("ascii")).hexdigest() == hashlib.sha256(
            body2.encode("ascii")
        ).hexdigest()


class TestVerifyConversion:
    def test_identical_tensors(self):
        orig = {
            "a": torch.tensor([1.0, 2.0], dtype=torch.float32),
            "b": torch.tensor([3.0], dtype=torch.float32),
        }
        conv = {
            "a": torch.tensor([1.0, 2.0], dtype=torch.float32),
            "b": torch.tensor([3.0], dtype=torch.float32),
        }
        matching, mismatched, missing = wm.verify_conversion(orig, conv)
        assert matching == ["a", "b"]
        assert mismatched == []
        assert missing == []

    def test_mismatched_shape(self):
        orig = {"a": torch.tensor([1.0, 2.0], dtype=torch.float32)}
        conv = {"a": torch.tensor([1.0], dtype=torch.float32)}
        matching, mismatched, missing = wm.verify_conversion(orig, conv)
        assert matching == []
        assert mismatched == ["a"]
        assert missing == []

    def test_mismatched_dtype(self):
        orig = {"a": torch.tensor([1, 2], dtype=torch.int32)}
        conv = {"a": torch.tensor([1, 2], dtype=torch.int64)}
        matching, mismatched, missing = wm.verify_conversion(orig, conv)
        assert matching == []
        assert mismatched == ["a"]
        assert missing == []

    def test_mismatched_bytes_same_shape_dtype(self):
        orig = {"a": torch.tensor([1.0, 2.0], dtype=torch.float32)}
        conv = {"a": torch.tensor([1.0, 3.0], dtype=torch.float32)}
        matching, mismatched, missing = wm.verify_conversion(orig, conv)
        assert matching == []
        assert mismatched == ["a"]
        assert missing == []

    def test_missing_in_converted(self):
        orig = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
        conv = {"a": torch.tensor([1.0])}
        matching, mismatched, missing = wm.verify_conversion(orig, conv)
        assert matching == ["a"]
        assert mismatched == []
        assert missing == ["b"]


class TestComputeFileSha256:
    def test_file_sha256(self, tmp_path):
        content = b"hello world"
        path = tmp_path / "test.bin"
        path.write_bytes(content)
        assert wm.compute_file_sha256(path) == hashlib.sha256(content).hexdigest()

    def test_file_sha256_empty(self, tmp_path):
        path = tmp_path / "empty.bin"
        path.write_bytes(b"")
        assert wm.compute_file_sha256(path) == hashlib.sha256(b"").hexdigest()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
