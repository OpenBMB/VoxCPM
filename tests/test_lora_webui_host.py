"""Test the training WebUI bind policy without importing Gradio or Torch."""

import ast
import unittest
from pathlib import Path
from typing import Optional


def _load_helpers():
    path = Path(__file__).resolve().parents[1] / "lora_ft_webui.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("resolve_host", "should_warn_host")
    ]
    namespace = {"Optional": Optional}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["resolve_host"], namespace["should_warn_host"]


resolve_host, should_warn_host = _load_helpers()


class TestLoraWebUIHost(unittest.TestCase):
    def test_default_is_loopback(self):
        self.assertEqual(resolve_host(None, None), "127.0.0.1")

    def test_environment_sets_host(self):
        self.assertEqual(resolve_host(None, "0.0.0.0"), "0.0.0.0")

    def test_cli_overrides_environment(self):
        self.assertEqual(resolve_host("::1", "0.0.0.0"), "::1")

    def test_trim_and_unwrap_hosts(self):
        self.assertEqual(resolve_host("  example.org\t", "::"), "example.org")
        self.assertEqual(resolve_host(" [::1] ", "::"), "::1")
        self.assertEqual(resolve_host(None, " [::] "), "::")

    def test_blank_sources_fall_through(self):
        for blank in ("", " \t "):
            with self.subTest(blank=blank):
                self.assertEqual(resolve_host(blank, " 0.0.0.0 "), "0.0.0.0")
                self.assertEqual(resolve_host(blank, blank), "127.0.0.1")

    def test_warn_on_wildcard_addresses(self):
        for address in (
            "0.0.0.0", "0", "0.0", "0.0.0", "00", "0x0", "000.000.000.000", "0.0.0.00",
            "::", "0:0:0:0:0:0:0:0", "[::]",
        ):
            for host in (address, f" \t{address} "):
                with self.subTest(host=host):
                    self.assertTrue(should_warn_host(host))

    def test_ipv4_mapped_ipv6_addresses(self):
        self.assertTrue(should_warn_host("::ffff:0.0.0.0"))
        self.assertTrue(should_warn_host("::ffff:0:0"))
        self.assertFalse(should_warn_host("::ffff:127.0.0.1"))

    def test_unicode_hosts_are_normalized_only_for_warnings(self):
        for host, expected in (
            ("０.０.０.０", True), ("：：", True), ("１２７．０．０．１", False),
            ("0。0。0。0", True), ("0｡0｡0｡0", True), ("127。0。0。1", False),
            ("0\u00ad.0.0.0", True), ("0\u200b.0.0.0", True), ("12\u00ad7.0.0.1", False),
        ):
            with self.subTest(host=host):
                self.assertEqual(resolve_host(host, None), host)
                self.assertEqual(should_warn_host(host), expected)

    def test_no_warning_for_specific_hosts(self):
        for host in ("127.0.0.1", "0x7f.1", "::1", " [::1] ", "localhost", "example.org", "192.0.2.1", "2001:db8::1"):
            with self.subTest(host=host):
                self.assertFalse(should_warn_host(host))

    def test_no_warning_for_invalid_addresses(self):
        for host in ("0 trailing", "0\x00", "0.0.0.256"):
            with self.subTest(host=host):
                self.assertFalse(should_warn_host(host))
