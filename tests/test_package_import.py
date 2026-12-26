"""Tests for the lightweight, lazily loaded ``voxcpm`` package namespace."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = "\n".join(
    [
        "import sys",
        "import types",
        "",
        "core = types.ModuleType('voxcpm.core')",
        "class StubVoxCPM:",
        "    pass",
        "core.VoxCPM = StubVoxCPM",
        "core.resolve_model_path = lambda path: path",
        "sys.modules['voxcpm.core'] = core",
        "",
        "import voxcpm",
        "",
        "assert 'VoxCPM' not in vars(voxcpm)",
        "assert 'resolve_model_path' not in vars(voxcpm)",
        "from voxcpm import VoxCPM, resolve_model_path",
        "assert VoxCPM is core.VoxCPM",
        "assert resolve_model_path is core.resolve_model_path",
        "assert voxcpm.VoxCPM is core.VoxCPM",
        "assert 'VoxCPM' in vars(voxcpm)",
        "assert 'VoxCPM' in dir(voxcpm)",
        "assert voxcpm.core is core",
        "try:",
        "    voxcpm.missing_symbol",
        "except AttributeError:",
        "    pass",
        "else:",
        "    raise AssertionError('missing attribute did not raise AttributeError')",
        "print('ok')",
        "",
    ]
)


def test_public_api_is_lazily_loaded_and_import_compatible(tmp_path):
    script = tmp_path / "check_package.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    pythonpath = [str(ROOT / "src")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
