"""VoxCPM package.

Keep the package import lightweight: the heavy inference dependencies behind
``voxcpm.core`` are loaded only when ``VoxCPM`` or ``resolve_model_path`` is
first accessed. This lets lightweight entry points such as ``voxcpm version``
run without torch or huggingface_hub installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "VoxCPM",
    "resolve_model_path",
]

if TYPE_CHECKING:
    from .core import VoxCPM, resolve_model_path


def __getattr__(name: str) -> Any:
    if name in __all__:
        core = import_module(".core", __name__)
        value = getattr(core, name)
        globals()[name] = value
        return value
    if name == "core":
        return import_module(".core", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
