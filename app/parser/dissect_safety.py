"""Mandatory restrictions for Dissect inside the AIFT process.

Dissect normally searches evidence, working-directory and home-directory
ancestors for ``.targetcfg.py``. Even though recent versions parse only
constant assignments, these files can select host cache paths (including
Windows network shares). AIFT treats evidence as data, so none of those
implicit configuration files are loaded.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

__all__ = ["disable_implicit_target_config"]


def _empty_target_config(paths: Any = None) -> ModuleType:
    """Return a fresh configuration without inspecting any supplied path."""
    return ModuleType("config")


def disable_implicit_target_config() -> bool:
    """Disable Dissect's implicit filesystem configuration for this process.

    The permanent replacement also covers child targets created internally
    by Dissect. It runs before any target is opened, rather than clearing
    ``CACHE_DIR`` after a loader or plugin may already have used it. It does
    not alter the evidence or temporarily restore an unsafe loader between
    concurrent tasks.

    Unlike optional compatibility patches, an incompatible Dissect API
    raises and prevents AIFT from continuing without this protection.

    Returns:
        True if the restriction was installed, False if already installed.
    """
    from dissect.target import target as target_module
    from dissect.target.helpers import config as target_config

    if (
        getattr(target_module, "config", None) is not target_config
        or not callable(getattr(target_config, "load", None))
    ):
        raise RuntimeError(
            "Unsupported Dissect configuration interface: AIFT cannot safely "
            "disable implicit target configuration."
        )
    if target_config.load is _empty_target_config:
        return False
    target_config.load = _empty_target_config
    return True
