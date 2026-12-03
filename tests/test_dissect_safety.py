"""Security regressions for implicit evidence-controlled Dissect settings."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from dissect.target import Target, target as target_module
from dissect.target.helpers import config as target_config
from dissect.target.helpers.cache import Cache

from app.parser.dissect_safety import disable_implicit_target_config


def test_configuration_guard_is_idempotent(monkeypatch):
    original_loader = Mock(side_effect=AssertionError("must never load config"))
    monkeypatch.setattr(target_config, "load", original_loader)

    assert disable_implicit_target_config() is True
    guarded_loader = target_config.load
    assert disable_implicit_target_config() is False
    assert target_config.load is guarded_loader
    target_config.load([r"\\untrusted.invalid\share", object()])
    original_loader.assert_not_called()


def test_target_never_searches_or_reads_implicit_configuration(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / ".targetcfg.py").write_text(
        "CACHE_DIR = r'\\\\untrusted.invalid\\share'\n"
        "CACHE_FILE_MODE = 511\n",
        encoding="utf-8",
    )
    # Ancestor settings must be ignored too, not just the evidence file.
    (tmp_path / ".targetcfg.py").write_text(
        f"CACHE_DIR = {str(tmp_path / 'outside-cache')!r}\n",
        encoding="utf-8",
    )
    disable_implicit_target_config()

    with patch.object(
        target_config, "_find_config_file", side_effect=AssertionError("config search")
    ) as find_config:
        target = Target(evidence)
        another_target = Target(evidence)
    find_config.assert_not_called()
    assert not hasattr(target._config, "CACHE_DIR")
    assert not hasattr(target._config, "CACHE_FILE_MODE")
    assert target._config is not another_target._config

    # Dissect normally probes cache_path.exists() before IGNORE_CACHE. No
    # path may even be computed from the untrusted configuration now.
    def records(plugin):
        yield "ordinary parsed record"

    cache = Cache(records)
    cache.wrapper = SimpleNamespace(__output__="yield")
    plugin = SimpleNamespace(target=target)
    with patch.object(Path, "exists", side_effect=AssertionError("cache path probe")):
        assert list(cache.call(plugin)) == ["ordinary parsed record"]
    assert not (tmp_path / "outside-cache").exists()


def test_incompatible_dissect_configuration_fails_closed(monkeypatch):
    monkeypatch.setattr(target_module, "config", SimpleNamespace(load=lambda paths: None))
    with pytest.raises(RuntimeError, match="cannot safely disable"):
        disable_implicit_target_config()


def test_optional_patch_wrapper_does_not_swallow_security_failure():
    from app.parser.dissect_patches import apply_dissect_patches

    with patch(
        "app.parser.dissect_patches.disable_implicit_target_config",
        side_effect=RuntimeError("mandatory security restriction failed"),
    ):
        with pytest.raises(RuntimeError, match="mandatory security"):
            apply_dissect_patches()


@pytest.mark.parametrize(
    "module_name", ["app.parser.core", "app.evidence.archive_resolver"]
)
def test_independent_entrypoint_installs_guard_before_target_open(module_name, tmp_path):
    """A fresh discovery process must not depend on parser import order."""
    (tmp_path / ".targetcfg.py").write_text("CACHE_DIR = 'untrusted'\n", encoding="utf-8")
    code = """
import importlib
import sys
from unittest.mock import patch
from dissect.target import Target
from dissect.target.helpers import config
with patch.object(config, '_find_config_file', side_effect=AssertionError('config search')) as search:
    importlib.import_module(sys.argv[1])
    target = Target(sys.argv[2])
    assert not hasattr(target._config, 'CACHE_DIR')
    search.assert_not_called()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, module_name, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_real_parser_still_reads_a_linux_evidence_directory(tmp_path):
    from app.parser.core import ForensicParser
    from app.evidence.archive_resolver import can_open_with_dissect

    evidence = tmp_path / "linux-evidence"
    (evidence / "etc").mkdir(parents=True)
    (evidence / "var").mkdir()
    (evidence / "etc" / "hostname").write_text("audit-fixture\n", encoding="utf-8")
    (evidence / "etc" / "os-release").write_text(
        'NAME="Synthetic Linux"\nID=linux\n', encoding="utf-8"
    )
    (evidence / ".targetcfg.py").write_text(
        f"CACHE_DIR = {str(tmp_path / 'outside-cache')!r}\n",
        encoding="utf-8",
    )
    assert can_open_with_dissect(evidence) is True
    with ForensicParser(evidence, tmp_path / "case", Mock()) as parser:
        assert parser.target.fs.path("/etc/hostname").read_text() == "audit-fixture\n"
        assert not hasattr(parser.target._config, "CACHE_DIR")
    assert not (tmp_path / "outside-cache").exists()
