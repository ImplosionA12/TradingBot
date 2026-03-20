"""
Shared fixtures for trading bot tests.
Patches out loguru to avoid file I/O during tests.
"""
import sys
import types
import pytest

# Minimal loguru stub so importing modules doesn't create log files
_fake_logger = types.SimpleNamespace(
    info=lambda *a, **kw: None,
    debug=lambda *a, **kw: None,
    warning=lambda *a, **kw: None,
    error=lambda *a, **kw: None,
    bind=lambda **kw: _fake_logger,
    remove=lambda *a, **kw: None,
    add=lambda *a, **kw: None,
)

# Stub the logger module so imports don't trigger file handlers
_logger_mod = types.ModuleType("utils.logger")
_logger_mod.get_logger = lambda name: _fake_logger
_logger_mod.logger = _fake_logger
sys.modules.setdefault("utils.logger", _logger_mod)

# Stub loguru itself
_loguru_mod = types.ModuleType("loguru")
_loguru_mod.logger = _fake_logger
sys.modules.setdefault("loguru", _loguru_mod)
