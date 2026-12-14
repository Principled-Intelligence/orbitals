"""The library must log through its own loggers, never through the root one.

The module-level functions of `logging` (`logging.debug`, `logging.warning`, …)
call `logging.basicConfig()` when the root logger has no handler, so a library
that uses them installs a stderr handler in the application that imported it.
"""

from __future__ import annotations

import logging

import pytest

from orbitals.claim_extractor import AsyncClaimExtractor, ClaimExtractor
from orbitals.scope_guard import AsyncScopeGuard, ScopeGuard
from orbitals.scope_guard_v2 import AsyncScopeGuardV2, ScopeGuardV2


@pytest.mark.parametrize(
    "client_cls",
    [
        ScopeGuard,
        AsyncScopeGuard,
        ScopeGuardV2,
        AsyncScopeGuardV2,
        ClaimExtractor,
        AsyncClaimExtractor,
    ],
)
def test_building_an_api_client_leaves_the_root_logger_alone(monkeypatch, client_cls):
    # pytest attaches its capture handlers to the root logger for the duration
    # of the test call, and `logging.basicConfig()` does nothing when a handler
    # exists. Empty the list here to reproduce an application that has not
    # configured logging.
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])

    client_cls(backend="api", api_url="http://127.0.0.1:8080", api_key="key")

    assert root.handlers == []


def test_default_model_notice_is_emitted_by_a_library_logger(caplog):
    with caplog.at_level(logging.WARNING):
        ClaimExtractor.maybe_map_model("claim-extractor")

    records = [r for r in caplog.records if "simplified model name" in r.message]
    assert records
    assert all(r.name.startswith("orbitals.") for r in records)
