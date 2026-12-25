"""Shared fixtures."""

import aikit
import pytest


@pytest.fixture(autouse=True)
def no_model_lookup(monkeypatch):
    """Keep the preflight off the network: by default the catalog is unreadable."""
    monkeypatch.setattr(
        aikit,
        "check_model",
        lambda model, provider=None, **kw: aikit.ModelCheck("unknown", model, provider or "local"),
    )
