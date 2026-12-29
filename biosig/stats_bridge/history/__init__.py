"""Use the same strictly read-only decoder as standalone statistics."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def read_history(spec: dict) -> pd.DataFrame:
    """No ArtifactStore/BlobStore creation, resume or writes in the source run."""
    from bsstats.io.history import read_history as read_verified_history

    return read_verified_history(spec)


__all__ = ["read_history"]
