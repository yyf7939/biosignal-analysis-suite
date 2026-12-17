"""Workspace-local scratch directories for tests.

``tempfile.TemporaryDirectory`` creates a mode-0700 directory.  On some
Windows sandbox profiles the resulting ACL prevents even the creating process
from writing children into it, so tests that need a real writable directory
use an ordinary ``mkdir`` under a git-ignored workspace path instead.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]


def scratch_root() -> Path:
    configured = os.environ.get("BIOSIG_TEST_TMPDIR")
    base = Path(configured).expanduser() if configured else ROOT / ".tmp-tests"
    base.mkdir(parents=True, exist_ok=True)
    return base


@contextlib.contextmanager
def workspace_temp_dir(prefix: str = "test-") -> Iterator[str]:
    """Yield a unique workspace-local directory and remove it afterwards."""

    path = scratch_root() / f"{prefix}{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        # Cleanup must not turn a sandbox ACL limitation into a test failure.
        shutil.rmtree(path, ignore_errors=True)
