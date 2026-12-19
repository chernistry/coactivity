"""Keep legacy pytest temporary files inside a private session directory."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    # Python 3.9 cannot run pytest 9.0.3, which fixes CVE-2025-71176.
    if pytest.version_tuple >= (9, 0, 3) or config.option.basetemp is not None:
        return
    session_dir = TemporaryDirectory(prefix="coactivity-tests-")
    config.add_cleanup(session_dir.cleanup)
    config.option.basetemp = str(Path(session_dir.name) / "pytest")
