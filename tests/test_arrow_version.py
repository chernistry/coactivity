"""The optional reader checks the installed version before opening any file."""
import sys
from types import SimpleNamespace

import pytest

from coactivity.interchange import _arrow


@pytest.mark.parametrize("version", ["14.0.2", "21.0.0", "23.0.0", "23.0.1rc1", "unknown"])
def test_unsupported_arrow_fails_early(monkeypatch, version):
    monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(__version__=version))
    with pytest.raises(ImportError, match="PyArrow 23.0.1"):
        _arrow()


def test_minimum_stable_arrow(monkeypatch):
    package = SimpleNamespace(__version__="23.0.1")
    monkeypatch.setitem(sys.modules, "pyarrow", package)
    if sys.version_info < (3, 10):
        with pytest.raises(ImportError, match="Python 3.10"):
            _arrow()
    else:
        assert _arrow() is package
