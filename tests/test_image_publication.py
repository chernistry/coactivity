"""Exercise package absence and immutable tag gates without a registry."""

from email.message import Message
from io import BytesIO
from urllib.error import HTTPError
import json

import pytest
from scripts import require_absent_image as guard


def info(n):
    return dict(
        name="coactivity",
        package_type="container",
        version_count=n,
        repository={"full_name": "chernistry/coactivity"},
    )


def entry(n, tag="0.3.0"):
    return dict(id=n, metadata={"container": {"tags": [tag]}})


def test_tag_pagination():
    def fetch(path):
        if path == guard.PACKAGE:
            return info(101)
        if path.endswith("&page=1"):
            return [entry(i) for i in range(100)]
        assert path.endswith("&page=2")
        return [entry(101, "0.4.0")]

    guard.require_absent("0.4.1", fetch)
    with pytest.raises(SystemExit, match="already exists"):
        guard.require_absent("0.4.0", fetch)


@pytest.mark.parametrize(
    "rows", [[], None, [entry(0), entry(0)], [entry(0)], [entry(0), entry(1, True)]]
)
def test_missing_or_ambiguous_version_information(rows):
    with pytest.raises(SystemExit):
        guard.require_absent(
            "0.4.0", lambda url: info(2) if url == guard.PACKAGE else rows
        )


def test_wrong_repo_or_bad_version():
    with pytest.raises(SystemExit):
        guard.require_absent("0.4.0", lambda url: dict(info(1), repository=None))
    with pytest.raises(SystemExit):
        guard.require_absent("latest", lambda url: None)


def test_only_specific_registry_response_confirms_new_package(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "synthetic")
    url = guard.PACKAGE
    headers = Message()
    headers["Content-Type"] = "application/json; charset=utf-8"

    class Registry:
        def open(self, req, timeout):
            assert req.full_url == url
            raise HTTPError(
                target, code, "failure", headers, BytesIO(json.dumps(detail).encode())
            )

    monkeypatch.setattr(guard, "build_opener", lambda *a: Registry())
    data = dict(
        message="Package not found.",
        status="404",
        documentation_url="https://docs.github.com/rest/packages/packages#get-a-package-for-a-user",
    )
    target, code, detail = url, 404, data
    guard.require_absent("0.4.0")
    for target, code, detail in (
        (url, 403, data),
        (url, 404, dict(data, documentation_url=data["documentation_url"] + "-wrong")),
        (url, 404, {"message": "Not Found"}),
        (url + "/versions", 404, data),
    ):
        with pytest.raises(SystemExit):
            guard.require_absent("0.4.0")


@pytest.mark.parametrize(
    "payload,kind",
    [(None, "application/json"), ([], "application/json"), ({}, "text/html")],
)
def test_ambiguous_success_cannot_confirm_absence(monkeypatch, payload, kind):
    monkeypatch.setenv("GH_TOKEN", "synthetic")

    class Registry:
        def open(self, req, timeout):
            value = BytesIO(json.dumps(payload).encode())
            value.geturl = lambda: guard.PACKAGE
            value.status = 200
            value.headers = Message()
            value.headers["Content-Type"] = kind
            return value

    monkeypatch.setattr(guard, "build_opener", lambda *a: Registry())
    with pytest.raises(SystemExit):
        guard.require_absent("0.4.0")
    with pytest.raises(SystemExit):
        guard.require_absent("0.4.0", lambda url: None)
