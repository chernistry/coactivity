"""Check the exact GHCR package and every page of tags before publishing."""

import json
import os
import re
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MISSING = object()
PACKAGE = "https://api.github.com/users/chernistry/packages/container/coactivity"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise SystemExit("Unexpected registry redirect")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise SystemExit("Duplicate package response key")
    return obj


def read(url):
    headers = {
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json",
        "Cache-Control": "no-cache",
    }
    try:
        with build_opener(NoRedirect()).open(
            Request(url, headers=headers), timeout=20
        ) as response:
            if response.status != 200 or response.geturl() != url:
                raise SystemExit("Unexpected package response")
            if response.headers.get_content_type() != "application/json":
                raise SystemExit("Unexpected content type")
            result = json.load(response, object_pairs_hook=unique)
            if not isinstance(result, dict if url == PACKAGE else list):
                raise SystemExit("Unexpected package payload")
            return result
    except HTTPError as exc:
        # Missing version pages, proxies and generic 404s cannot authorize a push.
        if (
            url == PACKAGE
            and exc.code == 404
            and exc.geturl() == url
            and exc.headers.get_content_type() == "application/json"
        ):
            detail = json.load(exc, object_pairs_hook=unique)
            if (
                isinstance(detail, dict)
                and detail.get("message") == "Package not found."
                and detail.get("status") == "404"
                and detail.get("documentation_url")
                == "https://docs.github.com/rest/packages/packages#get-a-package-for-a-user"
            ):
                return _MISSING
        raise SystemExit(f"Package metadata unavailable (HTTP {exc.code})") from None


def require_absent(version, fetch=read):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise SystemExit("Invalid image version")
    package = fetch(PACKAGE)
    if package is _MISSING:
        print("Package has not yet been created")
        return
    if (
        not isinstance(package, dict)
        or package.get("package_type") != "container"
        or package.get("name") != "coactivity"
        or (package.get("repository") or {}).get("full_name") != "chernistry/coactivity"
    ):
        raise SystemExit("Unexpected package or repository")
    count = package["version_count"]
    if type(count) is not int or not 0 < count <= 10000:
        raise SystemExit("Unexpected package version count")
    seen = set()
    for offset in range(0, count, 100):
        rows = fetch(f"{PACKAGE}/versions?per_page=100&page={1 + offset // 100}")
        if not isinstance(rows, list) or len(rows) != min(100, count - offset):
            raise SystemExit("Incomplete package listing")
        for item in rows:
            key = item["id"]
            tags = item["metadata"]["container"]["tags"]
            if (
                type(key) is not int
                or key in seen
                or not isinstance(tags, list)
                or not all(isinstance(tag, str) for tag in tags)
            ):
                raise SystemExit("Invalid package metadata")
            seen.add(key)
            if version in tags:
                raise SystemExit("Image tag already exists")
    print("Checked all current package tags")


if __name__ == "__main__":
    require_absent(os.environ["VERSION"])
