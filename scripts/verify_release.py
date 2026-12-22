"""Verify and stage the owner-selected Coactivity release for PyPI."""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import time
import zipfile
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


PROJECT = "coactivity"
OWNER = "chernistry"
REPOSITORY_ID = 1495185620
REPOSITORY_API = f"https://api.github.com/repos/{OWNER}/{PROJECT}"
RELEASE_DOWNLOAD = f"https://github.com/{OWNER}/{PROJECT}/releases/download"
DIST = Path("dist")
UPLOAD = Path("upload")
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
COMMIT = r"[0-9a-f]{40}"
SHA256 = r"[0-9a-f]{64}"


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


@dataclass(frozen=True)
class Release:
    version: str
    source_sha: str
    wheel_sha256: str
    sdist_sha256: str

    def __post_init__(self):
        require(re.fullmatch(VERSION, self.version), "Use a canonical X.Y.Z version.")
        require(
            re.fullmatch(COMMIT, self.source_sha), "Use a full lowercase commit SHA."
        )
        require(
            re.fullmatch(SHA256, self.wheel_sha256)
            and re.fullmatch(SHA256, self.sdist_sha256),
            "Use lowercase 64-character SHA-256 values for both distributions.",
        )

    @property
    def tag(self):
        return f"v{self.version}"

    @property
    def digests(self):
        return {
            f"{PROJECT}-{self.version}-py3-none-any.whl": self.wheel_sha256,
            f"{PROJECT}-{self.version}.tar.gz": self.sdist_sha256,
        }

    @property
    def registry_url(self):
        return f"https://pypi.org/pypi/{PROJECT}/{self.version}/json"


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(urlsplit(newurl).scheme == "https", "Refused a non-HTTPS redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = build_opener(HTTPSRedirects())


def unique_json_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "The JSON response contains duplicate object keys.")
    return obj


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise VerificationError("Refused an authenticated API redirect.")


def get_json(url, *, allow_missing=False, expect_list=False):
    headers = {"Accept": "application/json", "Cache-Control": "no-cache"}
    opener = OPENER
    token = os.environ.get("GH_TOKEN")
    # Keep the original public environment checks independent of token scopes.
    if (
        token
        and url.startswith(REPOSITORY_API + "/")
        and not url.startswith(REPOSITORY_API + "/environments/")
    ):
        headers["Authorization"] = "Bearer " + token
        opener = build_opener(NoRedirects())
    try:
        with opener.open(Request(url, headers=headers), timeout=20) as response:
            require(
                response.status == 200 and response.geturl() == url,
                f"Unexpected response from {url}",
            )
            payload = json.load(response, object_pairs_hook=unique_json_object)
    except HTTPError as error:
        if allow_missing and error.code == 404 and error.geturl() == url:
            return None
        raise VerificationError(f"HTTP {error.code} from {url}") from error
    require(
        isinstance(payload, list if expect_list else dict),
        f"Expected a JSON {'array' if expect_list else 'object'} from {url}",
    )
    return payload


def verify_environment():
    url = f"{REPOSITORY_API}/environments/pypi"
    environment = get_json(url)
    policy = environment.get("deployment_branch_policy") or {}
    reviewers = [
        rule
        for rule in environment["protection_rules"]
        if rule.get("type") == "required_reviewers"
    ]
    require(
        environment.get("name") == "pypi"
        and environment.get("can_admins_bypass") is False
        and policy.get("custom_branch_policies") is True
        and policy.get("protected_branches") is False
        and len(reviewers) == 1
        and reviewers[0].get("prevent_self_review") is False
        and len(reviewers[0]["reviewers"]) == 1
        and reviewers[0]["reviewers"][0].get("type") == "User"
        and reviewers[0]["reviewers"][0]["reviewer"].get("login") == OWNER,
        "The pypi environment must require approval by the repository owner.",
    )
    policies = get_json(f"{url}/deployment-branch-policies")
    rules = policies["branch_policies"]
    require(
        policies.get("total_count") == 1
        and len(rules) == 1
        and rules[0].get("name") == "main"
        and rules[0].get("type") == "branch",
        "The pypi environment must allow only the main branch.",
    )


def verify_tag(release):
    tag = get_json(f"{REPOSITORY_API}/git/ref/tags/{release.tag}")
    require(
        tag.get("ref") == f"refs/tags/{release.tag}"
        and tag["object"].get("type") == "commit"
        and tag["object"].get("sha") == release.source_sha,
        f"{release.tag} must be a lightweight tag at {release.source_sha}.",
    )


def current_main():
    main = get_json(f"{REPOSITORY_API}/git/ref/heads/main")
    main_sha = main["object"]["sha"]
    require(
        main.get("ref") == "refs/heads/main"
        and main["object"].get("type") == "commit"
        and re.fullmatch(COMMIT, main_sha),
        "Could not determine the current main commit.",
    )
    return main_sha


def verify_source(release):
    verify_tag(release)
    main_sha = current_main()
    if main_sha != release.source_sha:
        comparison = get_json(
            f"{REPOSITORY_API}/compare/{release.source_sha}...{main_sha}?per_page=1"
        )
        require(
            comparison.get("status") == "ahead"
            and comparison["merge_base_commit"].get("sha") == release.source_sha,
            f"{release.source_sha} must be an ancestor of main.",
        )

    verify_ci(release.source_sha)


def latest_run(sha, workflow, name):
    query = urlencode(
        {"branch": "main", "event": "push", "head_sha": sha, "per_page": 100}
    )
    result = get_json(f"{REPOSITORY_API}/actions/workflows/{workflow}/runs?{query}")
    runs = result["workflow_runs"]
    require(
        isinstance(runs, list) and len(runs) == result.get("total_count"),
        f"Could not establish the latest {name} run.",
    )
    if not runs:
        return False
    keys = [(run["run_number"], run["run_attempt"]) for run in runs]
    require(
        all(type(v) is int and v > 0 for pair in keys for v in pair)
        and len(set(keys)) == len(keys),
        f"Ambiguous latest {name} run.",
    )
    latest = runs[keys.index(max(keys))]
    require(
        latest.get("path", "").partition("@")[0] == f".github/workflows/{workflow}"
        and latest.get("head_branch") == "main"
        and latest.get("event") == "push"
        and latest.get("head_sha") == sha
        and latest["repository"].get("id") == REPOSITORY_ID
        and latest["head_repository"].get("id") == REPOSITORY_ID
        and (
            latest.get("status") != "completed" or latest.get("conclusion") == "success"
        ),
        f"The latest {name} run for the push of {sha} to main must succeed.",
    )
    return latest.get("status") == "completed"


def verify_ci(sha, *, attempts=1, interval=30):
    for attempt in range(attempts):
        pending = [
            name
            for workflow, name in (
                ("test.yml", "Tests"),
                ("native.yml", "Native tests"),
            )
            if not latest_run(sha, workflow, name)
        ]
        if not pending:
            return
        if attempt + 1 < attempts:
            time.sleep(interval)
    raise VerificationError(f"Missing or incomplete latest {pending[0]} run for {sha}.")


def checksum_manifest(release):
    return "".join(
        f"{digest}  {name}\n" for name, digest in sorted(release.digests.items())
    ).encode("ascii")


def verify_release_assets(release, *, manifest=False):
    published = get_json(f"{REPOSITORY_API}/releases/tags/{release.tag}")
    require(
        published.get("tag_name") == release.tag
        and published.get("draft") is False
        and published.get("prerelease") is False,
        f"Expected a published stable GitHub release for {release.tag}.",
    )
    urls = {}
    expected = release.digests
    if manifest:
        expected["SHA256SUMS"] = hashlib.sha256(checksum_manifest(release)).hexdigest()
        require(len(published["assets"]) == len(expected), "Unexpected release assets.")
    for name, digest in expected.items():
        matches = [asset for asset in published["assets"] if asset.get("name") == name]
        url = f"{RELEASE_DOWNLOAD}/{release.tag}/{name}"
        require(
            len(matches) == 1
            and matches[0].get("state") == "uploaded"
            and matches[0].get("browser_download_url") == url
            and matches[0].get("digest") == f"sha256:{digest}",
            f"GitHub release asset identity did not match the expected {name}.",
        )
        if name != "SHA256SUMS":
            urls[name] = url
    return urls


def download_distributions(urls, directory):
    directory.mkdir()
    for name, url in urls.items():
        with (
            OPENER.open(url, timeout=30) as response,
            (directory / name).open("xb") as destination,
        ):
            require(response.status == 200, f"Could not download {name}.")
            shutil.copyfileobj(response, destination)


def verify_files(directory, release):
    expected = release.digests
    require(
        directory.is_dir() and not directory.is_symlink(),
        "Expected a distribution directory.",
    )
    require(
        {path.name for path in directory.iterdir()} == expected.keys(),
        "Unexpected distribution payload.",
    )
    for name, expected_hash in expected.items():
        path = directory / name
        require(
            path.is_file() and not path.is_symlink(),
            f"Expected a regular file for {name}.",
        )
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                digest.update(chunk)
        require(digest.hexdigest() == expected_hash, f"SHA-256 mismatch for {name}.")


def verify_metadata(path, release):
    stem = f"{PROJECT}-{release.version}"
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            members = [
                entry
                for entry in archive.infolist()
                if PurePosixPath(entry.filename).name == "METADATA"
            ]
            require(
                len(members) == 1
                and members[0].filename == f"{stem}.dist-info/METADATA"
                and stat.S_IFMT(members[0].external_attr >> 16) in (0, stat.S_IFREG),
                f"Expected a single canonical METADATA member in {path.name}.",
            )
            raw_metadata = archive.read(members[0])
    else:
        with tarfile.open(path, "r:gz") as archive:
            members = [
                entry
                for entry in archive.getmembers()
                if PurePosixPath(entry.name).name == "PKG-INFO"
            ]
            require(
                len(members) == 1
                and members[0].name == f"{stem}/PKG-INFO"
                and members[0].isfile(),
                f"Expected a single canonical PKG-INFO member in {path.name}.",
            )
            with archive.extractfile(members[0]) as metadata_file:
                raw_metadata = metadata_file.read()

    metadata = BytesHeaderParser().parsebytes(raw_metadata)
    require(
        not metadata.defects
        and metadata.get_all("Name") == [PROJECT]
        and metadata.get_all("Version") == [release.version],
        f"Expected exactly one Name and Version for {PROJECT} {release.version} in {path.name}.",
    )


def registry_files(release):
    data = get_json(release.registry_url, allow_missing=True)
    if data is None:
        return set()

    info, urls = data.get("info"), data.get("urls")
    require(
        isinstance(info, dict)
        and info.get("name") == PROJECT
        and info.get("version") == release.version,
        "PyPI returned metadata for a different project or version.",
    )
    require(
        isinstance(urls, list) and urls,
        "PyPI returned an empty or invalid version file list.",
    )
    expected, present = release.digests, set()
    for entry in urls:
        require(isinstance(entry, dict), "PyPI returned an invalid file entry.")
        name, digests = entry.get("filename"), entry.get("digests")
        require(
            isinstance(name, str)
            and name in expected
            and name not in present
            and entry.get("yanked") is False
            and isinstance(digests, dict)
            and digests.get("sha256") == expected[name],
            f"PyPI returned an unexpected, duplicate, yanked, or mismatched file {name!r}.",
        )
        present.add(name)
    return present


def pending_files(release, resume):
    present = registry_files(release)
    if resume:
        require(present, "Resume requires at least one matching file on PyPI.")
    else:
        require(
            not present,
            "Fresh publication requires PyPI version status 404. Use resume for an existing version.",
        )
    return release.digests.keys() - present


def confirm_registry(release, *, attempts=13, interval=10):
    expected = release.digests.keys()
    missing = expected
    for attempt in range(attempts):
        missing = expected - registry_files(release)
        if not missing:
            return
        if attempt + 1 < attempts:
            time.sleep(interval)
    raise VerificationError(
        f"PyPI is missing verified files after polling: {', '.join(sorted(missing))}"
    )


def summarize(message):
    print(message)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(f"{message}\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "stage", "confirm"))
    args = parser.parse_args()
    try:
        run_phase(args.phase)
    except (
        ValueError,
        OSError,
        KeyError,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as error:
        raise SystemExit(f"Release verification failed. {error}") from error


def run_phase(phase):
    release = Release(
        os.environ["RELEASE_VERSION"],
        os.environ["RELEASE_SOURCE_SHA"],
        os.environ["RELEASE_WHEEL_SHA256"],
        os.environ["RELEASE_SDIST_SHA256"],
    )
    if phase == "confirm":
        confirm_registry(release)
        summarize(
            f"PyPI reports both verified distributions for {PROJECT} {release.version}."
        )
        return

    resume = os.environ["RELEASE_RESUME"]
    require(resume in {"true", "false"}, "RELEASE_RESUME must be true or false.")
    verify_environment()
    verify_source(release)
    if os.environ.get("RELEASE_BUILD") == "true":
        require(current_main() == release.source_sha, "Main advanced before upload.")
        urls = verify_release_assets(release, manifest=True)
    else:
        urls = verify_release_assets(release)
    if phase == "prepare":
        download_distributions(urls, DIST)
    verify_files(DIST, release)
    missing = pending_files(release, resume == "true")
    if phase == "prepare":
        for name in release.digests:
            verify_metadata(DIST / name, release)
        summarize(
            f"Verified {release.tag} at {release.source_sha}.\n\n"
            + "\n".join(
                f"- {name} `{digest}`" for name, digest in release.digests.items()
            )
        )
        summarize("Files pending on PyPI: " + (", ".join(sorted(missing)) or "none"))
    else:
        if missing:
            UPLOAD.mkdir()
            for name in sorted(missing):
                (DIST / name).replace(UPLOAD / name)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write("upload_needed=true\n" if missing else "upload_needed=false\n")


if __name__ == "__main__":
    main()
