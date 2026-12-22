import hashlib
import io
import json
import tarfile
import zipfile
from dataclasses import replace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest


# The release workflow and its verifier live in the repository source checkout.
verify = pytest.importorskip("scripts.verify_release", exc_type=ModuleNotFoundError)


@pytest.fixture
def release():
    return verify.Release("0.2.0", "a" * 40, "b" * 64, "c" * 64)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", "00.2.0"),
        ("version", "0.2.0rc1"),
        ("version", "0.2.0\n"),
        ("source_sha", "A" * 40),
        ("source_sha", "a" * 39),
        ("wheel_sha256", "g" * 64),
        ("sdist_sha256", "c" * 63),
    ],
)
def test_dispatch_identity_requires_canonical_inputs(release, field, value):
    with pytest.raises(verify.VerificationError):
        replace(release, **{field: value})


def write_archive(path, members):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path, "w") as archive:
            for name, content in members:
                archive.writestr(name, content)
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name, content in members:
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                archive.addfile(entry, io.BytesIO(content))


@pytest.fixture(
    params=[("py3-none-any.whl", ".dist-info/METADATA"), ("tar.gz", "/PKG-INFO")]
)
def metadata_archive(request, tmp_path, release):
    filename, member = request.param
    path = tmp_path / next(name for name in release.digests if name.endswith(filename))
    expected_member = f"coactivity-{release.version}{member}"
    return path, expected_member


METADATA = b"Metadata-Version: 2.4\nName: coactivity\nVersion: 0.2.0\n\nDescription.\n"


def test_accepts_canonical_metadata(metadata_archive, release):
    path, entry = metadata_archive
    write_archive(path, [(entry, METADATA)])
    verify.verify_metadata(path, release)


@pytest.mark.parametrize(
    "content",
    [
        METADATA.replace(b"Name: coactivity", b"Name: other-project"),
        METADATA.replace(b"0.2.0", b"0.2.1"),
        METADATA.replace(b"Name: coactivity", b"Name: coactivity\nname: coactivity"),
        METADATA.replace(b"Version: 0.2.0", b"Version: 0.2.0\nVersion: 0.2.0"),
        METADATA.replace(b"Version: 0.2.0\n", b""),
    ],
    ids=[
        "wrong-name",
        "wrong-version",
        "duplicate-name",
        "duplicate-version",
        "missing-version",
    ],
)
def test_rejects_bad_archive_identity(metadata_archive, release, content):
    path, entry = metadata_archive
    write_archive(path, [(entry, content)])
    with pytest.raises(verify.VerificationError, match="exactly one Name and Version"):
        verify.verify_metadata(path, release)


def test_rejects_metadata_at_an_alternate_path(metadata_archive, release):
    path, entry = metadata_archive
    write_archive(path, [(f"nested/{entry}", METADATA)])
    with pytest.raises(verify.VerificationError, match="single canonical"):
        verify.verify_metadata(path, release)


def test_rejects_multiple_metadata_members(metadata_archive, release):
    path, entry = metadata_archive
    write_archive(path, [(entry, METADATA), (f"nested/{entry}", METADATA)])
    with pytest.raises(verify.VerificationError, match="single canonical"):
        verify.verify_metadata(path, release)


def test_rejects_distribution_bytes_that_disagree_with_dispatch(tmp_path, release):
    for name in release.digests:
        (tmp_path / name).write_bytes(b"unexpected bytes")
    with pytest.raises(verify.VerificationError, match="SHA-256 mismatch"):
        verify.verify_files(tmp_path, release)


class JSONResponse(io.BytesIO):
    status = 200

    def __init__(self, url, content):
        super().__init__(content)
        self.url = url

    def geturl(self):
        return self.url


def mock_registry(monkeypatch, release, *responses):
    responses = iter(responses)

    def open_registry(request, *, timeout):
        url = request.full_url
        assert url == release.registry_url
        response = next(responses)
        if isinstance(response, int):
            raise HTTPError(url, response, "", {}, io.BytesIO())
        content = (
            response if isinstance(response, bytes) else json.dumps(response).encode()
        )
        return JSONResponse(url, content)

    monkeypatch.setattr(verify.OPENER, "open", open_registry)


def registry_payload(release, *filenames):
    return {
        "info": {"name": "coactivity", "version": release.version},
        "urls": [
            {
                "filename": name,
                "digests": {"sha256": release.digests[name]},
                "yanked": False,
            }
            for name in filenames
        ],
    }


def test_fresh_requires_a_version_404(monkeypatch, release):
    mock_registry(
        monkeypatch, release, 404, registry_payload(release, *release.digests)
    )
    assert verify.pending_files(release, resume=False) == release.digests.keys()
    with pytest.raises(verify.VerificationError, match="status 404"):
        verify.pending_files(release, resume=False)


def test_resume_requires_a_nonempty_existing_subset(monkeypatch, release):
    first, second = release.digests
    mock_registry(
        monkeypatch,
        release,
        404,
        registry_payload(release, first),
        registry_payload(release, second),
        registry_payload(release, first, second),
    )
    with pytest.raises(verify.VerificationError, match="at least one matching file"):
        verify.pending_files(release, resume=True)
    assert verify.pending_files(release, resume=True) == {second}
    assert verify.pending_files(release, resume=True) == {first}
    assert verify.pending_files(release, resume=True) == set()


@pytest.mark.parametrize("status", [403, 429, 500, 503])
def test_upstream_http_errors_are_not_absence(monkeypatch, release, status):
    mock_registry(monkeypatch, release, status)
    with pytest.raises(verify.VerificationError, match=f"HTTP {status}"):
        verify.pending_files(release, resume=False)


@pytest.mark.parametrize("payload", [None, b'{"info": {}, "info": {}}'])
def test_ambiguous_200_is_not_absence(monkeypatch, release, payload):
    mock_registry(monkeypatch, release, payload)
    with pytest.raises(
        verify.VerificationError, match="JSON object|duplicate object keys"
    ):
        verify.pending_files(release, resume=False)


@pytest.mark.parametrize(
    "problem",
    ["empty", "duplicate", "unexpected", "yanked", "mismatch", "wrong-version"],
)
def test_resume_rejects_conflicting_registry_files(monkeypatch, release, problem):
    first, second = release.digests
    payload = registry_payload(release, first, second)
    if problem == "empty":
        payload["urls"] = []
    elif problem == "duplicate":
        payload["urls"].append(payload["urls"][0])
    elif problem == "unexpected":
        payload["urls"].append(dict(payload["urls"][0], filename="unexpected.whl"))
    elif problem == "yanked":
        payload["urls"][0]["yanked"] = True
    elif problem == "mismatch":
        payload["urls"][0]["digests"]["sha256"] = "0" * 64
    else:
        payload["info"]["version"] = "0.2.1"
    mock_registry(monkeypatch, release, payload)
    with pytest.raises(verify.VerificationError):
        verify.pending_files(release, resume=True)


def test_readback_polls_until_the_exact_pair_is_visible(monkeypatch, release):
    first, second = release.digests
    mock_registry(
        monkeypatch,
        release,
        404,
        registry_payload(release, second),
        registry_payload(release, first, second),
    )
    waits = []
    monkeypatch.setattr(verify.time, "sleep", waits.append)
    verify.confirm_registry(release, attempts=3, interval=10)
    assert waits == [10, 10]


def test_readback_rejects_incomplete_confirmation(monkeypatch, release):
    first, second = release.digests
    partial = registry_payload(release, first)
    mock_registry(monkeypatch, release, partial, partial)
    monkeypatch.setattr(verify.time, "sleep", lambda _: None)
    with pytest.raises(verify.VerificationError, match=second):
        verify.confirm_registry(release, attempts=2)


@pytest.fixture
def github_source(monkeypatch, release):
    main_sha = "d" * 40
    success = {
        "run_number": 7,
        "run_attempt": 1,
        "path": ".github/workflows/test.yml",
        "head_branch": "main",
        "event": "push",
        "head_sha": release.source_sha,
        "status": "completed",
        "conclusion": "success",
        "repository": {"id": verify.REPOSITORY_ID},
        "head_repository": {"id": verify.REPOSITORY_ID},
    }
    records = {
        f"/git/ref/tags/{release.tag}": {
            "ref": f"refs/tags/{release.tag}",
            "object": {"type": "commit", "sha": release.source_sha},
        },
        "/git/ref/heads/main": {
            "ref": "refs/heads/main",
            "object": {"type": "commit", "sha": main_sha},
        },
        f"/compare/{release.source_sha}...{main_sha}": {
            "status": "ahead",
            "merge_base_commit": {"sha": release.source_sha},
        },
        "/actions/workflows/test.yml/runs": {
            "total_count": 1,
            "workflow_runs": [success],
        },
        "/actions/workflows/native.yml/runs": {
            "total_count": 1,
            "workflow_runs": [dict(success, path=".github/workflows/native.yml")],
        },
    }
    visited = []

    def get_json(url):
        assert url.startswith(verify.REPOSITORY_API)
        parsed = urlsplit(url.removeprefix(verify.REPOSITORY_API))
        if parsed.path.endswith("/runs"):
            assert parse_qs(parsed.query) == {
                "branch": ["main"],
                "event": ["push"],
                "head_sha": [release.source_sha],
                "per_page": ["100"],
            }
        visited.append(parsed.path)
        return records[parsed.path]

    monkeypatch.setattr(verify, "get_json", get_json)
    return records, success, visited


def test_release_source_accepts_advanced_main_with_exact_push_ci(
    release, github_source
):
    _, _, visited = github_source
    verify.verify_source(release)
    assert f"/compare/{release.source_sha}...{'d' * 40}" in visited


def test_release_source_rejects_annotated_tag(release, github_source):
    records, _, _ = github_source
    records[f"/git/ref/tags/{release.tag}"]["object"]["type"] = "tag"
    with pytest.raises(verify.VerificationError, match="lightweight tag"):
        verify.verify_source(release)


def test_release_source_rejects_diverged_main(release, github_source):
    records, _, _ = github_source
    records[f"/compare/{release.source_sha}...{'d' * 40}"]["status"] = "diverged"
    with pytest.raises(verify.VerificationError, match="ancestor of main"):
        verify.verify_source(release)


def test_release_source_requires_latest_ci_success(release, github_source):
    records, success, _ = github_source
    pending = dict(success, run_number=8, status="in_progress", conclusion=None)
    records["/actions/workflows/test.yml/runs"] = {
        "total_count": 2,
        "workflow_runs": [success, pending],
    }
    with pytest.raises(verify.VerificationError, match="latest Tests run"):
        verify.verify_source(release)


@pytest.mark.parametrize(
    ("key", "value"),
    [("head_sha", "0" * 40), ("event", "pull_request"), ("head_branch", "dev")],
)
def test_release_source_rejects_unrelated_success(release, github_source, key, value):
    _, success, _ = github_source
    success[key] = value
    with pytest.raises(verify.VerificationError, match="latest Tests run"):
        verify.verify_source(release)


@pytest.mark.parametrize("count_on_pypi", [1, 2])
def test_stage_moves_only_missing_files(monkeypatch, tmp_path, count_on_pypi):
    wheel, sdist = b"wheel bytes", b"sdist bytes"
    release = verify.Release(
        "0.2.0",
        "a" * 40,
        hashlib.sha256(wheel).hexdigest(),
        hashlib.sha256(sdist).hexdigest(),
    )
    filenames = list(release.digests)
    for key, value in {
        "RELEASE_VERSION": release.version,
        "RELEASE_SOURCE_SHA": release.source_sha,
        "RELEASE_WHEEL_SHA256": release.wheel_sha256,
        "RELEASE_SDIST_SHA256": release.sdist_sha256,
        "RELEASE_RESUME": "true",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(verify, "verify_environment", lambda: None)
    monkeypatch.setattr(verify, "verify_source", lambda _: None)
    monkeypatch.setattr(verify, "verify_release_assets", lambda _: {})
    mock_registry(
        monkeypatch, release, registry_payload(release, *filenames[:count_on_pypi])
    )
    verify.DIST.mkdir()
    for name, contents in zip(filenames, [wheel, sdist]):
        (verify.DIST / name).write_bytes(contents)
    verify.run_phase("stage")
    missing = filenames[count_on_pypi:]
    assert (
        tmp_path / "output"
    ).read_text() == f"upload_needed={str(bool(missing)).lower()}\n"
    if missing:
        assert [path.name for path in verify.UPLOAD.iterdir()] == missing
        assert (verify.UPLOAD / missing[0]).read_bytes() == sdist
    else:
        assert not verify.UPLOAD.exists()


@pytest.mark.parametrize(
    "problem",
    ["missing", "truncated", "failed", "fork", "unrelated", "ambiguous", "stale"],
)
def test_both_ci_workflows_are_required(release, github_source, problem):
    records, _, _ = github_source
    result = records["/actions/workflows/native.yml/runs"]
    run = result["workflow_runs"][0]
    if problem == "missing":
        result.update(total_count=0, workflow_runs=[])
    elif problem == "truncated":
        result["total_count"] = 2
    elif problem == "failed":
        run["conclusion"] = "failure"
    elif problem == "fork":
        run["head_repository"] = {"id": 0}
    elif problem == "unrelated":
        run["path"] = ".github/workflows/test.yml"
    else:
        other = dict(
            run, run_attempt=2 if problem == "stale" else 1, conclusion="cancelled"
        )
        result.update(total_count=2, workflow_runs=[run, other])
    with pytest.raises(verify.VerificationError, match="Native tests"):
        verify.verify_source(release)


def test_waits_for_both_checks_then_rechecks_latest(
    monkeypatch, release, github_source
):
    records, _, visited = github_source
    result = records["/actions/workflows/native.yml/runs"]
    success = result["workflow_runs"][0]
    result.update(total_count=0, workflow_runs=[])
    sleeps = []

    def wake(interval):
        sleeps.append(interval)
        if len(sleeps) == 1:
            result.update(
                total_count=1,
                workflow_runs=[dict(success, status="queued", conclusion=None)],
            )
        else:
            result.update(total_count=1, workflow_runs=[success])

    monkeypatch.setattr(verify.time, "sleep", wake)
    verify.verify_ci(release.source_sha, attempts=3)
    assert sleeps == [30, 30]
    assert visited.count("/actions/workflows/test.yml/runs") == 3
    assert visited.count("/actions/workflows/native.yml/runs") == 3


def test_token_is_scoped_to_github_without_redirects(monkeypatch, release):
    monkeypatch.setenv("GH_TOKEN", "synthetic")

    class Auth:
        def open(self, request, *, timeout):
            assert request.get_header("Authorization") == "Bearer synthetic"
            return JSONResponse(request.full_url, b"[]")

    monkeypatch.setattr(verify, "build_opener", lambda handler: Auth())
    assert (
        verify.get_json(verify.REPOSITORY_API + "/commits/x/pulls", expect_list=True)
        == []
    )
    with pytest.raises(verify.VerificationError, match="redirect"):
        verify.NoRedirects().redirect_request()

    def public(request, *, timeout):
        assert request.get_header("Authorization") is None
        return JSONResponse(request.full_url, b"{}")

    monkeypatch.setattr(verify.OPENER, "open", public)
    assert verify.get_json(release.registry_url) == {}
    assert verify.get_json(verify.REPOSITORY_API + "/environments/pypi") == {}
