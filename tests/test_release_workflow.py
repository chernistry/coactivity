"""Offline tests of release gates. Never invoke gh or the network."""

import hashlib
from pathlib import Path
import re
import sys

import pytest

flow = pytest.importorskip("scripts.release", exc_type=ModuleNotFoundError)
from tests.test_release_verification import METADATA, write_archive  # noqa: E402

verify = flow.verify
PROJECT = "0.2.0"
SHA, OLD, HEAD = (letter * 40 for letter in "abc")
NEEDS_TOML = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="release uses runner tomllib"
)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected external call")

    for name in (
        "get_json",
        "verify_environment",
        "verify_ci",
        "current_main",
        "registry_files",
    ):
        monkeypatch.setattr(verify, name, unexpected)
    monkeypatch.setattr(flow.subprocess, "run", unexpected)
    monkeypatch.setattr(flow, "git", unexpected)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    for k, v in {
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_SHA": SHA,
        "RELEASE_BEFORE": OLD,
        "GITHUB_OUTPUT": str(tmp_path / "out"),
        "RELEASE_SOURCE_SHA": SHA,
        "RELEASE_VERSION": PROJECT,
        "RELEASE_RESUME": "false",
        "RELEASE_WHEEL_SHA256": "",
        "RELEASE_SDIST_SHA256": "",
        "RELEASE_BUILD": "true",
    }.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def merge(monkeypatch):
    git = {
        ("ls-tree", "--name-only", "HEAD", "--", flow.INTENT): flow.INTENT,
        ("ls-tree", "--name-only", "HEAD^1", "--", flow.INTENT): "",
        ("rev-list", "--parents", "-n", "1", "HEAD"): f"{SHA} {OLD} {HEAD}",
        ("rev-parse", "HEAD"): SHA,
        ("rev-parse", "HEAD^{tree}"): "same",
        ("rev-parse", "HEAD^2^{tree}"): "same",
        ("show", f"HEAD:{flow.INTENT}"): PROJECT,
        (
            "show",
            "HEAD:pyproject.toml",
        ): '[project]\nname="coactivity"\nversion="0.2.0"',
        (
            "show",
            "HEAD^1:pyproject.toml",
        ): '[project]\nname="coactivity"\nversion="0.1.0"',
    }
    repo = {"id": verify.REPOSITORY_ID}
    pr = {
        "number": 17,
        "merged": True,
        "merge_commit_sha": SHA,
        "merged_by": {"login": verify.OWNER},
        "base": {"repo": repo, "ref": "main"},
        "head": {"repo": repo, "ref": "release/v0.2.0", "sha": HEAD},
    }

    def get(url, *, expect_list=False):
        if expect_list:
            assert url == verify.REPOSITORY_API + f"/commits/{SHA}/pulls?per_page=100"
            return [{"number": 17, "merge_commit_sha": SHA}]
        assert url == verify.REPOSITORY_API + "/pulls/17"
        return pr

    monkeypatch.setattr(flow, "git", lambda *args: git[args])
    monkeypatch.setattr(verify, "get_json", get)
    return git, pr


@NEEDS_TOML
@pytest.mark.parametrize("mode", ["new", "advance", "manual"])
def test_fresh_plan_requires_current_main_and_ci(monkeypatch, merge, mode):
    git, _ = merge
    if mode == "advance":
        git["ls-tree", "--name-only", "HEAD^1", "--", flow.INTENT] = flow.INTENT
        git["show", f"HEAD^1:{flow.INTENT}"] = "0.1.0"
    elif mode == "manual":
        monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
        git["ls-tree", "--name-only", "HEAD", "--", flow.INTENT] = ""
    calls = []
    monkeypatch.setattr(verify, "current_main", lambda: SHA)
    monkeypatch.setattr(
        verify, "verify_ci", lambda sha, attempts: calls.append((sha, attempts))
    )
    monkeypatch.setattr(
        verify, "verify_environment", lambda: calls.append("environment")
    )
    flow.plan()
    assert calls == [(SHA, 91), "environment"]
    assert (
        Path("out").read_text() == f"build=true\nversion={PROJECT}\nsource_sha={SHA}\n"
    )


def test_missing_marker_disables_auto_without_affecting_dispatch(merge):
    git, _ = merge
    git["ls-tree", "--name-only", "HEAD", "--", flow.INTENT] = ""
    flow.plan()
    assert not Path("out").exists()


@NEEDS_TOML
@pytest.mark.parametrize(
    "problem",
    [
        "direct",
        "squash",
        "wrong-first-parent",
        "wrong-tree",
        "unchanged-version",
        "wrong-marker",
        "unchanged-marker",
        "downgrade",
        "fork",
        "wrong-target",
        "wrong-head",
        "unmerged",
        "different-merge",
        "wrong-branch",
        "not-owner",
        "stale",
        "new-main",
        "moved-main",
    ],
)
def test_auto_refuses_unapproved_merges(monkeypatch, merge, problem):
    git, pr = merge
    if problem == "direct":
        git["rev-list", "--parents", "-n", "1", "HEAD"] = SHA
    elif problem == "squash":
        git["rev-list", "--parents", "-n", "1", "HEAD"] = f"{SHA} {OLD}"
    elif problem == "wrong-first-parent":
        monkeypatch.setenv("RELEASE_BEFORE", "0" * 40)
    elif problem == "wrong-tree":
        git["rev-parse", "HEAD^2^{tree}"] = "changed"
    elif problem == "unchanged-version":
        git["show", "HEAD^1:pyproject.toml"] = git["show", "HEAD:pyproject.toml"]
    elif problem == "wrong-marker":
        git["show", f"HEAD:{flow.INTENT}"] = "0.4.0"
    elif problem == "unchanged-marker":
        git["ls-tree", "--name-only", "HEAD^1", "--", flow.INTENT] = flow.INTENT
        git["show", f"HEAD^1:{flow.INTENT}"] = PROJECT
    elif problem == "downgrade":
        git["show", "HEAD^1:pyproject.toml"] = (
            '[project]\nname="coactivity"\nversion="0.20.0"'
        )
    elif problem == "fork":
        pr["head"]["repo"] = {"id": 0}
    elif problem == "wrong-target":
        pr["base"]["ref"] = "dev"
    elif problem == "wrong-head":
        pr["head"]["sha"] = OLD
    elif problem == "unmerged":
        pr["merged"] = False
    elif problem == "different-merge":
        pr["merge_commit_sha"] = HEAD
    elif problem == "wrong-branch":
        pr["head"]["ref"] = "release/v0.2.1"
    elif problem == "not-owner":
        pr["merged_by"]["login"] = "contributor"
    elif problem == "stale":
        monkeypatch.setenv("GITHUB_SHA", OLD)
    elif problem == "new-main":
        monkeypatch.setattr(verify, "current_main", lambda: HEAD)
    else:
        current = iter((SHA, HEAD))
        monkeypatch.setattr(verify, "current_main", lambda: next(current))
        monkeypatch.setattr(verify, "verify_ci", lambda *args, **kwargs: None)
    with pytest.raises(verify.VerificationError):
        flow.plan()
    assert not Path("out").exists()


@pytest.mark.parametrize("problem", ["source", "partial", "resume"])
def test_manual_rejects_wrong_build_or_incomplete_recovery(monkeypatch, merge, problem):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    if problem == "source":
        monkeypatch.setenv("RELEASE_SOURCE_SHA", OLD)
    elif problem == "partial":
        monkeypatch.setenv("RELEASE_SDIST_SHA256", "d" * 64)
    else:
        monkeypatch.setenv("RELEASE_RESUME", "true")
    with pytest.raises(verify.VerificationError):
        flow.plan()
    assert not Path("out").exists()


@pytest.fixture
def sealed(monkeypatch):
    verify.DIST.mkdir()
    digests = []
    for suffix, member in (
        ("-py3-none-any.whl", ".dist-info/METADATA"),
        (".tar.gz", "/PKG-INFO"),
    ):
        path = verify.DIST / f"coactivity-{PROJECT}{suffix}"
        write_archive(path, [(f"coactivity-{PROJECT}{member}", METADATA)])
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(verify, "registry_files", lambda _: set())
    flow.sealed_release()
    assert (
        Path("out").read_text()
        == f"wheel_sha256={digests[0]}\nsdist_sha256={digests[1]}\n"
    )
    Path("out").unlink()
    monkeypatch.setenv("RELEASE_WHEEL_SHA256", digests[0])
    monkeypatch.setenv("RELEASE_SDIST_SHA256", digests[1])
    return verify.Release(PROJECT, SHA, *digests)


def test_existing_release_recovery_bypasses_build_only_after_verification(
    monkeypatch, sealed
):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("RELEASE_RESUME", "true")
    monkeypatch.setenv("RELEASE_BUILD", "false")
    phases = []
    monkeypatch.setattr(verify, "run_phase", phases.append)
    flow.plan()
    assert phases == ["prepare"]
    assert Path("out").read_text().startswith("build=false\n")
    flow.sealed_release()
    monkeypatch.setenv("RELEASE_SDIST_SHA256", "0" * 64)
    with pytest.raises(verify.VerificationError, match="changed"):
        flow.sealed_release()


@pytest.fixture
def publication(monkeypatch, sealed):
    monkeypatch.setattr(flow, "check_checkout", lambda *args: None)
    monkeypatch.setattr(verify, "verify_environment", lambda: None)
    monkeypatch.setattr(verify, "current_main", lambda: SHA)
    monkeypatch.setattr(verify, "verify_ci", lambda _: None)
    records = {}
    tag_path = f"/git/ref/tags/{sealed.tag}"
    release_path = f"/releases/tags/{sealed.tag}"
    checksums = verify.checksum_manifest(sealed)
    digests = dict(sealed.digests, SHA256SUMS=hashlib.sha256(checksums).hexdigest())

    def get(url, *, allow_missing=False):
        path = url.removeprefix(verify.REPOSITORY_API)
        if allow_missing:
            return records.get(path)
        return records[path]

    monkeypatch.setattr(verify, "get_json", get)
    calls = []

    def publish(cmd, *, check):
        assert check and cmd[:4] == ["gh", "release", "create", sealed.tag]
        assert cmd[cmd.index("--target") + 1] == SHA and "--clobber" not in cmd
        assert cmd[-3:] == [
            *(str(verify.DIST / name) for name in sealed.digests),
            "SHA256SUMS",
        ]
        assert Path("SHA256SUMS").read_bytes() == checksums
        calls.append(cmd)
        records[tag_path] = {
            "ref": f"refs/tags/{sealed.tag}",
            "object": {"type": "commit", "sha": SHA},
        }
        records[release_path] = {
            "tag_name": sealed.tag,
            "draft": False,
            "prerelease": False,
            "assets": [
                {
                    "name": name,
                    "state": "uploaded",
                    "digest": f"sha256:{digest}",
                    "browser_download_url": f"{verify.RELEASE_DOWNLOAD}/{sealed.tag}/{name}",
                }
                for name, digest in digests.items()
            ],
        }

    monkeypatch.setattr(flow.subprocess, "run", publish)
    return records, calls, tag_path, release_path


def test_create_once_then_revalidate_same_artifact_for_pypi(publication, sealed):
    _, calls, _, _ = publication
    flow.publish_github()
    flow.publish_github()
    assert len(calls) == 1
    verify.run_phase("stage")
    assert Path("out").read_text() == "upload_needed=true\n"
    verify.verify_files(verify.UPLOAD, sealed)


@pytest.mark.parametrize(
    "problem", ["moved-main", "stale-tag", "changed-bytes", "existing-pypi"]
)
def test_fail_before_create(monkeypatch, publication, sealed, problem):
    records, calls, tag, _ = publication
    if problem == "moved-main":
        monkeypatch.setattr(verify, "current_main", lambda: HEAD)
    elif problem == "stale-tag":
        records[tag] = {
            "ref": f"refs/tags/{sealed.tag}",
            "object": {"type": "commit", "sha": OLD},
        }
    elif problem == "changed-bytes":
        (verify.DIST / next(iter(sealed.digests))).write_bytes(b"tampered")
    else:
        monkeypatch.setattr(verify, "registry_files", lambda _: set(sealed.digests))
    with pytest.raises(verify.VerificationError):
        flow.publish_github()
    assert not calls


@pytest.mark.parametrize("problem", ["manifest", "digest", "extra", "draft", "missing"])
@pytest.mark.parametrize("build", ["true", "false"])
def test_existing_conflict_never_overwrites_or_stages(
    publication, problem, build, monkeypatch
):
    monkeypatch.setenv("RELEASE_BUILD", build)
    records, calls, _, release = publication
    flow.publish_github()
    data = records[release]
    if problem == "draft":
        data["draft"] = True
    elif problem == "missing":
        data["assets"].pop()
    elif problem == "extra":
        data["assets"].append({})
    else:
        data["assets"][-1 if problem == "manifest" else 0]["digest"] = (
            "sha256:" + "0" * 64
        )
    with pytest.raises(verify.VerificationError):
        flow.publish_github()
    with pytest.raises(verify.VerificationError):
        verify.run_phase("stage")
    if build == "false":
        with pytest.raises(verify.VerificationError):
            verify.run_phase("prepare")
    assert len(calls) == 1 and not verify.UPLOAD.exists()


def test_workflow_keeps_permissions_and_artifact_id_separate():
    path = Path(__file__).resolve().parents[1] / ".github/workflows/publish-pypi.yml"
    if not path.exists():
        pytest.skip("The source distribution omits GitHub workflows")
    text = path.read_text()
    assert "paths: [.github/release-version]" in text
    assert "workflow_dispatch:" in text and "pull_request" not in text
    assert (
        "github.actor == 'chernistry'" in text
        and "github.triggering_actor == 'chernistry'" in text
    )
    assert (
        "github.repository_id == '1495185620'" in text
        and "github.ref == 'refs/heads/main'" in text
    )
    assert "cancel-in-progress: false" in text
    assert text.count("uv build --no-sources") == 1
    assert text.count("artifact-ids: ${{ needs.prepare.outputs.artifact_id }}") == 3
    for action in re.findall(r"uses: (\S+)", text):
        assert re.fullmatch(r"[^@]+@[a-f0-9]{40}", action)
    prepare, others = text.split("\n  github_release:\n")
    github, pypi = others.split("\n  publish:\n")
    pypi, image = pypi.split("\n  container:\n")
    assert "packages: write" in image and "id-token:" not in image and "contents: write" not in image
    assert "packages: write" not in prepare + github + pypi
    assert "needs.publish.result == 'success'" in image
    assert "needs.github_release.result == 'success'" in image
    assert "needs.prepare.outputs.build == 'true'" in image
    assert "digest-mismatch: error" in image and "WHEEL_SHA256" in image
    assert image.index("docker run") < image.index("docker login") < image.index("docker push")
    for job in (prepare, github, pypi, image):
        assert "github.triggering_actor == 'chernistry'" in job
    assert "write" not in prepare
    assert "contents: write" in github and "id-token:" not in github
    assert "id-token: write" in pypi and "contents: write" not in pypi
    assert "name: pypi" in pypi and "skip-existing: false" in pypi
    assert "needs.github_release.result == 'success'" in pypi
    assert "needs.github_release.result == 'skipped'" in pypi


def test_only_docker_missing_exact_tag_permits_first_push():
    from scripts.require_absent_image import confirmed_missing
    image = "ghcr.io/chernistry/coactivity:0.4.0"
    missing = f"no such manifest: {image}".encode()
    assert confirmed_missing(image, missing + b"\n")
    assert confirmed_missing(image, missing)
    for diagnostic in (
        b"", b"404 page not found", b"denied", b"manifest unknown",
        b"unexpected end of file", b"timeout\n" + missing, missing + b"\nunauthorized",
        missing + b"0", missing + b"\n\n", missing.replace(b"0.4.0", b"0.3.0")
    ):
        assert not confirmed_missing(image, diagnostic)
    assert not confirmed_missing(image + "0", missing)
