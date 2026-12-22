"""Plan, seal and publish the GitHub half of a Coactivity release."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from . import verify_release as verify
else:
    # The workflow runs with python -I, without the checkout on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import verify_release as verify


require = verify.require
INTENT = ".github/release-version"


def output(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).removesuffix("\n")


def version_at(ref):
    import tomllib  # The Ubuntu release runner uses Python 3.11 or newer.

    project = tomllib.loads(git("show", f"{ref}:pyproject.toml"))["project"]
    version = project["version"]
    require(
        project["name"] == verify.PROJECT and re.fullmatch(verify.VERSION, version),
        "Expected the canonical Coactivity project and version.",
    )
    return version


def intent_at(ref):
    if not git("ls-tree", "--name-only", ref, "--", INTENT):
        return None
    value = git("show", f"{ref}:{INTENT}")
    require(re.fullmatch(verify.VERSION, value), "Expected an X.Y.Z release intent.")
    return value


def verify_pull_request(sha, head, version):
    api = verify.REPOSITORY_API
    pulls = verify.get_json(f"{api}/commits/{sha}/pulls?per_page=100", expect_list=True)
    merged = [p for p in pulls if p.get("merge_commit_sha") == sha]
    require(
        len(pulls) < 100 and len(merged) == 1 and type(merged[0]["number"]) is int,
        "Expected exactly one associated release merge.",
    )
    number = merged[0]["number"]
    pr = verify.get_json(f"{api}/pulls/{number}")
    require(
        pr.get("number") == number
        and pr.get("merged") is True
        and pr.get("merge_commit_sha") == sha
        and pr["merged_by"].get("login") == verify.OWNER
        and pr["base"]["repo"].get("id") == verify.REPOSITORY_ID
        and pr["head"]["repo"].get("id") == verify.REPOSITORY_ID
        and pr["base"].get("ref") == "main"
        and pr["head"].get("ref") == f"release/v{version}"
        and pr["head"].get("sha") == head,
        "Expected the owner to merge the approved same-repository release branch.",
    )


def auto_version(sha):
    version = intent_at("HEAD")
    if version is None:
        return None
    parents = git("rev-list", "--parents", "-n", "1", "HEAD").split()
    require(
        len(parents) == 3
        and parents[:2] == [sha, os.environ["RELEASE_BEFORE"]]
        and git("rev-parse", "HEAD^{tree}") == git("rev-parse", "HEAD^2^{tree}"),
        "Expected one main merge with the exact reviewed release tree.",
    )
    old = version_at("HEAD^1")
    require(
        intent_at("HEAD^1") in (None, old)
        and version == version_at("HEAD")
        and tuple(map(int, old.split("."))) < tuple(map(int, version.split("."))),
        "The release intent and project version must advance together.",
    )
    verify_pull_request(sha, parents[2], version)
    return version


def check_checkout(sha, version):
    require(
        git("rev-parse", "HEAD") == os.environ["GITHUB_SHA"] == sha
        and version_at("HEAD") == version,
        "The checkout must match the workflow SHA and requested version.",
    )
    if os.environ["GITHUB_EVENT_NAME"] == "push":
        require(auto_version(sha) == version, "Missing release intent.")


def plan():
    env = os.environ
    if env["GITHUB_EVENT_NAME"] == "push":
        sha = env["GITHUB_SHA"]
        version = auto_version(sha)
        if version is None:
            verify.summarize("Automatic release intent removed. No publication.")
            return
    else:
        require(env["GITHUB_EVENT_NAME"] == "workflow_dispatch", "Unexpected event.")
        sha, version = env["RELEASE_SOURCE_SHA"], env["RELEASE_VERSION"]
        if env["RELEASE_WHEEL_SHA256"] or env["RELEASE_SDIST_SHA256"]:
            # Existing dispatch contract. Both digests are required and checked
            # by the verifier before any inputs become job outputs.
            verify.run_phase("prepare")
            output(build="false", version=version, source_sha=sha)
            return
        require(env["RELEASE_RESUME"] == "false", "Resume requires both digests.")
        check_checkout(sha, version)

    require(verify.current_main() == sha, "Release source is no longer main.")
    verify.verify_ci(sha, attempts=91)
    require(verify.current_main() == sha, "Main advanced during the CI wait.")
    verify.verify_environment()
    output(build="true", version=version, source_sha=sha)


def sealed_release():
    env = os.environ
    version = env["RELEASE_VERSION"]
    require(re.fullmatch(verify.VERSION, version), "Expected an X.Y.Z version.")
    stem = f"{verify.PROJECT}-{version}"
    wheel, sdist = f"{stem}-py3-none-any.whl", f"{stem}.tar.gz"
    digests = []
    for name in (wheel, sdist):
        path = verify.DIST / name
        require(
            path.is_file() and not path.is_symlink(), "Missing regular distribution."
        )
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
    release = verify.Release(version, env["RELEASE_SOURCE_SHA"], *digests)
    verify.verify_files(verify.DIST, release)
    for name in release.digests:
        verify.verify_metadata(verify.DIST / name, release)
    if env["RELEASE_BUILD"] == "true":
        verify.pending_files(release, resume=False)
    else:
        require(
            digests == [env["RELEASE_WHEEL_SHA256"], env["RELEASE_SDIST_SHA256"]],
            "Recovered distributions changed during verification.",
        )
    verify.summarize(
        f"Sealed {release.tag} at {release.source_sha}.\n\n"
        + "\n".join(f"- {name} `{digest}`" for name, digest in release.digests.items())
    )
    output(wheel_sha256=digests[0], sdist_sha256=digests[1])


def publish_github():
    env = os.environ
    release = verify.Release(
        env["RELEASE_VERSION"],
        env["RELEASE_SOURCE_SHA"],
        env["RELEASE_WHEEL_SHA256"],
        env["RELEASE_SDIST_SHA256"],
    )
    check_checkout(release.source_sha, release.version)
    verify.verify_files(verify.DIST, release)
    verify.verify_environment()
    verify.verify_ci(release.source_sha)
    verify.pending_files(release, resume=False)
    api = verify.REPOSITORY_API
    existing = verify.get_json(f"{api}/releases/tags/{release.tag}", allow_missing=True)
    if existing is None:
        tag = verify.get_json(f"{api}/git/ref/tags/{release.tag}", allow_missing=True)
        if tag is not None:
            verify.verify_tag(release)
        with Path("SHA256SUMS").open("xb") as stream:
            stream.write(verify.checksum_manifest(release))
        require(
            verify.current_main() == release.source_sha,
            "Main advanced before publication.",
        )
        # Create only. Never delete, edit or replace an existing asset or tag.
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                release.tag,
                "--repo",
                f"{verify.OWNER}/{verify.PROJECT}",
                "--target",
                release.source_sha,
                "--title",
                release.tag,
                "--generate-notes",
                *(str(verify.DIST / name) for name in release.digests),
                "SHA256SUMS",
            ],
            check=True,
        )
    verify.verify_source(release)
    verify.verify_release_assets(release, manifest=True)
    verify.summarize(f"Verified all three GitHub assets for {release.tag}.")


if __name__ == "__main__":
    phases = {"plan": plan, "seal": sealed_release, "github": publish_github}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=phases)
    phases[parser.parse_args().phase]()
