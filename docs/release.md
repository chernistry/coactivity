# Coactivity release procedure

`.github/workflows/publish-pypi.yml` handles GitHub Releases and production
PyPI for the base `coactivity` wheel and source distribution. The native
package has a separate build and stays outside this payload. Keep the
workflow filename, repository and protected `pypi` environment fixed for
Trusted Publishing. Only the repository owner can start or rerun the
publication jobs on `main`.

## Choose a release route

| Route | Inputs or merge | Effect |
| --- | --- | --- |
| Manual build check | Dispatch on `main` with `version` and the exact current `source_sha`. Leave both hashes blank and `publish` off. | Build once and retain the verified files for two days. No public write. |
| Manual fresh release | Use the same inputs and select `publish`. | Create or verify the GitHub release and request PyPI approval. |
| Reviewed release merge | Follow the opt-in procedure below. | Create or verify the GitHub release and request PyPI approval. |
| Existing GitHub release | Dispatch on `main` with the version, original tagged commit and both distribution SHA-256 values. | Verify and reuse those GitHub files. Select `publish` to request PyPI approval. |

Use canonical `X.Y.Z`, a full 40-character lowercase commit SHA, and
lowercase 64-character digests. A manual check and a later dispatch are
different runs. Use the release run's artifact ID and digests when reviewing
publication.

## Explicit automatic opt-in

Automatic release is off when `.github/release-version` is absent. Adding
this workflow alone does not request a release. To request one version:

1. Prepare a dedicated same-repository branch `release/vX.Y.Z` from current
   `main`. Advance `project.version` in `pyproject.toml`, update the package
   version, lockfile and release notes, and introduce or advance
   `.github/release-version` to the same bare `X.Y.Z` on one line. The prior
   intent, if present, must equal the prior project version.
2. Review the entire PR and confirm authorization to publish that exact
   version and source. The owner must merge it to `main` using a merge
   commit. Keep the branch current. The merged tree must equal its reviewed
   head. Squash, rebase, direct pushes, forks and mismatched branch names
   cannot activate the release path.
3. The owner merge authorizes creation of the public GitHub release after
   both main push checks pass. Review the resulting release, source SHA,
   checksums and pending files before approving the separate protected
   PyPI job.

Leave the intent file unchanged for ordinary work. Delete it to disable
automatic publication independently of manual dispatch. The deletion is
a no-op for release jobs. A version bump alone does not opt in. If a manual
bump leaves an outdated intent, remove that file before the next opted-in
version.

## Verification and recovery

The read-only job checks the exact `main` SHA and the latest successful
`push` runs of both `test.yml` and `native.yml` for that SHA. It waits up to
90 intervals of 30 seconds for pending or missing checks. A failed check
stops the run. Fresh builds use the checked-out commit and run Twine's
strict metadata check plus archive, name, version and digest validation.
Both downstream jobs fetch the same run artifact by ID and recalculate the
two hashes. Only the GitHub job has repository write permission.

The GitHub job rechecks source, CI and registry state, creates a release
at `vX.Y.Z` targeting the exact commit, and verifies the lightweight tag
and all three asset digests. The assets are the pure Python wheel, sdist
and `SHA256SUMS`. An existing matching release is reused. A conflict
stops publication. The workflow never replaces an asset or moves a tag.
A branch or tag can change between remote checks. Avoid concurrent
changes during release and inspect any failed readback before recovery.

Only the PyPI job has OIDC permission. The `pypi` environment must require
the owner as sole reviewer, allow only `main` and forbid admin bypass.
After approval the job rechecks the environment, source, both CI runs,
GitHub assets and local hashes. A fresh build requires the same main tip.
An explicitly pinned recovery also accepts a tagged ancestor of main.

* If GitHub succeeded but PyPI has no files, dispatch with the two GitHub
  hashes and `resume` off. This reuses the exact files without rebuilding.
* If PyPI has one or both verified files, provide the same hashes and
  select `resume`. The job stages only missing files and confirms both
  digests on PyPI. A mismatched, extra, duplicate or yanked file blocks
  recovery. An upload action failure alone cannot settle the final state.
  The registry readback determines success.
* If a draft, incomplete release, changed tag or unexpected asset remains,
  stop and reconcile it with the owner. A retry cannot repair conflicting
  public state. If the artifact expired, recover from a complete verified
  GitHub release using its original digests.

Run `python -m pytest -q tests/test_release*.py` and
`actionlint .github/workflows/publish-pypi.yml` from the checkout for
offline checks. Use Python 3.11 or newer to include project TOML validation.

## GitHub Packages

After a fresh GitHub and PyPI release, an isolated job with package write
access downloads the sealed wheel by artifact ID and verifies its SHA-256.
The Linux amd64 image uses a pinned Python base and wheel-only dependencies
with hashes exported from the release lockfile. Both smoke tests run
offline as a non-root user before registry login. The version tag is
published without a moving alias. Compare the registry digest
with the job summary. The image carries the repository, revision, version
and wheel digest as labels.

First publication defaults to private. Confirm repository linkage and set
the package public only with explicit owner approval. Check a pull without
credentials. If the job stops, inspect that exact tag before retrying.
The package check uses the GitHub Packages API. It requires an explicit
missing-package response or a complete listing for the linked package
with no matching tag. Auth errors and incomplete pages stop the run. Keep this
workflow the sole package writer. Registry inspection and push are separate
operations and cannot exclude a concurrent writer outside this workflow. A failed image job does
not invalidate verified Python files. Recovery of historical PyPI assets
does not publish containers.

### Retry only the image

Confirm the failed attempt and inspect the package first. For a missing
image, dispatch the workflow from main with the exact released version,
tagged source SHA and the two distribution digests. Select `publish`,
`resume` and `image_only`. This rechecks the release, source CI, PyPI
files and digests. Both Python publication jobs stay skipped. The image
uses the Dockerfile, lockfile and example at the tagged commit. The
current main workflow supplies the package guard. Verify the digest in
the summary and check public visibility separately.
