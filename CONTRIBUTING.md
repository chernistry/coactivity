# Contributing to Coactivity

A useful report starts with a small timeline that someone else can reproduce. Use invented events and labels; keep real account names, private schedules and personal identifiers out of issues and pull requests.

## Choose a change

Check existing issues and pull requests before starting. If someone is already working on the same behavior, agree on a separate part. A documentation correction, a small synthetic regression case or a clearer explanation of a limit is useful on its own.

Describe the expected result and what you observed. Include the Coactivity version, Python version, platform, parameters and how missing observations are represented. A recurring pattern is not evidence of cause or intent. Research claims need their assumptions, comparison and limitations alongside the result.

## Run checks

From the repository root, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --extra test
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv build --no-sources
```

These commands come from the [test workflow](.github/workflows/test.yml). Changes to optional integrations should also run the relevant extra-dependency checks listed there. The [README](README.md#tests) provides a pip-based test path. Use a disposable environment and temporary directory.

For a page-only change, follow [the page guide](site/README.md) and record the layouts and links you actually checked. Do not describe an unrun package or native-client test as passing.

## Submit the result

Explain the problem, change, checks and remaining limits. Include a minimal synthetic example for behavior changes. Preserve existing source attribution and the component boundaries in [LICENSE](LICENSE) and [NOTICE](NOTICE); research data may have separate source terms.

Keep feedback specific and respectful. Discuss the behavior or evidence, and leave personal attacks and private conversations out of the thread. For a sensitive report, use [SECURITY.md](SECURITY.md).
