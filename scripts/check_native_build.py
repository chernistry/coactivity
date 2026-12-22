"""Inspect local native build products without extracting or publishing them."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
import os
from pathlib import Path
import tarfile
import tempfile
import zipfile


def _members(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                yield member.filename, archive.read(member)
    else:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    raise ValueError("unexpected source archive entry")
                with archive.extractfile(member) as stream:
                    yield member.name, stream.read()


def check(path: Path) -> str:
    """Check the closed file list, credit and build path hygiene in a local build."""
    root = Path(__file__).resolve().parents[1]
    paths = [root, Path.home(), Path(tempfile.gettempdir())]
    if os.environ.get("CARGO_HOME"):
        paths.append(Path(os.environ["CARGO_HOME"]))
    prefixes = [os.fsencode(p.resolve()) + b"/" for p in paths]
    data = {}
    for name, body in _members(path):
        if name in data or any(p in body for p in prefixes):
            raise ValueError("duplicate member or absolute build path")
        data[name] = body

    package = path.name.split("-")[0]
    if package != "coactivity_native":
        raise ValueError("unexpected package")
    version = path.name.split("-")[1].removesuffix(".tar.gz")
    stem = f"{package}-{version}"
    if path.suffix == ".whl":
        if not path.name.startswith(stem + "-cp39-abi3-"):
            raise ValueError("unexpected ABI")
        base = f"{stem}.dist-info/"
        required = {base + f for f in ("METADATA", "WHEEL", "RECORD")}
        required.update(
            {
                "_coactivity_native/__init__.py",
                "_coactivity_native/_coactivity_native.abi3.so",
            }
        )
        license_dir = base + "licenses/"
        metadata = base + "METADATA"
    else:
        license_dir = stem + "/"
        metadata = license_dir + "PKG-INFO"
        sources = {"PKG-INFO", "pyproject.toml", "native/LICENSE", "native/NOTICE"}
        for directory in ("native", "rust/coactivity-core"):
            sources.update({f"{directory}/Cargo.toml", f"{directory}/Cargo.lock"})
            sources.update(
                str(p.relative_to(root))
                for p in (root / directory / "src").rglob("*.rs")
            )
        required = {license_dir + name for name in sources}
        for name in sources - {"PKG-INFO", "pyproject.toml"}:
            if data.get(license_dir + name) != (root / name).read_bytes():
                raise ValueError("native source archive differs from checkout")
    for name in ("LICENSE", "NOTICE"):
        required.add(license_dir + name)
        if data.get(license_dir + name) != (root / name).read_bytes():
            raise ValueError("missing or changed license or notice")
    if set(data) != required:
        raise ValueError("unexpected native distribution contents")
    info = BytesParser().parsebytes(data[metadata])
    if info["Name"] != "coactivity-native" or info["Version"] != version:
        raise ValueError("inconsistent native metadata")
    return version


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    if len({check(path) for path in args.files}) != 1:
        raise ValueError("native build versions differ")
