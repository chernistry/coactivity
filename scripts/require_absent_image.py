"""Permit a first push only for Docker's exact missing-manifest diagnostic."""

import re
import sys
from pathlib import Path


def confirmed_missing(reference, diagnostic):
    if not re.fullmatch(r"ghcr\.io/chernistry/coactivity:[0-9]+\.[0-9]+\.[0-9]+", reference):
        return False
    return diagnostic in (
        f"no such manifest: {reference}\n".encode("ascii"),
        f"no such manifest: {reference}".encode("ascii"),
    )


if __name__ == "__main__":
    if not confirmed_missing(sys.argv[1], Path(sys.argv[2]).read_bytes()):
        sys.exit("Registry did not confirm absence of the exact image tag")
