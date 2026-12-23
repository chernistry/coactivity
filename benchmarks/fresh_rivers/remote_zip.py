"""Read single members of a large remote zip with HTTP Range requests (GRDC-Caravan 0.6).

The central directory gives, per member: header offset, compressed size, size, method, CRC-32.
A member is fetched by its own range and checked against that CRC.
"""

import struct
import time
import urllib.request
import zipfile
import zlib
import io

RECORD = "https://zenodo.org/api/records/15349031"
URL = RECORD + "/files/GRDC_Caravan_extension_csv.zip/content"
SIZE = 8842746230
MD5 = "2689c2bff8807f53c3de127827a3cd16"   # published by Zenodo; not checkable from a partial read
ROOT = "GRDC_Caravan_extension_csv/"


def fetch(a, b, url=URL):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib", "Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=300) as reply:
                if reply.status != 206:
                    raise OSError(f"status {reply.status} instead of a partial reply")
                body = reply.read()
            if len(body) != b - a:
                raise OSError("short reply")
            return body
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


class _Tail(io.RawIOBase):
    """Just enough of a file for zipfile to read the central directory."""

    def __init__(self):
        self.pos, self.start, self.data = 0, SIZE, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, SIZE)[whence]
        return self.pos

    def read(self, n=-1):
        end = SIZE if n is None or n < 0 else min(SIZE, self.pos + n)
        if end <= self.pos:
            return b""
        if self.pos < self.start:
            start = max(0, min(self.pos, self.start - (1 << 20)))
            self.data = fetch(start, self.start) + self.data
            self.start = start
        out = self.data[self.pos - self.start:end - self.start]
        self.pos = end
        return out


def directory():
    """member -> [header offset, compressed size, size, method, crc]."""
    with zipfile.ZipFile(_Tail()) as z:
        return {i.filename: [i.header_offset, i.compress_size, i.file_size, i.compress_type, i.CRC]
                for i in z.infolist() if not i.is_dir()}


def member(entry):
    """(compressed bytes, content) of one member, checked against its CRC-32."""
    offset, compressed, size, method, crc = entry
    head = fetch(offset, offset + 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError("not a local file header at the recorded offset")
    name, extra = struct.unpack("<HH", head[26:30])
    start = offset + 30 + name + extra
    raw = fetch(start, start + compressed)
    if method not in (0, 8):
        raise ValueError(f"unexpected compression method {method}")
    body = zlib.decompress(raw, -15) if method == 8 else raw
    if len(body) != size or zlib.crc32(body) != crc:
        raise ValueError("member differs from the central directory")
    return raw, body


def as_gzip(entry, raw):
    """The fetched deflate stream as a .gz file, without compressing again."""
    _, _, size, method, crc = entry
    if method != 8:
        raise ValueError("only deflated members can be stored as gzip")
    return b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + raw + struct.pack("<II", crc, size & 0xFFFFFFFF)
