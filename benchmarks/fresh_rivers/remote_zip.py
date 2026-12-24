"""Requests to public servers, and single members of a large remote zip read by HTTP Range (GRDC-Caravan 0.6).

The central directory gives, per member: header offset, compressed size, size, method, CRC-32.
A member is fetched by its own range and checked against that CRC.
"""

import calendar
import email.utils
import http.client
import io
import math
import struct
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib

RECORD = "https://zenodo.org/api/records/15349031"
URL = RECORD + "/files/GRDC_Caravan_extension_csv.zip/content"
SIZE = 8842746230
MD5 = "2689c2bff8807f53c3de127827a3cd16"   # published by Zenodo; not checkable from a partial read
ROOT = "GRDC_Caravan_extension_csv/"
REFUSED, BUSY = (401, 403), (429, 503)  # answers of the server to all requests
FAILED = (408, 500, 502, 504)  # this one request went wrong at the server
ATTEMPTS, LONGEST_WAIT = 5, 300  # tries per request, seconds between two of them
NOT_BEFORE, LOCK = {}, threading.Lock()  # server: time.monotonic() of the next request, endless after a refusal


class NotSent(Exception):
    """The server turned an earlier request down, so this one was not sent."""


def asked_wait(exc):
    """Seconds until the time in Retry-After, a number of seconds or a date in GMT. 0 without one."""
    value = (exc.headers or {}).get("Retry-After", "").strip()
    if value.isdecimal():
        return float(value)
    try:
        return calendar.timegm(email.utils.parsedate(value)) - time.time()
    except (IndexError, TypeError, ValueError, OverflowError):  # not a date, or one outside the calendar
        return 0


def wait_for(server):
    while (left := NOT_BEFORE.get(server, -math.inf) - time.monotonic()) > 0:
        if left == math.inf:
            raise NotSent(server)
        time.sleep(left)


def get(url, span=None):
    """The whole reply, or the bytes from span[0] up to span[1].

    A broken reply is asked for again. A busy server gets no request from any thread before the time it
    names in Retry-After. One that refuses, is busy at the last of the ATTEMPTS or names more than
    LONGEST_WAIT gets no more at all.
    """
    server = urllib.parse.urlsplit(url).netloc
    headers = {"User-Agent": "python-urllib"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1] - 1}"
    for attempt in range(ATTEMPTS):
        wait_for(server)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as reply:
                if span and reply.status != 206:
                    raise OSError(f"status {reply.status} instead of a partial reply")
                body = reply.read()
            if span and len(body) != span[1] - span[0]:
                raise OSError("short reply")
            return body
        except (OSError, http.client.HTTPException) as exc:
            code = getattr(exc, "code", None)
            wait = max(10 * (attempt + 1), asked_wait(exc) if code in BUSY else 0)
            last = attempt == ATTEMPTS - 1 or wait > LONGEST_WAIT or code not in (None, *BUSY, *FAILED)
            if code in (*REFUSED, *BUSY):
                until = math.inf if last else time.monotonic() + wait
                with LOCK:
                    NOT_BEFORE[server] = max(until, NOT_BEFORE.get(server, until))
            if last:
                raise
            if code not in BUSY:
                time.sleep(wait)


def fetch(a, b, url=URL):
    return get(url, (a, b))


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
