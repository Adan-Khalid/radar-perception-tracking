"""Read selected files from the remote dataset archive without downloading all of it.

The recordings come as one 15.8 GB zip file. A zip keeps a directory of its entries at the
end, so that directory can be read with a couple of HTTP range requests, and each entry's
bytes can then be fetched on their own. Neighbouring entries are fetched together as one
byte span, saved to disk (resumable), and extracted from there. Every extracted file is
checked against the CRC-32 stored in the zip directory (zipfile raises BadZipFile on a
mismatch) and its SHA-256 is recorded.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import Protocol

USER_AGENT = "radar-perception-tracking (dataset download)"
MAX_REMOTE_READ = 64 * 1024 * 1024
TAIL_BYTES = 16 * 1024 * 1024
BLOCK = 1024 * 1024

Progress = Callable[[int, int], None]


class ByteSource(Protocol):
    size: int

    def read(self, start: int, length: int) -> bytes: ...

    def download(
        self, start: int, length: int, dest: Path, progress: Progress | None = None
    ) -> None: ...


class RemoteFile:
    """A file on a web server that honours HTTP range requests."""

    def __init__(self, url: str, timeout: float = 120.0, retries: int = 5):
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.size = self._probe_size()

    def _open(self, start: int, end_inclusive: int):
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end_inclusive}"},
        )
        response = urllib.request.urlopen(req, timeout=self.timeout)
        if response.status != 206:
            response.close()
            raise OSError(f"expected HTTP 206 for a range request, got {response.status}")
        return response

    def _probe_size(self) -> int:
        with self._open(0, 0) as r:
            content_range = r.headers.get("Content-Range", "")
        if "/" not in content_range:
            raise OSError("server did not report the file size (no Content-Range)")
        return int(content_range.rsplit("/", 1)[1])

    def read(self, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if length > MAX_REMOTE_READ:
            raise ValueError(f"refusing a single remote read of {length} bytes")
        with self._open(start, start + length - 1) as r:
            data = r.read()
        if len(data) != length:
            raise OSError(f"short read: asked {length} bytes, got {len(data)}")
        return data

    def download(
        self, start: int, length: int, dest: Path, progress: Progress | None = None
    ) -> None:
        """Copy bytes [start, start + length) into dest, resuming a partial file."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        done = dest.stat().st_size if dest.exists() else 0
        if done > length:
            dest.unlink()
            done = 0
        failures = 0
        while done < length:
            try:
                with self._open(start + done, start + length - 1) as r, open(dest, "ab") as f:
                    while done < length:
                        block = r.read(min(BLOCK, length - done))
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if progress is not None:
                            progress(done, length)
            except (OSError, urllib.error.URLError, TimeoutError):
                failures += 1
                if failures > self.retries:
                    raise
                done = dest.stat().st_size if dest.exists() else 0
        if dest.stat().st_size != length:
            raise OSError(f"{dest} has {dest.stat().st_size} bytes, expected {length}")


class SpanFile(io.RawIOBase):
    """Seekable view of a remote archive. Reads inside downloaded spans come from disk."""

    def __init__(self, source: ByteSource, spans: Iterable[tuple[int, Path]] = ()):
        super().__init__()
        self.source = source
        self._pos = 0
        self._spans: list[tuple[int, int, Path]] = []
        self._handles: dict[Path, io.BufferedReader] = {}
        self.remote_reads = 0
        for start, path in spans:
            self.add_span(start, path)

    def add_span(self, start: int, path: Path) -> None:
        end = start + path.stat().st_size
        self._spans.append((start, end, path))
        self._spans.sort()

    def drop_span(self, path: Path) -> None:
        handle = self._handles.pop(path, None)
        if handle is not None:
            handle.close()
        self._spans = [s for s in self._spans if s[2] != path]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.source.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        return self._pos

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.source.size - self._pos)
        if n <= 0:
            return 0
        for start, end, path in self._spans:
            if start <= self._pos < end:
                n = min(n, end - self._pos)
                handle = self._handles.get(path)
                if handle is None:
                    handle = open(path, "rb")  # kept open until close()
                    self._handles[path] = handle
                handle.seek(self._pos - start)
                data = handle.read(n)
                break
        else:
            next_start = min((s for s, _, _ in self._spans if s > self._pos), default=None)
            if next_start is not None:
                n = min(n, next_start - self._pos)
            data = self.source.read(self._pos, min(n, MAX_REMOTE_READ))
            self.remote_reads += 1
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        super().close()


class Archive:
    """The remote zip: its directory, and extraction of selected entries."""

    def __init__(self, source: ByteSource, cache_dir: Path):
        self.source = source
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tail_len = min(TAIL_BYTES, source.size)
        tail_start = source.size - tail_len
        tail_path = self.cache_dir / f"archive_tail_{source.size}_{tail_len}.bin"
        if not tail_path.exists() or tail_path.stat().st_size != tail_len:
            source.download(tail_start, tail_len, tail_path)
        self.raw = SpanFile(source, [(tail_start, tail_path)])
        self.zip = zipfile.ZipFile(io.BufferedReader(self.raw, buffer_size=BLOCK))
        self.infos = self.zip.infolist()
        self._ranges = self._entry_ranges()

    def _entry_ranges(self) -> dict[str, tuple[int, int]]:
        """Byte range of each entry: from its local header to the next entry's header."""
        ordered = sorted(self.infos, key=lambda i: i.header_offset)
        central_dir_start = self.zip.start_dir
        ranges = {}
        for i, info in enumerate(ordered):
            end = ordered[i + 1].header_offset if i + 1 < len(ordered) else central_dir_start
            ranges[info.filename] = (info.header_offset, end)
        return ranges

    def spans_for(self, infos: Iterable[zipfile.ZipInfo]) -> list[tuple[int, int]]:
        """Merge the byte ranges of the given entries into as few contiguous spans as possible."""
        ranges = sorted(self._ranges[i.filename] for i in infos)
        spans: list[list[int]] = []
        for start, end in ranges:
            if spans and spans[-1][1] == start:
                spans[-1][1] = end
            else:
                spans.append([start, end])
        return [(s, e) for s, e in spans]

    def fetch(
        self,
        infos: list[zipfile.ZipInfo],
        root: Path,
        strip_prefix: str = "",
        progress: Progress | None = None,
        keep_parts: bool = False,
    ) -> list[dict]:
        """Download the bytes of the given entries, extract them under root, check them."""
        files = [i for i in infos if not i.is_dir()]
        parts = []
        for start, end in self.spans_for(files):
            part = self.cache_dir / f"part_{start}_{end}.bin"
            self.source.download(start, end - start, part, progress)
            self.raw.add_span(start, part)
            parts.append(part)
        try:
            rows = [extract_member(self.zip, info, Path(root), strip_prefix) for info in files]
        finally:
            for part in parts:
                self.raw.drop_span(part)
                if not keep_parts:
                    part.unlink(missing_ok=True)
        return rows

    def close(self) -> None:
        self.zip.close()
        self.raw.close()


def safe_destination(root: Path, name: str, strip_prefix: str = "") -> tuple[Path, str]:
    """Where an archive entry goes on disk; refuses names that would escape root."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe entry name in archive: {name!r}")
    if strip_prefix:
        path = path.relative_to(strip_prefix)
    root = root.resolve()
    dest = (root / Path(*path.parts)).resolve()
    if root != dest and root not in dest.parents:
        raise ValueError(f"entry {name!r} would be written outside {root}")
    return dest, path.as_posix()


def extract_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, root: Path, strip_prefix: str):
    dest, rel = safe_destination(root, info.filename, strip_prefix)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    digest = hashlib.sha256()
    size = 0
    with zf.open(info) as src, open(tmp, "wb") as dst:  # CRC-32 checked when src reaches the end
        while chunk := src.read(BLOCK):
            dst.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if size != info.file_size:
        tmp.unlink(missing_ok=True)
        raise zipfile.BadZipFile(f"{info.filename}: {size} bytes, directory says {info.file_size}")
    tmp.replace(dest)
    return {"file": rel, "bytes": size, "crc32": f"{info.CRC:08x}", "sha256": digest.hexdigest()}
