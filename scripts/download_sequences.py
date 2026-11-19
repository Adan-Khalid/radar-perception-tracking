"""Download recordings from the dataset archive, one sequence (or only its labels) at a time.

Examples (run from the repo root):

    uv run python scripts/download_sequences.py --list
    uv run python scripts/download_sequences.py --labels-only --all
    uv run python scripts/download_sequences.py --sequences 2019_04_09_pms1000

Only the requested entries are downloaded (HTTP range requests on the zip). Every file is
checked against the zip's CRC-32 and listed with its SHA-256 in data/raw/<sequence>/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from radar_perception.archive import Archive, RemoteFile

REPO = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def group_by_sequence(archive: Archive, root_folder: str) -> dict[str, list]:
    groups: dict[str, list] = defaultdict(list)
    for info in archive.infos:
        parts = info.filename.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == root_folder:
            groups[parts[1]].append(info)
    return dict(sorted(groups.items()))


def write_listing(groups: dict[str, list], cfg: dict, out: Path) -> None:
    sub = cfg["archive"]["subfolders"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sequence",
                "day",
                "radar_files",
                "label_files",
                "image_files",
                "packed_bytes",
                "unpacked_bytes",
            ]
        )
        for seq, infos in groups.items():
            files = [i for i in infos if not i.is_dir()]

            def count(kind: str, files=files) -> int:
                return sum(1 for i in files if f"/{sub[kind]}/" in i.filename)

            w.writerow(
                [
                    seq,
                    seq[:10],
                    count("radar"),
                    count("labels"),
                    count("images"),
                    sum(i.compress_size for i in files),
                    sum(i.file_size for i in files),
                ]
            )
    print(f"wrote {out.relative_to(REPO)}")


def write_manifest(rows: list[dict], path: Path) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["file", "bytes", "crc32", "sha256"], lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["file"]))
    text = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_download_log(row: dict, path: Path) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def progress_printer(label: str):
    state = {"last": -1}

    def show(done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if pct // 10 != state["last"]:
            state["last"] = pct // 10
            print(f"  {label}: {pct:3d} % of {total / 1e6:.1f} MB", flush=True)

    return show


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "data.yaml")
    ap.add_argument("--list", action="store_true", help="write the archive listing and stop")
    ap.add_argument("--sequences", nargs="*", default=[], help="sequence folder names")
    ap.add_argument("--all", action="store_true", help="all sequences (use with --labels-only)")
    ap.add_argument("--labels-only", action="store_true", help="only the text_labels folder")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = REPO / cfg["paths"]["raw"]
    cache_dir = REPO / cfg["paths"]["cache"] / "archive"
    reports = REPO / cfg["paths"]["reports"]

    source = RemoteFile(cfg["archive"]["url"])
    expected = int(cfg["archive"]["expected_size_bytes"])
    if source.size != expected:
        print(f"archive size {source.size} differs from the recorded {expected}; stopping")
        return 1
    archive = Archive(source, cache_dir)
    root_folder = cfg["archive"]["root_folder"]
    groups = group_by_sequence(archive, root_folder)
    print(f"archive: {source.size} bytes, {len(archive.infos)} entries, {len(groups)} sequences")

    if args.list:
        write_listing(groups, cfg, reports / "archive_listing.csv")
        return 0

    if args.all and not args.labels_only:
        print("--all downloads every full sequence (15.8 GB); refusing without --labels-only")
        return 1
    names = list(groups) if args.all else args.sequences
    unknown = [n for n in names if n not in groups]
    if unknown or not names:
        print(f"unknown or missing sequence names: {unknown or 'none given'}")
        return 1

    labels_dir = cfg["archive"]["subfolders"]["labels"]
    content = "labels" if args.labels_only else "full"
    for seq in names:
        infos = groups[seq]
        if args.labels_only:
            infos = [i for i in infos if f"/{labels_dir}/" in i.filename]
        files = [i for i in infos if not i.is_dir()]
        spans = archive.spans_for(files)
        packed = sum(e - s for s, e in spans)
        print(f"{seq}: {len(files)} files, {len(spans)} byte span(s), {packed / 1e6:.1f} MB")
        rows = archive.fetch(
            infos, raw_dir, strip_prefix=root_folder, progress=progress_printer(seq)
        )
        manifest_hash = write_manifest(rows, raw_dir / seq / f"manifest_{content}.csv")
        append_download_log(
            {
                "date_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sequence": seq,
                "content": content,
                "files": len(rows),
                "bytes": sum(r["bytes"] for r in rows),
                "downloaded_bytes": packed,
                "byte_spans": len(spans),
                "crc32_checked": len(rows),
                "manifest_sha256": manifest_hash,
            },
            reports / "downloads.csv",
        )
    print(f"remote reads outside downloaded spans: {archive.raw.remote_reads}")
    archive.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
