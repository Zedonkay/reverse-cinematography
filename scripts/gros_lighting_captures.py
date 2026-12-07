"""Fetch original frontal photographs from the four public Gros lighting archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import RawIOBase
from pathlib import Path
import posixpath
import re
import time
from zipfile import ZipFile
from zlib import crc32

import requests

from reverse_cinematography.io import atomic_file, file_hash, read_json, write_json


ARCHIVES = ("bpy24trj6s", "ycjd7mdsbs", "55wmmr8j3g", "zsv3bgp7t4")
BASE = "https://data.mendeley.com"
TIMEOUT = (10, 45)


class RangeFile(RawIOBase):
    def __init__(self, url, size):
        super().__init__()
        self.session = requests.Session()
        self.url = url
        self.size = size
        self.position = 0
        self.cache_start = 0
        self.cache = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        starts = {0: 0, 1: self.position, 2: self.size}
        target = starts[whence] + offset
        if target < 0:
            raise OSError("Negative ZIP offset")
        self.position = target
        return target

    def tell(self):
        return self.position

    def close(self):
        self.session.close()
        super().close()

    def read(self, length=-1):
        stop = min(self.position + length, self.size) if length >= 0 else self.size
        start = self.position
        if start >= stop:
            return b""
        cached_end = self.cache_start + len(self.cache)
        if not (self.cache_start <= start and stop <= cached_end):
            if stop - start <= 16 * 1024:
                stop_cache = min(max(stop, start + 128 * 1024), self.size)
            else:
                stop_cache = stop
            self.cache = self.fetch(start, stop_cache)
            self.cache_start = start
        self.position = stop
        return self.cache[start - self.cache_start:stop - self.cache_start]

    def fetch(self, first, stop):
        headers = {"Range": f"bytes={first}-{stop - 1}", "Accept-Encoding": "identity",
                   "Cache-Control": "no-cache"}
        for attempt in range(4):
            try:
                with self.session.get(self.url, headers=headers, stream=True, timeout=TIMEOUT) as response:
                    expected = f"bytes {first}-{stop - 1}/{self.size}"
                    if response.status_code == 206 and response.headers.get("Content-Range") == expected:
                        payload = response.content
                        if len(payload) == stop - first:
                            return payload
                    reason = f"HTTP {response.status_code} {response.headers.get('Content-Range')}"
                    if response.status_code == 200 and stop - first > 256 * 1024:
                        cut = (first + stop) // 2
                        return self.fetch(first, cut) + self.fetch(cut, stop)
            except requests.RequestException as failure:
                reason = str(failure)
            time.sleep(1 + attempt)
        raise OSError(f"Could not read archive byte range {first}:{stop}: {reason}")


def archive_metadata(dataset):
    url = f"{BASE}/public-api/datasets/{dataset}/files"
    response = requests.get(url, params={"folder_id": "root", "version": 1}, timeout=TIMEOUT)
    response.raise_for_status()
    info, = response.json()
    details = info["content_details"]
    return {"dataset": dataset, "size": details["size"], "sha256": details["sha256_hash"],
            "url": details["download_url"], "name": info["filename"]}


def archive_location(metadata):
    file_id = metadata["url"].split("/")[-2]
    dataset = metadata["dataset"]
    endpoint = f"{BASE}/datasets/{dataset}/1/files/{file_id}/download"
    headers = {"Range": "bytes=0-1023", "Accept": "application/zip, */*",
               "Accept-Encoding": "identity", "Referer": f"{BASE}/datasets/{dataset}/1"}
    for url in (endpoint, metadata["url"]):
        with requests.get(url, headers=headers, stream=True, timeout=TIMEOUT) as response:
            if response.headers.get("Content-Range") == f"bytes 0-1023/{metadata['size']}":
                return {**metadata, "location": response.url}
    raise OSError(f"Repository did not resolve {metadata['name']} to a byte-addressable archive")


def inventory(metadata):
    with RangeFile(metadata["location"], metadata["size"]) as stream, ZipFile(stream) as archive:
        return [{"name": entry.filename, "crc": entry.CRC, "bytes": entry.file_size}
                for entry in archive.infolist() if not entry.is_dir() and not entry.filename.startswith("__MACOSX/")]


def index(root):
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(archive_metadata, ARCHIVES))
        archives = list(pool.map(archive_location, archives))
        tables = list(pool.map(inventory, archives))
    for metadata, entries in zip(archives, tables, strict=True):
        for entry in entries:
            entry["dataset"] = metadata["dataset"]
        print(metadata["dataset"], len(entries), [row["name"] for row in entries[:12]], flush=True)
    write_json(root / "index.json", {"archives": archives, "entries": sum(tables, [])})


def frontal_roster(root):
    entries = read_json(root / "index.json")["entries"]
    pattern = re.compile(r"part_\d_of_4/(\d+)/vanilla/pos_2/angle_([1-7])/IMG_\d+\.JPG", re.I)
    selected = []
    for entry in entries:
        found = pattern.fullmatch(entry["name"])
        if found:
            person, lamp = found.groups()
            selected.append({**entry, "person": person, "lamp": int(lamp)})
    counts = Counter((row["person"], row["lamp"]) for row in selected)
    if len({person for person, _lamp in counts}) != 11 or len(counts) != 77 or set(counts.values()) != {5}:
        raise ValueError("Expected five frontal photographs at seven angles for eleven people")
    write_json(root / "frontal-roster.json", selected)


def extract_group(task):
    metadata, entries, destination = task
    with RangeFile(metadata["location"], metadata["size"]) as stream, ZipFile(stream) as archive:
        for record in entries:
            relative = record["name"].replace(chr(92), "/")
            clean = posixpath.normpath(relative)
            if clean.startswith(("/", "../")) or clean in (".", ".."):
                raise ValueError(f"Unsafe ZIP path {relative}")
            output = destination / metadata["dataset"] / clean
            record["path"] = str(output)
            if not output.is_file() or crc32(output.read_bytes()) != record["crc"]:
                with atomic_file(output) as temporary:
                    temporary.write_bytes(archive.read(record["name"]))
            if output.stat().st_size != record["bytes"]:
                raise ValueError(f"Unexpected length for {record['name']}")
            record["sha256"] = file_hash(output)
    return entries


def download(root, roster, workers):
    catalog = read_json(root / "index.json")
    entries = read_json(roster)
    with ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(archive_location, catalog["archives"]))
    metadata = {row["dataset"]: row for row in archives}
    tasks = []
    for dataset, info in metadata.items():
        selected = [row for row in entries if row["dataset"] == dataset]
        size = max(1, (len(selected) + workers - 1) // workers)
        tasks.extend((info, selected[start:start + size], root / "photos")
                     for start in range(0, len(selected), size))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        photos = sum(pool.map(extract_group, tasks), [])
    write_json(root / "photos.json", photos)
    print(f"Verified and downloaded {len(photos)} native photographs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("index", "roster", "download"))
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.action == "index":
        index(args.root.resolve())
    elif args.action == "roster":
        frontal_roster(args.root.resolve())
    else:
        roster = args.roster or args.root / "frontal-roster.json"
        download(args.root.resolve(), roster, args.workers)


if __name__ == "__main__":
    main()
