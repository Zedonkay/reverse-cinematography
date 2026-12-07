"""List and stage original FaceOLAT AVIFs from selected members of the release ZIPs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree as ET
import zipfile

from bs4 import BeautifulSoup
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from reverse_cinematography.io import read_json, write_json


PORTAL = "https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/"
ARCHIVE = re.compile(r"avif/(\d{3})_avif\.zip")
FRAME = re.compile(r"(?:^|/)(Cam\d{2})/(ID\d+)/(ID\d+)\.(\d+)\.avif$", re.IGNORECASE)
TIMEOUT = (20, 90)
READ_AHEAD = 8 << 20
EXPECTED_FRAMES = frozenset(range(349))


def portal_url(base, href):
    url = urljoin(base, href)
    parsed = urlsplit(url)
    if (parsed.scheme, parsed.netloc) != ("https", urlsplit(PORTAL).netloc):
        raise ValueError("FaceOLAT URL leaves the official download host")
    return url


def archive_catalog(session, username):
    page = session.get(PORTAL, timeout=TIMEOUT)
    page.raise_for_status()
    form = BeautifulSoup(page.content, "html.parser").find("form")
    if not form or not form.select_one("input[name=username-7]"):
        raise RuntimeError("The portal did not show the expected FaceOLAT login form")
    fields = {field["name"]: field.get("value", "") for field in form.select("input[type=hidden][name]")}
    fields.update({"username-7": username, "user_password-7": getpass("FaceOLAT password: ")})
    session.post(portal_url(page.url, form.get("action", "")), data=fields, timeout=TIMEOUT).raise_for_status()
    page = session.get(PORTAL, timeout=TIMEOUT)
    page.raise_for_status()
    archives = {}
    for link in BeautifulSoup(page.content, "html.parser").find_all("a", href=True):
        match = ARCHIVE.fullmatch(link.get_text(strip=True))
        if match:
            archives[match[1]] = portal_url(page.url, link["href"])
    if not archives:
        raise RuntimeError("No authenticated FaceOLAT per-subject AVIF archives are visible")
    return archives


class RemoteZip(io.RawIOBase):
    """Seek using bounded HTTP ranges so zipfile never downloads the full archive."""

    def __init__(self, session, url, *, read_ahead=READ_AHEAD):
        self.session = session
        self.url = url
        self.position = 0
        self.length = None
        self.cache_start = 0
        self.cache = b""
        self.read_ahead = read_ahead
        self.fetch(0, 1)

    def fetch(self, start, end):
        headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
        with self.session.get(self.url, headers=headers, stream=True, timeout=TIMEOUT) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status_code != 206 or not match:
                raise OSError(f"FaceOLAT did not honor the byte range (HTTP {response.status_code})")
            first, last, length = map(int, match.groups())
            if (first, last + 1) != (start, end) or self.length not in (None, length):
                raise OSError("FaceOLAT returned a different archive range")
            self.length = length
            data = response.content
        if len(data) != end - start:
            raise OSError("FaceOLAT returned a truncated archive range")
        return data

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        if start + offset < 0:
            raise OSError("Cannot seek before the archive start")
        self.position = start + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.length if size < 0 else min(start + size, self.length)
        if end <= start:
            return b""
        if start < self.cache_start or end > self.cache_start + len(self.cache):
            self.cache = self.fetch(start, min(self.length, max(end, start + self.read_ahead)))
            self.cache_start = start
        self.position = end
        return self.cache[start - self.cache_start:end - self.cache_start]


def frame_entries(archive, subject):
    for member in archive.infolist():
        match = FRAME.search(member.filename)
        if match and match[2].casefold() == match[3].casefold() and match[2].endswith(subject):
            yield match[1].upper().replace("CAM", "Cam"), match[2].upper(), int(match[4]), member


def take_entries(archive, subject, cameras):
    capture = f"ID20{subject}"
    groups = {camera: {} for camera in cameras}
    for camera, take, index, member in frame_entries(archive, subject):
        if take == capture and camera in groups:
            groups[camera][index] = member
    return groups


def download_session(cookies=None):
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=4, status_forcelist=(429, 500, 502, 503, 504))
    session.mount(PORTAL, HTTPAdapter(max_retries=retry))
    if cookies:
        session.cookies.update(cookies)
    return session


def reference_cohort(session, catalog, camera, output):
    """Stage one candidate reference per subject to check coverage before staging takes."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / f"{camera}-candidate-references.json"
    results = read_json(manifest) if manifest.is_file() else {}
    for subject, url in sorted(catalog.items()):
        capture = f"ID20{subject}"
        destination = output / subject / camera / capture
        reference = destination / f"{capture}.000000.avif"
        earlier = results.get(subject, {})
        if earlier.get("reference_bytes") and reference.is_file() and reference.stat().st_size == earlier["reference_bytes"]:
            continue
        row = {"capture": capture, "camera": camera, "training_only": subject == "060"}
        try:
            with RemoteZip(session, url) as remote, zipfile.ZipFile(remote) as archive:
                frames = {index: entry for cam, take, index, entry in frame_entries(archive, subject)
                          if cam == camera and take == capture}
                row["frame_count"] = len(frames)
                if 0 in frames:
                    stage_frames(archive, [frames[0]], destination)
                    row.update(reference=str(reference.relative_to(output)), reference_bytes=frames[0].file_size)
        except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
            row["error"] = type(exc).__name__
        results[subject] = row
        write_json(manifest, results)
        status = row.get("reference", row.get("error", "camera or reference unavailable"))
        print(f"{subject}: {status}", flush=True)


def stage_frames(archive, entries, destination, *, label=""):
    destination.mkdir(parents=True, exist_ok=True)
    for count, member in enumerate(sorted(entries, key=lambda entry: entry.header_offset), 1):
        path = destination / PurePosixPath(member.filename).name
        if path.is_file() and path.stat().st_size == member.file_size:
            continue
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temp:
                temp_path = Path(temp.name)
                with archive.open(member) as source:
                    shutil.copyfileobj(source, temp)
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        if count % 50 == 0:
            print(f"{label}Checked {count}/{len(entries)} AVIF frames", flush=True)


def download_take(cookies, subject, url, cameras, output):
    capture = f"ID20{subject}"
    row = {"subject": subject, "capture": capture, "training_only": subject == "060"}
    try:
        with download_session(cookies) as session, RemoteZip(session, url) as remote, zipfile.ZipFile(remote) as archive:
            groups = take_entries(archive, subject, cameras)
            for camera, entries in groups.items():
                if EXPECTED_FRAMES <= entries.keys():
                    destination = output / subject / camera / capture
                    stage_frames(archive, entries.values(), destination, label=f"{subject} {camera}: ")
                    return dict(row, camera=camera, frames=len(entries), path=str(destination.relative_to(output)),
                                bytes=sum(m.file_size for m in entries.values()), status="complete")
            return dict(row, status="no complete candidate", counts={cam: len(v) for cam, v in groups.items()})
    except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
        return dict(row, status="error", error=str(exc))


def take_cohort(session, catalog, cameras, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "take-cohort.json"
    results = read_json(manifest) if manifest.is_file() else {}
    queued = {}
    for subject, url in sorted(catalog.items()):
        row = results.get(subject, {})
        path = output / row["path"] if row.get("status") == "complete" else None
        files = list(path.glob("*.avif")) if path is not None else []
        if path is not None and len(files) == row["frames"] and sum(f.stat().st_size for f in files) == row["bytes"]:
            continue
        queued[subject] = url
    print(f"Queueing {len(queued)} people with camera order {', '.join(cameras)}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        submissions = [pool.submit(download_take, session.cookies.copy(), subject, url, cameras, output)
                       for subject, url in queued.items()]
        for future in as_completed(submissions):
            row = future.result()
            results[row["subject"]] = row
            write_json(manifest, results)
            complete = sum(entry["status"] == "complete" for entry in results.values())
            print(f"{row['subject']}: {row['status']} · {complete}/{len(catalog)} full takes", flush=True)


def pose_cameras(path):
    if not path.is_file():
        return set()
    root = ET.parse(path).getroot()
    return {node.attrib["label"] for node in root.findall(".//camera") if node.findtext("transform")}


def view_cohort(session, catalog, cameras, output, calibration, reserve_bytes, priority=()):
    """Stage every complete requested calibrated view, preserving resume metadata per view."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "view-cohort.json"
    results = read_json(manifest) if manifest.is_file() else {}
    preferred = set(priority)
    for subject in sorted(catalog, key=lambda person: (person not in preferred, person)):
        url = catalog[subject]
        capture = f"ID20{subject}"
        rows = results.setdefault(subject, {})
        calibrated = pose_cameras(calibration / f"{subject}.xml")
        pending = []
        for camera in cameras:
            row = rows.get(camera, {})
            if camera not in calibrated:
                rows[camera] = {"status": "no released calibration", "training_only": subject == "060"}
            elif row.get("status") in ("complete", "no complete take"):
                path = output / subject / camera / capture
                files = list(path.glob("*.avif"))
                if row["status"] == "complete" and (len(files) != row["frames"]
                                                     or sum(f.stat().st_size for f in files) != row["bytes"]):
                    pending.append(camera)
            else:
                pending.append(camera)
        if not pending:
            write_json(manifest, results)
            continue
        try:
            with RemoteZip(session, url, read_ahead=32 << 20) as remote, zipfile.ZipFile(remote) as archive:
                groups = take_entries(archive, subject, pending)
                for camera, entries in groups.items():
                    row = {"subject": subject, "camera": camera, "capture": capture, "training_only": subject == "060"}
                    if EXPECTED_FRAMES <= entries.keys():
                        folder = output / subject / camera / capture
                        existing = {p.name: p.stat().st_size for p in folder.glob("*.avif")}
                        required = sum(m.file_size for m in entries.values()
                                       if existing.get(PurePosixPath(m.filename).name) != m.file_size)
                        if shutil.disk_usage(output).free < reserve_bytes + required:
                            print(f"{subject} {camera}: waiting for space for the next {required / 1e9:.2f} GB take", flush=True)
                            return
                        stage_frames(archive, entries.values(), folder, label=f"{subject} {camera}: ")
                        row.update(status="complete", frames=len(entries), path=str(folder.relative_to(output)),
                                   bytes=sum(m.file_size for m in entries.values()))
                    else:
                        row.update(status="no complete take", frames=len(entries))
                    rows[camera] = row
                    write_json(manifest, results)
                    print(f"{subject} {camera}: {row['status']}", flush=True)
        except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
            for camera in pending:
                if rows.get(camera, {}).get("status") not in ("complete", "no complete take"):
                    rows[camera] = {"status": "error", "error": str(exc), "training_only": subject == "060"}
            write_json(manifest, results)
            print(f"{subject}: {type(exc).__name__} while staging extra views", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--subject", help="Three-digit release subject ID")
    parser.add_argument("--camera", help="Camera such as Cam06")
    parser.add_argument("--capture", help="Capture such as ID20001")
    parser.add_argument("--frames", type=int, nargs="+", help="Frame indices to extract. Omit for the full take.")
    parser.add_argument("--reference-cohort", action="store_true",
                        help="Stage frame zero from the ID20 capture candidate of each released subject")
    parser.add_argument("--take-cohort", action="store_true", help="Stage one complete candidate per released subject")
    parser.add_argument("--view-cohort", nargs="+", metavar="CAMERA", help="Stage each requested camera for every subject")
    parser.add_argument("--priority-subjects", type=Path, help="JSON list of subjects whose views should be staged first")
    parser.add_argument("--calibration-dir", type=Path,
                        default=Path("work/faceolat/official-tools/calibration/cameras"))
    parser.add_argument("--reserve-gb", type=int, default=0, help="Free disk space to retain when staging extra views")
    parser.add_argument("--fallback-camera", action="append", default=[])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("work/faceolat/native"))
    args = parser.parse_args()
    if sum((args.reference_cohort, args.take_cohort, bool(args.view_cohort))) > 1:
        parser.error("Choose one cohort operation")
    if args.view_cohort:
        if args.subject or args.camera or args.capture or args.frames or args.fallback_camera:
            parser.error("Pass the extra camera labels after --view-cohort")
        if any(not re.fullmatch(r"Cam\d{2}", name) for name in args.view_cohort) or args.reserve_gb < 0:
            parser.error("Extra views require CamNN labels and a nonnegative disk reserve")
    elif args.reference_cohort or args.take_cohort:
        if not args.camera or args.subject or args.capture or args.frames:
            parser.error("A cohort operation takes a camera and iterates over release subjects")
    elif bool(args.camera) != bool(args.capture) or (args.camera and not args.subject) or (args.frames and not args.camera):
        parser.error("Extraction requires a subject, camera and capture")

    if args.workers < 1:
        parser.error("At least one download worker is required")
    with download_session() as session:
        catalog = archive_catalog(session, args.username)
        print(f"{len(catalog)} per-subject AVIF archives available", flush=True)
        if args.view_cohort:
            priority = read_json(args.priority_subjects) if args.priority_subjects else ()
            view_cohort(session, catalog, args.view_cohort, args.output, args.calibration_dir, args.reserve_gb * 10**9,
                        priority)
            return
        if args.reference_cohort:
            reference_cohort(session, catalog, args.camera, args.output)
            return
        if args.take_cohort:
            take_cohort(session, catalog, [args.camera, *args.fallback_camera], args.output, args.workers)
            return
        if not args.subject:
            print(" ".join(sorted(catalog)))
            return
        if args.subject not in catalog:
            parser.error(f"Subject {args.subject} is unavailable in the per-subject AVIF release")
        with RemoteZip(session, catalog[args.subject]) as remote, zipfile.ZipFile(remote) as archive:
            entries = list(frame_entries(archive, args.subject))
            if not entries:
                raise RuntimeError("No expected original AVIF paths were found in this release archive")
            if not args.capture:
                for (camera, capture), count in sorted(Counter((cam, take) for cam, take, _, _ in entries).items()):
                    print(camera, capture, count)
                return
            selected = {index: member for camera, capture, index, member in entries
                        if camera == args.camera and capture == args.capture}
            wanted = set(args.frames) if args.frames else set(selected)
            if not wanted or wanted - selected.keys():
                parser.error("The requested camera, capture or frame IDs do not exist in this archive")
            destination = args.output / args.subject / args.camera / args.capture
            stage_frames(archive, [selected[i] for i in wanted], destination)
            print(f"Staged {len(wanted)} original AVIF frames to {destination}")


if __name__ == "__main__":
    main()
