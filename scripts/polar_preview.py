"""Stage one view/expression per public POLAR preview subject using ZIP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from reverse_cinematography.io import file_hash, product


RELEASE = "77ec5422bc9003c202116575ca7f17a25dd85157"
URL = f"https://huggingface.co/datasets/Rex0191/POLAR/resolve/{RELEASE}"
PARTIAL = ("028", "030", "031", "033", "038", "040", "042", "043", "051", "053")


def read_range(url, byte_range):
    # Give different ranges distinct cache keys through the download redirect.
    request = Request(f"{url}?download=true&slice={byte_range}", headers={"Range": f"bytes={byte_range}"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise ValueError(f"Expected partial content for {url}")
        unit, content_range = response.headers["Content-Range"].split()
        interval, total = content_range.split("/")
        start, end = map(int, interval.split("-"))
        payload = response.read(end - start + 2)
        if unit != "bytes" or len(payload) != end - start + 1:
            raise ValueError(f"Invalid range response for {url}")
        return start, int(total), payload


def stage_subject(root, subject, expression, camera):
    url = f"{URL}/{subject}.zip"
    spec = {"url": url, "subject": subject, "expression": expression, "camera": camera}
    destination = root / subject / expression / camera
    with product(destination, spec) as temporary:
        if temporary is None:
            return destination
        offset, total, tail = read_range(url, "-2097152")
        with TemporaryFile() as zip_data:
            zip_data.seek(offset)
            zip_data.write(tail)
            zip_data.flush()
            with ZipFile(zip_data) as archive:
                prefix = f"{expression}/{camera}/"
                members = sorted((item for item in archive.infolist()
                                  if item.filename.startswith(prefix) and item.filename.endswith(".jpg")),
                                 key=lambda item: item.header_offset)
                if len(members) != 157:
                    raise ValueError(f"{subject} {prefix} contains {len(members)} JPEGs")
                begin = members[0].header_offset
                end = min((item.header_offset for item in archive.infolist()
                           if item.header_offset > members[-1].header_offset), default=offset)
                if not 0 < end - begin <= 512 * 1024**2:
                    raise ValueError(f"Unexpected selected byte span for {subject}")
                start, source_total, payload = read_range(url, f"{begin}-{end - 1}")
                if (start, source_total, len(payload)) != (begin, total, end - begin):
                    raise ValueError(f"Unexpected archive range for {subject}")
                zip_data.seek(begin)
                zip_data.write(payload)
                zip_data.flush()
                for member in members:
                    frame = temporary / Path(member.filename).name
                    frame.write_bytes(archive.read(member))
                (temporary / "sha256.txt").write_text("".join(
                    f"{file_hash(temporary / Path(member.filename).name)}  {Path(member.filename).name}\n"
                    for member in members))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expression", default="01")
    parser.add_argument("--camera", default="C11")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path in pool.map(lambda subject: stage_subject(args.output, subject, args.expression, args.camera), PARTIAL):
            print(path, flush=True)


if __name__ == "__main__":
    main()
