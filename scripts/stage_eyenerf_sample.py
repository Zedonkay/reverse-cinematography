"""Stage a small sample of untouched TIFFs and masks from the public EyeNeRF ZIP."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import shutil
from time import sleep
from urllib.request import Request, urlopen
from zlib import crc32
from zipfile import ZipFile

from reverse_cinematography.io import atomic_file, read_json, write_json


URL = 'https://drive.usercontent.google.com/download?id=1YMHZUSifun5gA2sKHj8Jiu32dnqFDccr&export=download&confirm=t'
ROOT = Path('work/semester-project/native-cornea/eyenerf')
BLOCK = 8 * 1024**2


class RemoteArchive(io.RawIOBase):
    def __init__(self, size):
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def read(self, count=-1):
        start = self.position
        stop = self.size if count < 0 else min(self.size, start + count)
        if start >= stop:
            return b''
        interval = f'{start}-{stop-1}'
        expected = f'bytes {interval}/{self.size}'
        for attempt in range(6):
            request = Request(f'{URL}&part={interval}&retry={attempt}', headers={'Range': f'bytes={interval}'})
            try:
                with urlopen(request, timeout=45) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise OSError(f'Unexpected HTTP range for {interval}')
                    data = response.read()
                if len(data) != stop - start:
                    raise OSError(f'Incomplete HTTP range for {interval}')
            except OSError:
                if attempt == 5:
                    raise
                sleep(min(2**attempt, 12))
            else:
                self.position = stop
                return data


def matches(path, info):
    if not path.is_file() or path.stat().st_size != info['size']:
        return False
    checksum = 0
    with path.open('rb') as file:
        while block := file.read(BLOCK):
            checksum = crc32(block, checksum)
    return format(checksum, '08x') == info['zip_crc32']


def plan(archive, root, frames_per_sequence=2):
    index = {item.filename: item for item in archive.infolist()}
    catalogs = sorted(name for name in index if name.startswith('captured_data/') and name.endswith('/transforms_train.json'))
    records, required = [], {}
    for name in catalogs:
        folder = PurePosixPath(name).parent
        metadata = json.loads(archive.read(name))
        write_json(root / f'{folder.name}-transforms_train.json', metadata)
        available = defaultdict(list)
        for row in metadata['frames']:
            image, mask = (str(folder / PurePosixPath(row[field])) for field in ('file_path', 'mask_path'))
            if image in index and mask in index:
                available[image].append((row, mask))
        selection = sorted(available, key=lambda key: (-len(available[key]), key))[:frames_per_sequence]
        for image in selection:
            local = f'{folder.name}/{PurePosixPath(image).name}'
            required[image] = local
            for row, mask in available[image]:
                local_mask = f'{folder.name}/{PurePosixPath(mask).name}'
                required[mask] = local_mask
                records.append({**row, 'focal': row.get('fl_x', metadata.get('fl_x')), 'capture': folder.name,
                                'file_path': local, 'mask_path': local_mask, 'width': metadata['image_width'],
                                'height': metadata['image_height']})
    members = {name: {'path': path, 'size': index[name].file_size, 'zip_crc32': format(index[name].CRC, '08x')}
               for name, path in required.items()}
    return {'source': URL, 'eyes': records, 'members': members, 'frames_per_sequence': frames_per_sequence}


def stage(root, frames_per_sequence=2):
    if frames_per_sequence < 1:
        raise ValueError('Request at least one frame per capture sequence')
    manifest = root / 'selection.json'
    if manifest.is_file():
        previous = read_json(manifest)
        if (previous.get('frames_per_sequence', 2) == frames_per_sequence
                and all(matches(root / info['path'], info) for info in previous['members'].values())):
            print(f'Verified staged files in {root}', flush=True)
            return
    root.mkdir(parents=True, exist_ok=True)
    request = Request(URL, method='HEAD', headers={'Range': 'bytes=-65536'})
    with urlopen(request, timeout=30) as response:
        size = int(response.headers['Content-Range'].split('/')[-1])
    with ZipFile(RemoteArchive(size)) as archive:
        selection = plan(archive, root, frames_per_sequence)

    def extract(item):
        name, info = item
        dest = root / info['path']
        if not matches(dest, info):
            with ZipFile(RemoteArchive(size)) as archive, archive.open(name) as source, atomic_file(dest) as temp:
                with temp.open('wb') as handle:
                    shutil.copyfileobj(source, handle, length=BLOCK)
                if not matches(temp, info):
                    raise OSError(f'ZIP verification failed for {name}')
        return info['path']

    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(extract, selection['members'].items()):
            print(path, flush=True)
    write_json(manifest, selection)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--frames-per-sequence', type=int, default=2)
    args = parser.parse_args()
    stage(args.root, args.frames_per_sequence)
