"""Apply the published sRGB fill-light mixture to edited or FFHQ source photos."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from io import BytesIO
import json
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
from PIL import Image

from reverse_cinematography.io import file_hash, product, read_json, write_json
from scripts.fill_light_auxiliary import FACE_SIZE


FFHQ_SIZE = 128
FFHQ_COUNT = 70_000
FFHQ_R07_MD5 = 'bff839e0dda771732495541b1aff7047'
# Published uncompressed FFHQ-r07 Example layout, including its TFRecord framing.
FFHQ_DATA_FIELD = bytes.fromhex('0aaa80030a9280030a0464617461128880030a8480030a808003')
FFHQ_SHAPE_FIELD = bytes.fromhex('0a120a05736861706512091a070a050380018001')
FFHQ_RECORD = np.dtype([('length', '<u8'), ('length_crc', '<u4'), ('data_field', 'S26'),
                        ('pixels', np.uint8, (3, FFHQ_SIZE, FFHQ_SIZE)),
                        ('shape_field', 'S20'), ('data_crc', '<u4')])


def source_records(path):
    if path.stat().st_size != FFHQ_RECORD.itemsize * FFHQ_COUNT:
        raise ValueError('Expected the complete NVIDIA FFHQ-r07 TFRecord')
    digest = md5(usedforsecurity=False)
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != FFHQ_R07_MD5:
        raise ValueError('FFHQ-r07 checksum disagrees with the NVIDIA release')
    records = np.memmap(path, mode='r', dtype=FFHQ_RECORD, shape=(FFHQ_COUNT,))
    if not (np.all(records['length'] == FFHQ_RECORD.itemsize - 16)
            and np.all(records['data_field'] == FFHQ_DATA_FIELD)
            and np.all(records['shape_field'] == FFHQ_SHAPE_FIELD)):
        raise ValueError('Unexpected FFHQ-r07 record layout')
    return records['pixels']


def mix_ffhq(component, base):
    with Image.open(BytesIO(component)) as image:
        fill = np.asarray(image.convert('RGB').resize((FFHQ_SIZE, FFHQ_SIZE), Image.Resampling.BOX))
    return np.rint(.3 * base.transpose(1, 2, 0) + .6 * fill).astype(np.uint8)


def stage_ffhq(archive, isolated, output, records_path, workers):
    reference = isolated / 'labels.json'
    archive_sha = file_hash(archive)
    if read_json(isolated / 'provenance.json')['inputs']['archive'] != archive_sha:
        raise ValueError('Use isolated labels staged from the same release archive')
    spec = {'archive': archive_sha, 'reference': file_hash(reference), 'code': file_hash(__file__),
            'ffhq_r07': FFHQ_R07_MD5, 'resolution': FFHQ_SIZE, 'base_scale': .3, 'fill_scale': .6}
    with product(output, spec) as temporary:
        if temporary is None:
            return
        bases = source_records(records_path)
        labels = read_json(reference)
        photos = np.lib.format.open_memmap(temporary / 'full.npy', 'w+', dtype=np.uint8,
                                          shape=(len(labels), FFHQ_SIZE, FFHQ_SIZE, 3))
        pending = deque()
        matched = 0
        with (open_tar(archive, 'r|gz', bufsize=2**20) as source,
              ThreadPoolExecutor(max_workers=workers) as pool):
            for member in source:
                if not member.isfile() or not member.name.endswith(('_cool.png', '_warm.png', '_white.png')):
                    continue
                source_id = member.name.split('_', 1)[0]
                if matched >= len(labels) or labels[matched]['source'] != f'FFHQ/{source_id}':
                    raise ValueError(f'Component order changed at {member.name}')
                pending.append((matched, pool.submit(mix_ffhq, source.extractfile(member).read(), bases[int(source_id)])))
                matched += 1
                if len(pending) >= workers * 2:
                    index, task = pending.popleft()
                    photos[index] = task.result()
                    if (index + 1) % 10_000 == 0:
                        print(f'Composited {index + 1:,}/{len(labels):,} portraits', flush=True)
            for index, task in pending:
                photos[index] = task.result()
        if matched != len(labels):
            raise ValueError(f'Expected {len(labels)} fill components, found {matched}')
        photos.flush()
        write_json(temporary / 'labels.json', labels)
        print(f'Staged {matched:,} full RGB portraits', flush=True)


def stage(archive, isolated, output):
    reference = isolated / 'labels.json'
    provenance = {'archive': file_hash(archive), 'reference': file_hash(reference), 'code': file_hash(__file__),
                  'base_scale': .3, 'fill_scale': .6}
    with product(output, provenance) as tmp:
        if tmp is None:
            return
        resized, components, metadata = {}, [], {}
        with open_tar(archive, 'r|gz') as source:
            for member in source:
                if member.name == 'metadata.jsonl':
                    metadata = {row['component']: row for row in map(json.loads, source.extractfile(member))}
                elif member.isfile() and member.name.endswith('.png'):
                    with Image.open(BytesIO(source.extractfile(member).read())) as image:
                        resized[member.name] = np.asarray(image.convert('L').resize((FACE_SIZE, FACE_SIZE), Image.Resampling.BOX))
                    if '_' in member.name:
                        components.append(member.name)
        labels = read_json(reference)
        if len(labels) != len(components) or set(components) != set(metadata):
            raise ValueError('Expected one edited input and one rendered component for every label')
        with (tmp / 'face.uint8').open('wb') as out:
            for name, label in zip(components, labels, strict=True):
                row = metadata[name]
                params = row['light_params']
                direction = np.array([params['lamp_offset_x'], params['lamp_offset_y'], params['plane_distance_px']])
                source = f"{row['source_dataset']}/{row['source_id']}"
                if source != label['source'] or not np.allclose(direction / np.linalg.norm(direction), label['direction']):
                    raise ValueError(f'Component order changed for {name}')
                mixture = .3 * resized[row['input']] + .6 * resized[name]
                out.write(np.rint(mixture).astype(np.uint8).tobytes())
        write_json(tmp / 'labels.json', labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'isolated', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--ffhq-records', type=Path, help='The official, uncompressed FFHQ-r07 file')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.ffhq_records is not None:
        stage_ffhq(args.archive, args.isolated, args.output, args.ffhq_records, args.workers)
    else:
        stage(args.archive, args.isolated, args.output)


if __name__ == '__main__':
    main()
