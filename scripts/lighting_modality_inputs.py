"""Recover unmasked release frames in the order of the measured ray samples."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from reverse_cinematography.io import file_hash, product, read_json
from scripts.yale_glint_expanded import frames


SIZE = 128


def whole_frame(image):
    return np.asarray(ImageOps.pad(image.convert('RGB'), (SIZE, SIZE), color=(0, 0, 0)))


def yale_frames(source, labels):
    with ZipFile(source) as archive:
        table = {(p, az, el): name for p, az, el, name in frames(archive)}
        for row in labels:
            path = table[row['person'], row['az'], row['el']]
            with Image.open(BytesIO(archive.read(path))) as image:
                yield whole_frame(image)


def polar_paths(preview, native, labels):
    lights = {}
    for line in (native / 'light_157.txt').read_text().splitlines():
        name, _, el, az = line.split()
        key = int(az), int(el)
        if key in lights:
            raise ValueError(f'Ambiguous POLAR lamp label {key}')
        lights[key] = name
    for row in labels:
        person, expression, camera = (row[k] for k in ('person', 'expression', 'camera'))
        take = native if (person, expression, camera) == tuple(native.parts[-3:]) else preview / person / expression / camera
        yield take / lights[row['az'], row['el']]


def polar_frames(paths):
    for path in paths:
        with Image.open(path) as image:
            yield whole_frame(image.transpose(Image.Transpose.ROTATE_270))


def stage(dataset, source, ray_data, output, native):
    manifest = ray_data / 'labels.json'
    labels = read_json(manifest)
    provenance = {'labels': file_hash(manifest), 'code': file_hash(__file__), 'dataset': dataset}
    if dataset == 'yale':
        provenance['archive'] = file_hash(source)
        rows = yale_frames(source, labels)
    else:
        paths = list(polar_paths(source, native, labels))
        provenance['source'] = {str(path): file_hash(path) for path in paths}
        rows = polar_frames(paths)
    with product(output, provenance) as temp:
        if temp is None:
            return
        images = np.lib.format.open_memmap(temp / 'full.npy', 'w+', dtype=np.uint8, shape=(len(labels), SIZE, SIZE, 3))
        for index, image in enumerate(rows):
            images[index] = image
        images.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('yale', 'polar'))
    for name in ('source', 'ray_data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--native', type=Path)
    args = parser.parse_args()
    if args.dataset == 'polar' and args.native is None:
        parser.error('--native points to the native POLAR take and its light list')
    stage(args.dataset, args.source, args.ray_data, args.output, args.native)


if __name__ == '__main__':
    main()
