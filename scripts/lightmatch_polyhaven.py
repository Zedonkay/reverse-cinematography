"""Stage a deterministic replacement set of 300 Poly Haven HDR panoramas."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

from reverse_cinematography.io import read_json, write_json


STUDY = Path('work/semester-project')
ROOT = STUDY / 'lightmatch-calibration'
API = 'https://api.polyhaven.com'
HEADERS = {'User-Agent': 'Reverse Cinematography coursework (noncommercial research)'}


def get(url):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=20) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            sleep(attempt + 1)


def download(index, key, cached):
    partition = 'train' if index < 270 else 'test'
    if key in cached:
        return {**cached[key], 'partition': partition}
    asset = json.loads(get(f'{API}/files/{key}'))['hdri']['1k']['hdr']
    dst = ROOT / 'maps' / f'{key}.hdr'
    data = dst.read_bytes() if dst.is_file() else get(asset['url'])
    if md5(data, usedforsecurity=False).hexdigest() != asset['md5']:
        raise ValueError(f'Poly Haven checksum mismatch for {key}')
    if not dst.is_file():
        temporary = dst.with_suffix('.part')
        temporary.write_bytes(data)
        temporary.replace(dst)
    if index % 25 == 0:
        print('Verified map', index, key, flush=True)
    return {'id': key, 'partition': partition, 'path': str(dst),
            'sha256': sha256(data).hexdigest(), 'source': asset['url']}


def main():
    manifest = ROOT / 'polyhaven.json'
    if manifest.is_file():
        print(f'Reusing selection in {manifest}', flush=True)
        return
    (ROOT / 'maps').mkdir(parents=True, exist_ok=True)
    catalog = json.loads(get(f'{API}/assets?t=hdris'))
    keys = sorted(catalog, key=lambda key: sha256(f'lightmatch-reproduction/{key}'.encode()).digest())
    known = STUDY / 'full-scale' / 'ambient' / 'environments.json'
    cached = {row['id']: row for row in read_json(known) if 'authors' in row and Path(row['path']).is_file()} if known.is_file() else {}
    with ThreadPoolExecutor(18) as pool:
        pending = [pool.submit(download, index, key, cached) for index, key in enumerate(keys[:300])]
        rows = [item.result() for item in pending]
    write_json(manifest, rows)
    print(f'Verified {len(rows)} panoramas', flush=True)


if __name__ == '__main__':
    main()
