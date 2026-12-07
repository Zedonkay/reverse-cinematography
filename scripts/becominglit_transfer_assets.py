"""Stage a small held-out BecomingLit sample for FaceOLAT checkpoint evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from getpass import getpass
import io
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
import requests

from reverse_cinematography.becominglit import FRAME_NAME, bracketing_frame_ids, capture_size, index_frames
from reverse_cinematography.io import atomic_file, read_json, write_json
from scripts.faceolat_native import RemoteZip

ROOT = Path('work/semester-project/native-cornea/experiment/becominglit-faceolat-transfer')
PACKAGE = Path('work/semester-project/native-cornea/experiment/becominglit-tools/lib/python3.10/site-packages')
HOST = 'kaldir.vc.cit.tum.de'
CAMERA = '222200041'
LAMPS = (12, 16)
ARCHIVE_BUDGET = 56*1024**2
METADATA_BUDGET = 2*1024**2
CALIBRATION = ('camera_calibration.json', 'color_calibration.json', 'light_pattern_metadata.json')


class RangeSession(requests.Session):
    def __init__(self):
        super().__init__()
        self.requested = 0

    def get(self, url, *, headers, **kwargs):
        lo, hi = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', headers['Range']).groups())
        self.requested += hi-lo+1
        if self.requested > ARCHIVE_BUDGET:
            raise OSError('Sample exceeded its archive read budget')
        return super().get(url, headers=headers, allow_redirects=False, **kwargs)


def get_metadata(base, relative):
    with requests.get(f'{base}/{relative}', stream=True, timeout=(8, 20), allow_redirects=False) as response:
        if response.status_code != 200:
            raise OSError(f'{relative} returned HTTP {response.status_code}')
        body = response.raw.read(METADATA_BUDGET+1, decode_content=True)
    if len(body) > METADATA_BUDGET:
        raise ValueError(f'Unexpected metadata size for {relative}')
    return body


def store_metadata(base, output, relative):
    destination = output/relative
    if not destination.is_file():
        data = get_metadata(base, relative)
        json.loads(data)
        with atomic_file(destination) as temp:
            temp.write_bytes(data)
    return read_json(destination)


def candidates(mapping, patterns, windows):
    mapping = index_frames(mapping)
    tracking = [frame for frame, pattern in sorted(mapping.items()) if pattern == 0]
    choices = {lamp: [] for lamp in LAMPS}
    for frame, pattern in sorted(mapping.items()):
        if not pattern:
            continue
        pulses = patterns[pattern]['light_index_durations']
        if len(pulses) != 1 or int(pulses[0][0]) not in choices:
            continue
        if bracket := bracketing_frame_ids(frame, tracking):
            lamp = int(pulses[0][0])
            choices[lamp].append({'frame': frame, 'lamp': lamp, 'tracking': list(bracket)})
    if not all(choices.values()):
        raise ValueError('No bracketed exposures for both fixed lamps')
    start, stop = min(mapping), max(mapping)
    sample = {}
    for lamp in LAMPS:
        for t in np.linspace(start+.08*(stop-start), stop-.08*(stop-start), windows):
            row = min(choices[lamp], key=lambda r: abs(r['frame']-t))
            sample[row['frame']] = row
    return sorted(sample.values(), key=lambda r: r['frame'])


def extract(base, password, root, person, sequence, frames, size):
    import pyzipper

    relative = Path(person)/'sequences'/sequence/'images'/f'cam_{CAMERA}'
    output = root/relative
    output.mkdir(parents=True, exist_ok=True)
    missing = {int(f) for f in frames if not (output/f'frame_{f:06d}.avif').is_file()}
    if not missing:
        return 0
    with RangeSession() as session:
        remote = RemoteZip(session, f'{base}/{relative.as_posix()}.zip', read_ahead=768*1024)
        with pyzipper.AESZipFile(remote) as archive:
            archive.pwd = password
            members = {}
            for member in archive.infolist():
                match = FRAME_NAME.fullmatch(Path(member.filename).name)
                if match and (frame := int(match[1])) in missing:
                    if frame in members or member.file_size > 4*1024**2:
                        raise ValueError(f'Unexpected archive frame {frame}')
                    members[frame] = member
            if members.keys() != missing:
                raise ValueError(f'Missing camera frames {sorted(missing-members.keys())}')
            for frame, member in sorted(members.items()):
                data = archive.read(member)
                with Image.open(io.BytesIO(data)) as image:
                    if image.size != tuple(size):
                        raise ValueError(f'Frame {frame} has size {image.size}, expected {size}')
                    image.verify()
                with atomic_file(output/f'frame_{frame:06d}.avif') as temp:
                    temp.write_bytes(data)
        return session.requested


def tracking(base, password, root, person, sequence, windows):
    prefix = Path(person)/'calibration'
    lens, _, lamps = (store_metadata(base, root, prefix/name) for name in CALIBRATION)
    if CAMERA not in lens['world_to_cam']:
        raise ValueError('No near-frontal camera calibration')
    mapping = store_metadata(base, root, Path(person)/'sequences'/sequence/'light_pattern_per_frame.json')
    size = capture_size(lens)
    rows = candidates(mapping, lamps['light_pattern'], windows)
    frames = sorted({f for row in rows for f in row['tracking']})
    transferred = extract(base, password, root, person, sequence, frames, size)
    print(f'{person} {sequence}: screened-frame inputs ready ({len(frames)} tracking frames, {transferred:,} archive bytes)', flush=True)
    return {'person': person, 'sequence': sequence, 'camera': CAMERA, 'size': list(size), 'candidates': rows,
            'tracking_frames': frames, 'archive_bytes': transferred}


def run_jobs(jobs):
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        pending = {person: workers.submit(call) for person, call in jobs.items()}
        for person, future in pending.items():
            try:
                results[person] = future.result()
            except requests.RequestException as exc:
                errors[person] = f'Release connection failed ({type(exc).__name__})'
            except (OSError, ValueError, RuntimeError) as exc:
                errors[person] = str(exc)
    return results, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('tracking', 'exposures'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--people', nargs='+')
    parser.add_argument('--additional', type=int, metavar='PEOPLE')
    parser.add_argument('--sequence', default='SEN-1')
    parser.add_argument('--windows', type=int, default=7)
    args = parser.parse_args()
    if args.windows < 1 or (args.additional is not None and (args.additional < 1 or args.people)):
        parser.error('Use a positive number of windows and choose specific or additional people')
    sys.path.append(str(PACKAGE.resolve()))
    base = getpass('Approved data URL: ').rstrip('/')
    u = urlsplit(base)
    if (u.scheme, u.netloc) != ('https', HOST) or not u.path or u.query or u.fragment:
        raise SystemExit('Unexpected release access URL')
    secret = getpass('ZIP password: ').encode()
    root = args.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.phase == 'tracking':
        try:
            cat = list(csv.DictReader(io.StringIO(get_metadata(base, 'metadata_sequences.csv').decode('utf-8-sig'))))
        except requests.RequestException as exc:
            raise SystemExit(f'Release catalog connection failed ({type(exc).__name__})') from None
        released = {r['ID'] for r in cat if r.get(args.sequence) in ('x','m') and r['ID']!='1001'}
        staging = root/f'tracking-{args.sequence}.json'
        initial = read_json(staging) if staging.is_file() else {'takes':{},'errors':{}}
        unused = released-initial['takes'].keys()-initial['errors'].keys()
        chosen = sorted(unused)[:args.additional] if args.additional else (args.people or sorted(released)[:5])
        jobs = {p: (lambda p=p: tracking(base, secret, root, p, args.sequence, args.windows))
                for p in chosen if p in released}
        results, errors = run_jobs(jobs)
        errors.update({p:'Requested sequence unavailable for a held-out check' for p in chosen if p not in released})
        write_json(staging, {'takes': {**initial['takes'], **results},
                              'errors': {**{p:e for p,e in initial['errors'].items() if p not in results}, **errors}})
    else:
        plans = read_json(root/'qualification.json')['included']
        def fetch(arrangement):
            return extract(base, secret, root, arrangement['person'], arrangement['sequence'],
                           [r['frame'] for r in arrangement['exposures']], arrangement['size'])

        jobs = {p: (lambda take=take: fetch(take)) for p, take in plans.items()}
        results, errors = run_jobs(jobs)
        write_json(root/'exposure-transfers.json', {'archive_bytes': results, 'errors': errors})
        print(f'Selected lamp exposures available for {len(results)} people', flush=True)
    if errors:
        print('Staging exclusions:', errors, flush=True)


if __name__ == '__main__':
    main()
