"""Find complete calibrated takes for people without a frontal archive candidate."""

from collections import defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import requests

from reverse_cinematography.io import read_json, write_json
from scripts.faceolat_basis import EXTRA, OFFICIAL, PRIMARY
from scripts.faceolat_native import EXPECTED_FRAMES, RemoteZip, archive_catalog, download_session, frame_entries, stage_frames


def camera_angles(xml):
    nodes = ET.parse(xml).getroot().findall('.//camera')
    forward = {n.attrib['label']: np.fromstring(n.findtext('transform'), sep=' ').reshape(4, 4)[:3, 2]
               for n in nodes if n.findtext('transform')}
    target = forward['Cam06'] if 'Cam06' in forward else forward.get('Cam07')
    return {name: -float(face @ target) if target is not None else 0. for name, face in forward.items()}


def main(username):
    primary = read_json(PRIMARY/'take-cohort.json')
    available = read_json(EXTRA/'view-cohort.json')
    path = PRIMARY/'recovered-primary.json'
    results = read_json(path) if path.is_file() else {}
    with download_session() as session:
        catalog = archive_catalog(session, username)
        for subject, prior in sorted(primary.items()):
            if prior['status'] == 'complete' or results.get(subject, {}).get('status') == 'complete':
                continue
            if any(v['status'] == 'complete' for v in available.get(subject, {}).values()):
                continue
            try:
                angles = camera_angles(OFFICIAL/'calibration/cameras'/f'{subject}.xml')
                with RemoteZip(session, catalog[subject], read_ahead=32 << 20) as remote, zipfile.ZipFile(remote) as archive:
                    groups = defaultdict(dict)
                    for camera, capture, index, member in frame_entries(archive, subject):
                        if camera in angles:
                            groups[camera, capture][index] = member
                    valid = [k for k, frames in groups.items() if EXPECTED_FRAMES <= frames.keys()]
                    if valid:
                        camera, capture = min(valid, key=lambda k: (k[1] != f'ID20{subject}', angles[k[0]], k))
                        folder = PRIMARY/subject/camera/capture
                        members = groups[camera, capture]
                        stage_frames(archive, members.values(), folder, label=f'{subject} {camera}: ')
                        results[subject] = {'subject': subject, 'camera': camera, 'capture': capture, 'primary': True,
                                            'status': 'complete', 'frames': len(members), 'source': str(folder),
                                            'training_only': subject == '060'}
                    else:
                        results[subject] = {'status': 'no complete calibrated view', 'candidate_takes': len(groups)}
            except (OSError, requests.RequestException, zipfile.BadZipFile) as exc:
                results[subject] = {'status': 'transfer error', 'error': str(exc)}
            write_json(path, results)
            print(f"{subject}: {results[subject]['status']}", flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
