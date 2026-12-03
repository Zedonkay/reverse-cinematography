"""Index one native BecomingLit camera sequence with its released calibration."""

from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .io import file_hash, ident, read_json, write_json
from .optics import trace_reflection
from .sphere import AXES, angular, unit


RASTER = (3208, 2200)
FRAME_NAME = re.compile(r'(?:frame|image)_(\d+)\.avif')


def capture_size(calibration):
    parameters = calibration['cam_data']
    width, height = (float(parameters.get(key, fallback)) for key, fallback in zip(('width', 'height'), RASTER))
    if not all(np.isfinite(v) and v > 0 and v.is_integer() for v in (width, height)):
        raise ValueError('Expected positive integer dimensions in the camera calibration')
    return int(width), int(height)


def camera_geometry(calibration, camera):
    parameters = calibration['cam_data']
    fx, fy, cx, cy = (float(parameters[key]) for key in ('fx', 'fy', 'cx', 'cy'))
    transform = np.asarray(calibration['world_to_cam'][camera], dtype=float)
    if transform.shape == (3, 4):
        transform = np.vstack([transform, [0, 0, 0, 1]])
    if transform.shape != (4, 4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError('Expected a finite OpenCV world-to-camera transform')
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or np.linalg.det(rotation) <= 0:
        raise ValueError('Expected a proper camera rotation')
    width, height = capture_size(calibration)
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0 or not (0 <= cx < width and 0 <= cy < height):
        raise ValueError('Invalid intrinsics for the published native raster')
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), transform


def frames_in(path):
    frames = {}
    for file in path.iterdir():
        match = FRAME_NAME.fullmatch(file.name)
        if match and file.is_file():
            frame = int(match[1])
            if frame in frames:
                raise ValueError(f'More than one image for frame {frame} under {path}')
            frames[frame] = file
    if not frames:
        raise ValueError(f'No native AVIF frames under {path}')
    return frames


def index_frames(raw):
    pairs = raw.items() if isinstance(raw, dict) else raw
    result = {}
    for frame, pattern in pairs:
        number, value = int(frame), int(pattern)
        if number in result or number < 0 or value < 0:
            raise ValueError(f'Duplicate or invalid frame-to-light record {frame!r}')
        result[number] = value
    return result


def bracketing_frame_ids(frame, tracking):
    index = bisect_left(tracking, frame)
    if index == 0 or index == len(tracking):
        return None
    before, after = tracking[index - 1:index + 1]
    # In the release, a fully lit tracking image replaces every third frame.
    return (before, after) if after - before <= 3 else None


def calibrated_lamps(positions, count):
    if count < 1 or count >= len(positions):
        raise ValueError('Reserve at least one calibration and one test lamp')
    # Use lamp IDs so all repeated exposures of a lamp share their split in every camera.
    ordered = sorted(range(len(positions)), key=lambda i: sha256(f'becominglit-olat-v1/{i}'.encode()).digest())
    return sorted(ordered[:count])


def index_take(participant, sequence, camera, output, *, start=None, stop=None, calibration_count=8):
    """Freeze a native camera and frame roster before inspecting eye measurements."""
    participant = Path(participant).resolve()
    sequence, camera = ident(sequence), ident(camera)
    sequence_root = participant / 'sequences' / sequence
    metadata = {key: participant / 'calibration' / name for key, name in
                [('camera', 'camera_calibration.json'), ('light', 'light_pattern_metadata.json'),
                 ('color', 'color_calibration.json')]}
    metadata['frames'] = sequence_root / 'light_pattern_per_frame.json'
    inputs = {name: read_json(path) for name, path in metadata.items()}
    intrinsics, transform = camera_geometry(inputs['camera'], camera)
    size = capture_size(inputs['camera'])
    color = np.asarray(inputs['color'][camera], dtype=float)
    positions = np.asarray(inputs['light']['light_positions'], dtype=float)
    if color.shape != (3, 3) or not np.isfinite(color).all():
        raise ValueError('Expected a finite 3 × 3 color correction for this camera')
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError('Expected finite world-space lamp positions in meters')
    light_camera_mm = ((positions @ transform[:3, :3].T) + transform[:3, 3]) * 1000
    calibration = calibrated_lamps(positions, calibration_count)
    frames = frames_in(sequence_root / 'images' / f'cam_{camera}')
    mapping = index_frames(inputs['frames'])
    tracking = sorted(set(frame for frame, pattern in mapping.items() if pattern == 0).intersection(frames))
    rows, excluded = [], {'missing_tracking_pair': 0, 'other_light_patterns': 0}
    patterns = inputs['light']['light_pattern']
    for frame, pattern in sorted(mapping.items()):
        if frame not in frames or pattern == 0 or (start is not None and frame < start) or (stop is not None and frame >= stop):
            continue
        pulses = patterns[pattern]['light_index_durations']
        if len(pulses) != 1:
            excluded['other_light_patterns'] += 1
            continue
        light, duration = pulses[0]
        light, duration = int(light), float(duration)
        if not 0 <= light < len(light_camera_mm) or not np.isfinite(duration) or duration <= 0:
            raise ValueError(f'Invalid single-light pulse at frame {frame}')
        pair = bracketing_frame_ids(frame, tracking)
        if pair is None:
            excluded['missing_tracking_pair'] += 1
            continue
        rows.append({'frame': frame, 'image': str(frames[frame]), 'lamp': light, 'duration_us': duration,
                     'lamp_opencv_mm': light_camera_mm[light].tolist(), 'tracking_ids': list(pair),
                     'tracking_images': [str(frames[item]) for item in pair],
                     'split': 'calibration' if light in calibration else 'test'})
    if not rows or not any(row['split'] == 'test' for row in rows):
        raise ValueError('No scorable test OLAT frames with bracketing tracking frames in the selected interval')
    with Image.open(rows[0]['image']) as image:
        if image.size != size:
            raise ValueError(f'Expected released native image size {size}, got {image.size}')
    result = {'dataset': 'becominglit', 'participant': participant.name, 'sequence': sequence, 'camera': camera,
              'size': list(size), 'K': intrinsics.tolist(), 'world_to_cam_meters': transform.tolist(),
              'color_matrix': color.tolist(), 'calibration_lamps': calibration,
              'excluded_before_optics': excluded, 'input_sha256': {name: file_hash(path) for name, path in metadata.items()},
              'rows': rows}
    write_json(output, result)
    return result


def light_residual(pixel, inverse, center, axis, lamp_opencv_mm):
    """Compare the measured reflection with a finite lamp from the surface hit."""
    direction = unit(inverse @ np.r_[pixel, 1.])
    outgoing, hit, valid = trace_reflection(direction[None], center, np.asarray(axis, dtype=float))
    expected = unit((np.asarray(lamp_opencv_mm) - hit[0]) * AXES)
    return outgoing[0] - expected, bool(valid[0]), float(angular(outgoing[0], expected))
