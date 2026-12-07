"""Run the native corneal benchmark on an approved BecomingLit camera sequence."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography.becominglit import index_take, light_residual
from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import file_hash, product, read_json, write_json
from reverse_cinematography.optics import ellipse, native_samples, polygon_mask
from reverse_cinematography.sphere import unit
from scripts.cornea_pose_calibration import pose_seeds
from scripts.eyenerf_native_resolution import FIT, visible_sam31


def open_rgb(path, size):
    with Image.open(path) as image:
        if image.size != tuple(size):
            raise ValueError(f'Native image {path} does not match the calibration raster')
        return np.asarray(image.convert('RGB'))


def tracking_eye(image, candidate, intrinsics, segment, sam, propose):
    x0, y0, x1, y1 = candidate['box']
    if min(x1-x0, y1-y0) <= 8:
        return None
    crop = image[y0:y1, x0:x1]
    _, boundary = segment(crop)
    visible, center = visible_sam31(crop, boundary, sam, propose)
    mask = visible & polygon_mask(crop.shape[:2], boundary)
    if not mask.any():
        return None
    try:
        position, minor, tilt, _ = ellipse(boundary + [x0, y0], intrinsics, FIT)
    except ValueError:
        return None
    _, axes = pose_seeds({'position': position, 'minor': minor, 'tilt': tilt})
    return {'box': candidate['box'], 'mask': mask, 'pixel_center': center + [x0, y0],
            'position': position, 'axes': axes}


def interpolate_eye(before, after, weight, motion_limit):
    """Move the first aperture to the measured intermediate limbus location."""
    displacement = after['pixel_center'] - before['pixel_center']
    motion = float(np.linalg.norm(displacement))
    if motion > motion_limit:
        return None, motion
    sign = after['axes'] if before['axes'][0] @ after['axes'][0] >= before['axes'][0] @ after['axes'][1] else after['axes'][::-1]
    position = (1-weight) * before['position'] + weight * after['position']
    axes = unit((1-weight) * before['axes'] + weight * sign)
    h, w = before['mask'].shape
    warp = np.c_[np.eye(2), weight * displacement]
    mask = cv2.warpAffine(before['mask'].astype(np.uint8), warp, (w, h), flags=cv2.INTER_NEAREST) > 0
    return {'box': before['box'], 'mask': mask, 'position': position, 'axes': axes}, motion


def adjusted_pose(observation, offset, sign, intrinsics):
    position = observation['position']
    displacement = np.r_[offset[2:4] / np.diag(intrinsics)[:2] * position[2], 0.]
    center = position * np.exp(offset[4]) + displacement
    axis = Rotation.from_rotvec(np.r_[offset[:2], 0.]).apply(observation['axes'][sign])
    return center, axis


def refine(calibration, intrinsics, inverse):
    # Use each lamp once, favoring captures with less measured motion. Choice
    # of frames and fit uses reserved lamps only.
    unique = {}
    for row in sorted(calibration, key=lambda item: item['motion_px']):
        unique.setdefault(row['lamp'], row)
    if len(unique) < 4:
        return None
    bounds = np.array([.35, .35, 2.5, 2.5, .18])
    prior = np.array([.22, .22, 1.2, 1.2, .08])
    fits = []
    for sign in (0, 1):
        def residual(offset):
            values = []
            for row in unique.values():
                center, axis = adjusted_pose(row, offset, sign, intrinsics)
                delta, valid, _ = light_residual(row['pixel'], inverse, center, axis, row['lamp_opencv_mm'])
                values.extend([*delta, 0. if valid else .12])
            return np.r_[values, .08 * offset / prior]

        chosen = least_squares(residual, np.zeros(len(bounds)), bounds=(-bounds, bounds),
                               loss='soft_l1', f_scale=.07, max_nfev=150)
        fits.append((chosen.cost, sign, chosen.x))
    _, sign, offset = min(fits, key=lambda item: item[0])
    return {'sign': sign, 'offset': offset.tolist(), 'lamp_ids': sorted(unique)}


def score(observations, intrinsics):
    inverse = np.linalg.inv(intrinsics)
    groups = defaultdict(list)
    for row in observations:
        if row['split'] == 'calibration' and row.get('pixel') is not None:
            groups[row['eye']].append(row)
    fits = {name: refine(rows, intrinsics, inverse) for name, rows in groups.items()}
    rows = []
    for observation in observations:
        if observation['split'] != 'test':
            continue
        row = {key: value for key, value in observation.items() if key not in {'position', 'axes'}}
        row['error_deg'] = {}
        if row.get('pixel') is not None:
            models = {'tracking_pose': (observation['position'], observation['axes'][0])}
            fit = fits.get(row['eye'])
            if fit is not None:
                models['personally_calibrated'] = adjusted_pose(observation, np.asarray(fit['offset']), fit['sign'], intrinsics)
            for name, (center, axis) in models.items():
                _, valid, error = light_residual(row['pixel'], inverse, center, axis, row['lamp_opencv_mm'])
                if valid:
                    row['error_deg'][name] = error
        rows.append(row)
    names = ('tracking_pose', 'personally_calibrated')
    shared = [row for row in rows if all(name in row['error_deg'] for name in names)]
    metrics = {}
    for name in names:
        errors = [row['error_deg'][name] for row in rows if name in row['error_deg']]
        matched = [row['error_deg'][name] for row in shared]
        metrics[name] = {'accepted': len(errors), 'median_deg': float(np.median(errors)) if errors else None,
                         'matched_median_deg': float(np.median(matched)) if matched else None}
    return {'test_eye_frames': len(rows), 'shared_accepted': len(shared), 'metrics': metrics, 'test_rows': rows,
            'test_status': dict(Counter(row['status'] for row in rows)), 'personal_fits': fits}


@torch.inference_mode()
def measure(plan, output, max_motion, export_rays):
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    import mediapipe as mp
    from split_limbus_models import load_ellseg
    from split_measured_pilot import find_eyes
    from split_sam31 import load_model, propose

    torch.set_num_threads(3)
    segment = load_ellseg()
    patcher, model = load_model()
    intrinsics = np.asarray(plan['K'])
    inverse = np.linalg.inv(intrinsics)
    if export_rays:
        (output / 'rays').mkdir()
    observations = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1) as mesh:
        @lru_cache(maxsize=8)
        def tracking(path):
            image = open_rgb(path, plan['size'])
            _, eyes = find_eyes(image, mesh)
            return {name: tracking_eye(image, candidate, intrinsics, segment, model, propose)
                    for name, candidate in eyes.items()}

        for index, row in enumerate(plan['rows'], 1):
            image = open_rgb(row['image'], plan['size'])
            before, after = map(tracking, row['tracking_images'])
            first, last = row['tracking_ids']
            weight = (row['frame'] - first) / (last - first)
            for name in ('image-left', 'image-right'):
                observation = {key: row[key] for key in ('frame', 'lamp', 'split', 'lamp_opencv_mm')}
                observation.update(eye=name, status='missing tracking eye')
                observations.append(observation)
                if before.get(name) is None or after.get(name) is None:
                    continue
                eye, motion = interpolate_eye(before[name], after[name], weight, max_motion)
                observation.update(motion_px=motion, status='motion above limit')
                if eye is None:
                    continue
                x0, y0, x1, y1 = eye['box']
                pixels = image[y0:y1, x0:x1]
                observation.update(position=eye['position'], axes=eye['axes'], status='no detected glint')
                if export_rays:
                    samples = native_samples(pixels, eye['mask'], [x0, y0], inverse, eye['position'], eye['axes'][0])
                    path = Path('rays') / f"{row['frame']:06d}-{name}.npz"
                    np.savez_compressed(output / path, **samples)
                    observation['ray_file'] = str(path)
                glint = strongest_glint(pixels.astype(np.float32) / 255., eye['mask'])
                if glint is not None:
                    pixel, contrast = glint
                    observation.update(pixel=(pixel + [x0, y0]).tolist(), contrast=contrast, status='glint detected')
            if index % 20 == 0 or index == len(plan['rows']):
                print(f"Processed {index}/{len(plan['rows'])} OLAT frames", flush=True)
    return score(observations, intrinsics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    index = commands.add_parser('index')
    index.add_argument('participant_directory', type=Path)
    index.add_argument('sequence')
    index.add_argument('camera')
    index.add_argument('output', type=Path)
    index.add_argument('--start', type=int)
    index.add_argument('--stop', type=int)
    index.add_argument('--calibration-lamps', default=8, type=int)
    run = commands.add_parser('score')
    run.add_argument('plan', type=Path)
    run.add_argument('output', type=Path)
    run.add_argument('--max-motion-px', type=float, default=2.)
    run.add_argument('--export-rays', action='store_true')
    args = parser.parse_args()
    if args.command == 'index':
        plan = index_take(args.participant_directory, args.sequence, args.camera, args.output,
                          start=args.start, stop=args.stop, calibration_count=args.calibration_lamps)
        print(dict(Counter(row['split'] for row in plan['rows'])), plan['excluded_before_optics'])
        return
    if not np.isfinite(args.max_motion_px) or args.max_motion_px < 0:
        parser.error('--max-motion-px must be finite and nonnegative')
    plan = read_json(args.plan)
    sources = {path for row in plan['rows'] for path in (row['image'], *row['tracking_images'])}
    spec = {'plan_sha256': file_hash(args.plan), 'implementation_sha256': file_hash(__file__),
            'maximum_tracking_motion_px': args.max_motion_px, 'export_rays': args.export_rays,
            'frame_sha256': {path: file_hash(Path(path)) for path in sorted(sources)}}
    with product(args.output, spec) as target:
        if target is not None:
            scorecard = measure(plan, target, args.max_motion_px, args.export_rays)
            write_json(target / 'report.json', scorecard)
    print(read_json(args.output / 'report.json')['metrics'])


if __name__ == '__main__':
    main()
