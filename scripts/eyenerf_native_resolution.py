"""Audit native corneal rays and segmentation across a matched resolution sweep."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import label
import torch

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.optics import DEFAULT_FIT, ellipse, native_samples, polygon_mask, reflect
from reverse_cinematography.sphere import angular
from scripts.cornea_pose_calibration import camera_rays, pose_seeds


FACTORS = (1, 2, 4, 8)
FIT = dict(DEFAULT_FIT, max_tilt_deg=70.)
ROOT = Path('work/semester-project/native-cornea/eyenerf')


def ellipse_boundary(center, radii, angle):
    t = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    return np.c_[np.cos(t), np.sin(t)] * radii @ np.array([[c, s], [-s, c]]) + center


def metadata_pose(row):
    width, height, focal = row['width'], row['height'], row['focal']
    if focal is None or focal <= 0:
        raise ValueError('Missing positive EyeNeRF focal metadata')
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    cx, cy, rx, ry, angle = row['ellipse_params']
    position, minor, tilt, _ = ellipse(ellipse_boundary([cx, cy], [rx, ry], angle), intrinsics, FIT)
    return intrinsics, {'position': position, 'minor': minor, 'tilt': tilt}


def largest_component(mask):
    segments, count = label(mask)
    if not count:
        return mask
    sizes = np.bincount(segments.ravel())
    return segments == (sizes[1:].argmax() + 1)


def visible_sam31(image, boundary, model, propose):
    shape = np.array(image.shape[1::-1])
    lo, hi = boundary.min(axis=0), boundary.max(axis=0)
    box = np.clip(np.stack([lo, hi]), [0, 0], shape-1)
    center = box.mean(axis=0)
    margin = min(max((hi[0]-lo[0]) * .13, 2.), shape[0]/12.)
    neighbors = np.clip([lo[0]-margin, hi[0]+margin], 0, shape[0]-1)
    clicks = np.vstack([center, np.c_[neighbors, np.repeat(center[1], 2)]])
    mask = largest_component(propose(model, image, box, clicks, 'box_points') > 0)
    return mask, center


def mask_overlap(prediction, reference):
    return float(np.count_nonzero(prediction & reference) / np.count_nonzero(prediction | reference))


def ray_sensitivity(reference, origin, inverse, pose):
    y, x = np.nonzero(reference)
    native_pixels = np.c_[x, y] + origin
    step = max(1, len(x) // 5000)
    pixels = native_pixels[::step]
    central, valid = reflect(camera_rays(pixels, inverse), *pose)
    shifted = {}
    for factor in FACTORS:
        directions = []
        for offset in np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]) * factor:
            rays, accepted = reflect(camera_rays(pixels + offset, inverse), *pose)
            valid &= accepted
            directions.append(rays)
        shifted[factor] = directions
    original = central[valid]
    return {str(factor): float(np.median([angular(original, rays[valid]) for rays in values]))
            for factor, values in shifted.items()}, int(valid.sum())


def save_native_rays(path, mask, image, origin, intrinsics, inverse, pose):
    streams = native_samples(image, mask, origin, inverse, *pose)
    rgb = streams.pop('rgb')
    np.savez_compressed(path, **streams, rgb_uint16=rgb, intrinsics=intrinsics,
                        limbus_center_mm=pose[0], optical_axis_camera=pose[1], origin=origin)
    return {'rays_file': str(path), 'retained_rays': len(rgb), 'aperture_pixels': int(mask.sum())}


def measure_eye(rgb, row, root, cache, segment, sam, propose):
    intrinsics, geometry = metadata_pose(row)
    inverse = np.linalg.inv(intrinsics)
    position, axes = pose_seeds(geometry)
    pose = (position, axes[0])
    cx, cy, a, b, _ = row['ellipse_params']
    radius = max(a, b)
    origin = np.maximum(np.floor([cx - 2.1 * radius, cy - 1.65 * radius]).astype(int), 0)
    right, bottom = np.minimum(np.ceil([cx + 2.1 * radius, cy + 1.65 * radius]).astype(int),
                               rgb.shape[1::-1])
    left, top = origin
    image = rgb[top:bottom, left:right]
    native = cv2.imread(str(root / row['mask_path']), cv2.IMREAD_GRAYSCALE)
    if native is None or native.shape != rgb.shape[:2]:
        raise ValueError(f"EyeNeRF release mask does not match input {row['mask_path']}")
    reference = native[top:bottom, left:right] > 0
    if not reference.any():
        raise ValueError(f"Empty EyeNeRF mask in eye window in {row['mask_path']}")
    shifts, shift_points = ray_sensitivity(reference, origin, inverse, pose)
    model_image = (image >> 8).astype(np.uint8)
    native_h, native_w = model_image.shape[:2]
    observations = {}
    for factor in FACTORS:
        shape = round(native_w / factor), round(native_h / factor)
        scale = np.array([native_w, native_h]) / shape
        sample = model_image if factor == 1 else cv2.resize(model_image, shape, interpolation=cv2.INTER_AREA)
        labels, boundary = segment(sample)
        ellipse_mask = polygon_mask(labels.shape, boundary)
        semantic = labels > 0
        ellseg = largest_component(semantic & ellipse_mask)
        sam_mask, center = visible_sam31(sample, boundary, sam, propose)
        observed = {name: cv2.resize(mask.astype(np.uint8), (native_w, native_h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                    for name, mask in [('ellseg_visible', ellseg), ('sam31', sam_mask)]}
        center_native = (center + .5) * scale - .5 + origin
        ring_native = (boundary + .5) * scale - .5 + origin
        try:
            fitted_center, fitted_minor, fitted_tilt, _ = ellipse(ring_native, intrinsics, FIT)
        except ValueError:
            fitted_tilt = None
        observations[str(factor)] = {'one_pixel_ray_change_deg': shifts[str(factor)],
                                     'visible_mask_iou': {name: mask_overlap(mask, reference) for name, mask in observed.items()},
                                     'limbus_center_disagreement_native_px': float(np.linalg.norm(center_native - [cx, cy])),
                                     'estimated_tilt_deg': None if fitted_tilt is None else float(np.rad2deg(fitted_tilt))}
        if factor == 1:
            stem = f"{row['capture']}-{Path(row['mask_path']).stem}"
            observations['1']['release_geometry'] = save_native_rays(cache / f'{stem}-release.npz', reference,
                                                                     image, origin, intrinsics, inverse, pose)
            fitted_mask = sam_mask & ellipse_mask
            if fitted_tilt is not None and fitted_mask.any():
                fitted_eye = {'position': fitted_center, 'minor': fitted_minor, 'tilt': fitted_tilt}
                center_3d, axes = pose_seeds(fitted_eye)
                observations['1']['sam31_ellseg'] = save_native_rays(cache / f'{stem}-sam31.npz', fitted_mask,
                                                                    image, origin, intrinsics, inverse,
                                                                    (center_3d, axes[0]))
    return {'image': row['file_path'], 'mask': row['mask_path'], 'capture': row['capture'],
            'resolution': [rgb.shape[1], rgb.shape[0]], 'diameter_native_px': 2*radius,
            'sensitivity_samples': shift_points, 'estimate': observations}


def summarize(results):
    return {str(factor): {'eyes': len(results),
                          'median_iris_diameter_px': float(np.median([row['diameter_native_px'] / factor for row in results])),
                          'one_pixel_ray_change_median_deg': float(np.median([row['estimate'][str(factor)]['one_pixel_ray_change_deg']
                                                                            for row in results])),
                          'median_release_mask_iou': {model: float(np.median([row['estimate'][str(factor)]['visible_mask_iou'][model]
                                                                              for row in results]))
                                                      for model in ('ellseg_visible', 'sam31')}}
            for factor in FACTORS}


@torch.inference_mode()
def run(root, limit=None):
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg
    from split_sam31 import load_model, propose

    torch.set_num_threads(3)
    segment = load_ellseg()
    patcher, sam = load_model()
    cache = root / 'rays'
    cache.mkdir(exist_ok=True)
    grouped = defaultdict(list)
    selection = root / 'selection.json'
    for row in read_json(selection)['eyes']:
        grouped[row['file_path']].append(row)
    results = []
    for name, rows in list(grouped.items())[:limit]:
        bgr = cv2.imread(str(root / name), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.dtype != np.uint16 or bgr.shape != (rows[0]['height'], rows[0]['width'], 3):
            raise ValueError(f'Expected native 16-bit TIFF dimensions for {name}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results.extend(measure_eye(rgb, row, root, cache, segment, sam, propose) for row in rows)
        print(name, 'eyes processed', len(results), flush=True)
    report = {'selection_sha256': file_hash(selection), 'script_sha256': file_hash(__file__),
              'camera': 'released focal estimate, square pixels and centered principal point',
              'pose': 'release ellipse, frontal sign prior; camera coordinates only',
              'summary': summarize(results), 'eyes': results}
    write_json(root / 'native-resolution.json', report)
    print(report['summary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run(args.root, args.limit)
