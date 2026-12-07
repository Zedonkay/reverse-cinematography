"""Build tracked, native corneal and portrait OLAT bases for FaceOLAT lighting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.glints import strongest_glint
from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from reverse_cinematography.optics import trace_reflection
from reverse_cinematography.sphere import AXES, RGB, unit
from scripts.corneal_hires_lightmatch_data import SIZE, letterbox
from scripts.faceolat_recover import EYES, fit_eye, intrinsics, lamps_in_camera, undistort


ROOT = Path('/data/ishayu/datasets/faceolat-lighting')
PRIMARY = Path('/data/ishayu/datasets/faceolat-native')
EXTRA = Path('work/faceolat/extra-native')
OFFICIAL = Path('work/faceolat/official-tools')
VIEWS = ('portrait', 'left', 'right', 'simple-left', 'simple-right', 'epipolar-left', 'epipolar-right', 'matched-right')
GAMMA = 2.2


def cohort():
    first = read_json(PRIMARY / 'take-cohort.json')
    extra = read_json(EXTRA / 'view-cohort.json')
    return [dict(row, source=str((root / row['path']).resolve()), primary=(root == PRIMARY))
            for root, rows in ((PRIMARY, first.values()), (EXTRA, (r for person in extra.values() for r in person.values())))
            for row in rows if row['status'] == 'complete']


def key(row):
    return f"{row['subject']}-{row['camera']}-{row['capture']}"


def load_frame(folder, capture, index, size):
    with Image.open(folder / f'{capture}.{index:06d}.avif') as image:
        if image.size != size:
            raise ValueError(f'Unexpected native raster for {capture}, frame {index}')
        return np.asarray(image.convert('RGB'))


def expanded_box(points, margin, size):
    low, high = points.min(0), points.max(0)
    pad = margin * (high - low)
    return np.maximum(np.floor(low - pad), 0).astype(int), np.minimum(np.ceil(high + pad), size).astype(int)


def crop(image, box):
    (x, y), (ex, ey) = box
    return image[y:ey, x:ex]


def image_regions(reference, landmarks, eyes, size):
    oval = sorted({i for edge in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for i in edge})
    boxes = [expanded_box(landmarks[oval], .10, size)]
    boxes.extend(expanded_box(raw, .18, size) for _, raw, _ in eyes)
    grids = []
    for box in boxes:
        gray = cv2.cvtColor(crop(reference, box), cv2.COLOR_RGB2GRAY).astype(np.float32)
        window = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
        grids.append((gray, window))
    return boxes, grids


def shifts_at_anchors(frames, all_light, boxes, grids):
    offsets = []
    peaks = []
    for idx in all_light:
        image = frames(idx)
        found = [cv2.phaseCorrelate(template.copy(), cv2.cvtColor(crop(image, box), cv2.COLOR_RGB2GRAY)
                                    .astype(np.float32), window)
                 for box, (template, window) in zip(boxes, grids, strict=True)]
        offsets.append([shift for shift, _ in found])
        peaks.append([peak for _, peak in found])
    offsets = np.asarray(offsets)
    peaks = np.asarray(peaks)
    for i in range(len(boxes)):
        width = min(boxes[i][1] - boxes[i][0])
        good = (peaks[:, i] > .10) & (np.linalg.norm(offsets[:, i], axis=1) < width / 4)
        good[0] = True
        offsets[0, i] = 0
        for j in range(2):
            offsets[:, i, j] = np.interp(all_light, np.asarray(all_light)[good], offsets[good, i, j])
    return offsets, peaks


def sample_pixels(image, pixels, offset):
    x, y = (pixels + offset).astype(np.float32).T
    chunks = [cv2.remap(image, x[i:i+16384][None], y[i:i+16384][None], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)[0] for i in range(0, len(x), 16384)]
    return np.concatenate(chunks)


def calibrate_axis(view, observations, matrix, distortion):
    if len(observations) < 8:
        return view.outward, 'limbus prior'
    pixels = undistort(np.stack([row[0] for row in observations]), matrix, distortion)
    rays = unit(np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(matrix).T)
    lamps = np.stack([row[1] for row in observations])
    confidence = np.asarray([row[2] for row in observations])
    weight = np.sqrt(np.clip(confidence / np.median(confidence), .25, 2.))[:, None]

    def fit(axis):
        def residual(params):
            outward = Rotation.from_rotvec([*params, 0.]).apply(axis)
            directions, hits, valid = trace_reflection(rays, view.center, outward, front_hemisphere=False)
            expected = unit(lamps - hits)
            return np.r_[((directions * AXES - expected) * weight).ravel(), .3 * (~valid), params * .15]

        result = least_squares(residual, [0., 0.], bounds=(-.44, .44), loss='soft_l1', f_scale=.10)
        return result.cost, Rotation.from_rotvec([*result.x, 0.]).apply(axis)

    _, axis = min((fit(view.outward), fit(view.outward * [-1, -1, 1])), key=lambda option: option[0])
    return axis, 'reserved lamps'


def chart_mappings(views, samples, size=SIZE):
    frame = stereo.stereo_frame(*views)
    shape = (size, size)
    mappings = [[
        stereo.raster_weights(stereo.spherical_coordinates(view.directions * AXES), shape, (np.pi, np.pi/2), wrap=True),
        stereo.raster_weights(stereo.central_coordinates(view, frame, 1000.), shape, (np.pi/2, np.pi/2)),
        stereo.raster_weights(stereo.epipolar_coordinates(view, frame), shape, (np.pi/2, np.pi/2)),
    ] for view in views]
    epi = [(m[2][0] @ rgb).reshape(size, size, 3) for m, rgb in zip(mappings, samples, strict=True)]
    masks = [m[2][1] for m in mappings]
    max_shift = max(1, round(32 * size/SIZE))
    forward, _, valid = stereo.correspond(epi[0] @ RGB, epi[1] @ RGB, *masks, max_shift)
    backward, _, reverse = stereo.correspond(epi[1] @ RGB, epi[0] @ RGB, *masks[::-1], max_shift)
    columns = np.clip(np.arange(size) + forward, 0, size-1)
    valid &= np.take_along_axis(reverse, columns, axis=1)
    valid &= abs(forward + np.take_along_axis(backward, columns, axis=1)) <= 1
    return mappings, columns, valid


def stage_take(row, output, mesh, segment, workers, compact=False):
    folder = Path(row['source'])
    subject, camera, capture = (row[k] for k in ('subject', 'camera', 'capture'))
    xml = OFFICIAL / 'calibration/cameras' / f'{subject}.xml'
    light = OFFICIAL / 'relighting/lights'
    pattern_path, metadata_path = (light / name for name in ('light_pattern_per_frame.json', 'light_pattern_metadata.json'))
    pattern = read_json(pattern_path)
    spec = {'code': file_hash(__file__), 'camera_xml': file_hash(xml), 'frame_map': file_hash(pattern_path),
            'lamp_rig': file_hash(metadata_path), 'source': row, 'image_grid': SIZE, 'views': list(VIEWS)}
    if compact:
        spec['storage'] = 'float16 radiance over measured chart support'
    with product(output, spec) as stage:
        if stage is None:
            return
        matrix, distortion, size = intrinsics(xml, camera)
        lamp_xyz = lamps_in_camera(xml, camera, read_json(metadata_path))

        def frames(frame):
            return load_frame(folder, capture, frame, size)

        reference = frames(0)
        proxy = cv2.resize(reference, tuple(round(v*1024/max(size)) for v in size), interpolation=cv2.INTER_AREA)
        faces = mesh.process(proxy).multi_face_landmarks
        if not faces:
            raise ValueError('No visible face in the all-light reference')
        landmarks = np.asarray([(p.x*size[0], p.y*size[1]) for p in faces[0].landmark])
        eyes = sorted((fit_eye(reference, landmarks, *eye, matrix, distortion, segment, True) for eye in EYES),
                      key=lambda eye: eye[0].center[0])
        boxes, grids = image_regions(reference, landmarks, eyes, size)
        anchors = [frame for frame, lamp in pattern if lamp == 0]
        motion, peaks = shifts_at_anchors(frames, anchors, boxes, grids)

        def offset(frame, region):
            return np.array([np.interp(frame, anchors, motion[:, region, axis]) for axis in range(2)])

        # The same globally reserved lamp IDs are removed from both model training and test captures.
        reserved = set(sorted(range(1, 332), key=lambda j: sha256(f'faceolat-cal-v1/{j}'.encode()).digest())[:96])
        observed = [[], []]
        native_masks = []
        for (_, raw, _), box in zip(eyes, boxes[1:], strict=True):
            relative = raw - box[0]
            mask = np.zeros(tuple((box[1] - box[0])[::-1]), bool)
            mask[relative[:, 1], relative[:, 0]] = True
            native_masks.append(mask)
        with ThreadPoolExecutor(workers) as pool:
            cal_rows = [(frame, lamp) for frame, lamp in pattern if lamp in reserved]
            for (frame, lamp), image in zip(cal_rows, bounded_frames(pool, frames, cal_rows, workers), strict=True):
                for i, (box, mask) in enumerate(zip(boxes[1:], native_masks, strict=True)):
                    (x, y), (ex, ey) = box
                    cy, cx = np.mgrid[y:ey, x:ex]
                    patch = sample_pixels(image, np.c_[cx.ravel(), cy.ravel()], offset(frame, i + 1)).reshape(*mask.shape, 3)
                    peak = strongest_glint((patch.astype(np.float32)/255)**GAMMA, mask)
                    if peak is not None:
                        at, contrast = peak
                        observed[i].append((at + box[0], lamp_xyz[lamp-1], contrast))

            views, pixels, fitted = [], [], []
            for (view, raw, stats), glints in zip(eyes, observed, strict=True):
                axis, method = calibrate_axis(view, glints, matrix, distortion)
                traced = stereo.trace(undistort(raw, matrix, distortion), matrix, view.center, axis)
                if not len(traced.points):
                    raise ValueError('Eye calibration left no native pixel support')
                views.append(traced)
                pixels.append(raw[traced.indices])
                fitted.append(dict(stats, pose_source=method, calibration_glints=len(glints), samples=len(traced.points)))
            lut = (np.arange(256, dtype=np.float32)/255)**GAMMA
            mappings, columns, valid = chart_mappings(views, [lut[reference[xy[:, 1], xy[:, 0]]] for xy in pixels])

            measured = [(frame, lamp) for frame, lamp in pattern if lamp and lamp not in reserved]
            if compact:
                supports = [np.arange(SIZE**2)]
                for mode in range(3):
                    supports.extend(np.flatnonzero(maps[mode][1]) for maps in mappings)
                supports.append(np.flatnonzero(valid))
                supports = [s if len(s) else np.array([0]) for s in supports]
                tables = [np.lib.format.open_memmap(stage/f'view-{i}.npy', mode='w+', dtype=np.float16,
                                                   shape=(len(measured), len(s), 3)) for i, s in enumerate(supports)]
                np.savez(stage/'support.npz', **{str(i): s for i, s in enumerate(supports)})
            else:
                basis = np.lib.format.open_memmap(stage/'basis.npy', mode='w+', dtype=np.float16,
                                                  shape=(len(measured), len(VIEWS), SIZE, SIZE, 3))
            raw_rgb = [np.empty((len(measured), len(xy), 3), dtype=np.uint8) for xy in pixels]
            for k, ((frame, _), image) in enumerate(zip(measured, bounded_frames(pool, frames, measured, workers), strict=True)):
                moved = np.rint(offset(frame, 0)).astype(int)
                face = (np.clip(boxes[0][0]+moved, 0, size), np.clip(boxes[0][1]+moved, 0, size))
                images = [letterbox(lut[crop(image, face)])] + [None]*7
                for i, (xy, maps) in enumerate(zip(pixels, mappings, strict=True)):
                    sample = sample_pixels(image, xy, offset(frame, i+1))
                    raw_rgb[i][k] = sample
                    for j, (projection, _) in enumerate(maps):
                        images[1 + i + 2*j] = (projection @ lut[sample]).reshape(SIZE, SIZE, 3)
                images[7] = np.take_along_axis(images[6], columns[..., None], axis=1) * valid[..., None]
                if compact:
                    for table, support, rendered in zip(tables, supports, images, strict=True):
                        table[k] = rendered.reshape(-1, 3)[support]
                else:
                    basis[k] = np.asarray(images)
        for table in tables if compact else [basis]:
            table.flush()
        for i, (view, xy) in enumerate(zip(views, pixels, strict=True)):
            np.savez_compressed(stage / f'eye-{i}-native.npz', rgb=raw_rgb[i], pixels=xy, rays=view.directions,
                                surface_mm=view.points, center_mm=view.center, outward=view.outward)
        lamps = [i for _, i in measured]
        directions = unit(lamp_xyz[np.asarray(lamps)-1] - np.mean([v.center for v in views], axis=0)) * AXES
        np.save(stage / 'directions.npy', directions.astype(np.float32))
        write_json(stage / 'take.json', dict(row, frames=[i for i, _ in measured], lamps=lamps, eyes=fitted,
                                            matched_pixels=int(valid.sum()), calibration_lamps=sorted(reserved),
                                            max_motion_px=float(np.linalg.norm(motion, axis=2).max()),
                                            median_tracking_peak=float(np.median(peaks))))


def bounded_frames(pool, decoder, rows, workers):
    for start in range(0, len(rows), workers):
        yield from pool.map(decoder, (frame for frame, _ in rows[start:start+workers]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = read_json(args.snapshot) if args.snapshot is not None and args.snapshot.exists() else cohort()
    rows = sorted(rows, key=lambda row: (not row['primary'], key(row)))[:args.limit]
    with workspace_lock(args.root / 'bases'):
        if args.snapshot is not None and not args.snapshot.exists():
            write_json(args.snapshot, rows)
        with torch.inference_mode(), mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                                                     max_num_faces=1) as mesh:
            segment = load_ellseg()
            errors = {}
            for row in rows:
                name = key(row)
                try:
                    stage_take(row, args.root / 'bases' / name, mesh, segment, args.workers)
                except (OSError, ValueError, RuntimeError) as exc:
                    errors[name] = str(exc)
                    print(f'{name}: {exc}', flush=True)
                else:
                    print(f'{name}: complete lighting basis', flush=True)
            write_json(args.root / 'basis-errors.json', errors)


if __name__ == '__main__':
    main()
