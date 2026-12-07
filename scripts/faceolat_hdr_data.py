"""Make paired OLAT inputs and dense camera-frame HDR targets from verified Laval maps."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import file_hash, product, read_json, write_json
from reverse_cinematography.optics import limbus_fov_rays
from reverse_cinematography.sphere import AXES, RGB, unit, xyz
from scripts.faceolat_basis import OFFICIAL, SIZE, VIEWS, key
from scripts.faceolat_full import Basis, HDR, DATA
from scripts.faceolat_lighting import AMBIENT, included
from scripts.faceolat_recover import lamps_in_camera
from scripts.paper_scale_lightmatch_data import partition
from scripts.stage_laval_environments import resample_latlong

WIDTH, HEIGHT = 128, 64
YAWS = 4
INDEX = OFFICIAL/'relighting/voronoi_indices.exr'
METADATA = OFFICIAL/'relighting/lights/light_pattern_metadata.json'
BATCH = 256


def sphere_grid(height, width):
    az = ((np.arange(width)+.5)/width-.5)*2*np.pi
    el = (.5-(np.arange(height)+.5)/height)*np.pi
    return xyz(az[None], el[:, None]), np.broadcast_to(np.cos(el)[:, None], (height, width)).copy()


def corneal_support(eyes):
    """Common two-eye coverage in the camera's 360° equirectangular frame."""
    directions, _ = sphere_grid(2*HEIGHT, 2*WIDTH)
    queries = directions.reshape(-1, 3)
    maximum = np.zeros(len(queries), dtype=bool)
    native = np.zeros((HEIGHT, WIDTH), dtype=bool)
    # Oversample target cells and limit nearest-neighbor rasterization to a sub-cell tolerance.
    tolerance = 2*np.sin(np.deg2rad(.8)/2)
    for center, outward, rays in eyes:
        possible = cKDTree(limbus_fov_rays(center, outward))
        distance, _ = possible.query(queries, distance_upper_bound=tolerance, workers=2)
        maximum |= np.isfinite(distance)
        _, observed = stereo.raster_weights(stereo.spherical_coordinates(rays), (HEIGHT, WIDTH),
                                            (np.pi, np.pi/2), wrap=True)
        native |= observed
    coverage = maximum.reshape(HEIGHT, 2, WIDTH, 2).mean((1, 3)).astype(np.float32)
    return coverage, native & (coverage > 0.)


def take_support(folder):
    eyes = []
    for side in range(2):
        with np.load(folder/f'eye-{side}-native.npz') as native:
            eyes.append((native['center_mm'], native['outward'], native['rays']*AXES))
    return corneal_support(eyes)


def official_grid():
    indices = cv2.imread(str(INDEX), cv2.IMREAD_UNCHANGED)
    if indices is None or indices.shape != (512, 1024) or not np.array_equal(np.unique(indices), np.arange(331)):
        raise ValueError('Unexpected FaceOLAT panorama-to-lamp index map')
    return indices.astype(np.int32)


def make_catalog(output, catalogs):
    references = {(r['catalog'], r['member']): r for r in read_json(AMBIENT/'environments.json')}
    sources = []
    for group in catalogs:
        for raw in read_json(HDR/group/'environments.json'):
            reference = references[group, raw['member']]
            if reference['source_sha256'] != raw['source_sha256']:
                raise ValueError(f'Laval source checksum differs for {raw["member"]}')
            sources.append(dict(reference, cached=raw['path'], verified_hdr_sha256=raw['sha256']))
    if set(catalogs) == {'indoor', 'outdoor'} and len(sources) != len(references):
        raise ValueError('Verified and reference Laval inventories differ')
    spec = {'code': file_hash(__file__), 'index': file_hash(INDEX),
            'catalogs': {c: read_json(HDR/c/'provenance.json')['signature'] for c in catalogs},
            'splits': file_hash(AMBIENT/'environments.json'), 'width': WIDTH, 'height': HEIGHT, 'yaws': YAWS}
    with product(output, spec) as stage:
        if stage is None:
            return
        labels = official_grid()
        _, area = sphere_grid(*labels.shape)
        angle = area * (np.pi/labels.shape[0]) * (2*np.pi/labels.shape[1])
        maps = np.lib.format.open_memmap(stage/'maps.npy', mode='w+', dtype=np.float32,
                                        shape=(len(sources), YAWS, HEIGHT, WIDTH, 3))
        lamps = np.lib.format.open_memmap(stage/'lamps.npy', mode='w+', dtype=np.float32,
                                         shape=(len(sources), YAWS, 331, 3))
        for i, r in enumerate(sources):
            file = Path(r['cached'])
            if file_hash(file) != r['verified_hdr_sha256']:
                raise ValueError(f'Verified HDR cache hash differs for {file}')
            bgr = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.shape != (*labels.shape, 3) or not np.isfinite(bgr).all():
                raise ValueError(f'Invalid HDR cache raster {file}')
            radiance = np.maximum(bgr[..., ::-1], 0)
            scale = float(((radiance @ RGB)*angle).sum()/angle.sum())
            if scale <= 0:
                raise ValueError(f'No positive HDR luminance in {file}')
            radiance /= scale
            for yaw in range(YAWS):
                turned = np.roll(radiance, yaw*labels.shape[1]//YAWS, axis=1)
                for channel in range(3):
                    lamps[i, yaw, :, channel] = np.bincount(labels.ravel(),
                        weights=(turned[..., channel]*angle).ravel(), minlength=331)
                maps[i, yaw] = resample_latlong(turned, (WIDTH, HEIGHT))
            if (i+1) % 100 == 0:
                print(f'Integrated {i+1}/{len(sources)} dense HDR targets', flush=True)
        maps.flush()
        lamps.flush()
        write_json(stage/'rows.json', [dict(r, phase=p) for r, p in zip(sources, partition(sources), strict=True)])


class CameraProjection:
    def __init__(self):
        labels = official_grid()
        direction, area = sphere_grid(*labels.shape)
        self.rig = unit(np.stack([np.bincount(labels.ravel(), weights=(v*area).ravel(), minlength=331)
                                  for v in np.moveaxis(direction, -1, 0)], axis=-1))
        self.lamps = read_json(METADATA)
        self.directions = sphere_grid(HEIGHT, WIDTH)[0]

    def owner_transform(self, row):
        xml = OFFICIAL/'calibration/cameras'/f'{row["subject"]}.xml'
        rig_camera = lamps_in_camera(xml, row['camera'], self.lamps)
        middle = rig_camera.mean(axis=0)
        u, _, vt = np.linalg.svd(self.rig.T @ (unit(rig_camera-middle) * AXES))
        proper = np.diag([1., 1., np.linalg.det(u @ vt)])
        rotation = Rotation.from_matrix((u @ proper @ vt).T).as_rotvec()

        def residual(params):
            return (Rotation.from_rotvec(params[3:]).apply(self.rig)-
                    unit(rig_camera-params[:3])*AXES).ravel()

        fitted = least_squares(residual, np.r_[middle, rotation], loss='soft_l1', f_scale=.03)
        error = np.rad2deg(np.linalg.norm(residual(fitted.x).reshape(-1, 3), axis=-1))
        if np.median(error) > 2 or np.quantile(error, .9) > 6:
            raise ValueError(f'Panorama angular registration failed for {row["subject"]}, {row["camera"]}')
        rays = self.directions @ Rotation.from_rotvec(fitted.x[3:]).as_matrix()
        u = ((np.arctan2(rays[..., 0], rays[..., 2])/(2*np.pi)+.5)*WIDTH-.5) % WIDTH
        v = (.5-np.arcsin(rays[..., 1].clip(-1, 1))/np.pi)*HEIGHT-.5
        return (u+1).astype(np.float32), v.astype(np.float32)

    @staticmethod
    def sample(panorama, coordinates):
        wrapped = np.concatenate((panorama[:, -1:], panorama, panorama[:, :1]), axis=1)
        return cv2.remap(wrapped, *coordinates, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def cohort_for(data, smoke):
    if not smoke:
        return read_json(data/'first-cohort.json'), read_json(data/'identity-plan.json')['split']
    from scripts.faceolat_basis import ROOT
    roster = defaultdict(list)
    for f in sorted((ROOT/'bases').glob('*/take.json')):
        if (f.parent/'provenance.json').is_file():
            row = read_json(f)
            roster[row['subject']].append(row)
    people = [who for who, rows in roster.items() if any(r['primary'] for r in rows)][:8]
    split = {who: ('train' if i < 6 else 'val' if i == 6 else 'test') for i, who in enumerate(people)}
    return [r for person in people for r in roster[person]], split


def examples(output, catalog, data=DATA, smoke=False):
    roster, split = cohort_for(data, smoke)
    sources = read_json(catalog/'rows.json')
    exposure_count = {'train': 256 if smoke else 16384, 'val': 32 if smoke else 1024,
                      'test': 32 if smoke else 2048}
    planned = {key(r): r for r in included(roster, split)}
    folders = {name: data/'bases'/name for name in planned}
    folders = {k: p for k, p in folders.items() if (p/'provenance.json').is_file()}
    spec = {'code': file_hash(__file__), 'map_catalog': read_json(catalog/'provenance.json')['signature'],
            'bases': {k: read_json(p/'provenance.json')['signature'] for k, p in folders.items()}, 'split': split,
            'counts': exposure_count, 'index': file_hash(INDEX), 'light_metadata': file_hash(METADATA),
            'fov_optics': file_hash(limbus_fov_rays.__code__.co_filename)}
    with product(output, spec) as stage:
        if stage is None:
            return
        takes = {k: dict(read_json(p/'take.json'), primary=planned[k]['primary']) for k, p in folders.items()}
        missing = sorted({r['subject'] for r in roster} - {r['subject'] for r in takes.values()})
        if missing:
            print(f'No calibrated OLAT basis for {len(missing)} released subjects: {missing}', flush=True)
        write_json(stage/'coverage.json', {'missing_subjects': missing, 'included_takes': sorted(takes),
                                         'split': split, 'bases': {k: str(v) for k, v in folders.items()}})
        env = defaultdict(list)
        families = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(sources):
            env[r['phase']].append(i)
        for name, take in takes.items():
            families[split[take['subject']]][take['subject']].append(name)
        pairs = defaultdict(list)
        rng = np.random.default_rng(6218082)
        for phase, count in exposure_count.items():
            who = sorted(families[phase])
            if not who or not env[phase]:
                raise ValueError(f'No people or panoramas in {phase}')
            ordered = np.concatenate([rng.permutation(env[phase]) for _ in range((count-1)//len(env[phase])+1)])
            people = np.resize(rng.permutation(who), count)
            rng.shuffle(people)
            turn = rng.integers(YAWS, size=count)
            for i, (person, panorama, yaw) in enumerate(zip(people, ordered[:count], turn, strict=True)):
                for name in families[phase][person]:
                    pairs[name].append({'take': name, 'person': str(person), 'camera': takes[name]['camera'],
                                        'primary': takes[name]['primary'], 'phase': phase, 'panorama': int(panorama),
                                        'capture_key': sources[panorama]['capture_key'],
                                        'catalog': sources[panorama]['catalog'], 'yaw': int(yaw), 'pair': int(i)})
        scene_maps = np.load(catalog/'maps.npy', mmap_mode='r')
        scene_lamps = np.load(catalog/'lamps.npy', mmap_mode='r')
        count_rows = sum(map(len, pairs.values()))
        true_maps = np.lib.format.open_memmap(stage/'targets.npy', mode='w+', dtype=np.float32,
                                             shape=(count_rows, HEIGHT, WIDTH, 3))
        mapper = CameraProjection()
        rows, offset = [], 0
        (stage/'takes').mkdir()
        max_fov, native_fov = [], []
        _, solid_angle = sphere_grid(HEIGHT, WIDTH)
        for take_index, (name, group) in enumerate(pairs.items()):
            area_map = mapper.owner_transform(takes[name])
            coverage, observed = take_support(folders[name])
            if not coverage.any() or not observed.any():
                raise ValueError(f'Empty optical coverage for {name}')
            max_fov.append(coverage)
            native_fov.append(observed)
            maximum_fraction = float((coverage*solid_angle).sum()/solid_angle.sum())
            native_fraction = float((observed*solid_angle).sum()/solid_angle.sum())
            selection = np.array(takes[name]['lamps'])-1
            source_ids, yaws = zip(*[(r['panorama'], r['yaw']) for r in group])
            coefficients = np.asarray(scene_lamps[source_ids, yaws])
            weights = coefficients[:, selection, :]
            for j, pair in enumerate(group):
                pair['local'] = j
                pair['fov_index'] = take_index
                pair['max_fov_sphere_fraction'] = maximum_fraction
                pair['native_sphere_fraction'] = native_fraction
                pair['represented_energy'] = float((weights[j] @ RGB).sum()/(coefficients[j] @ RGB).sum())
                true_maps[offset+j] = mapper.sample(scene_maps[source_ids[j], yaws[j]], area_map)
            np.save(stage/'takes'/f'{name}.npy', weights)
            rows.extend(group)
            offset += len(group)
        true_maps.flush()
        np.save(stage/'max-fov.npy', np.stack(max_fov))
        np.save(stage/'native-fov.npy', np.stack(native_fov))
        write_json(stage/'rows.json', rows)
        print(f'Paired {len(rows):,} OLAT views and HDR targets across {len(takes)} calibrated takes', flush=True)


def load_view(basis, view):
    pixels, support = basis.read(view)
    capture = torch.from_numpy(pixels.copy()).cuda().permute(2, 0, 1).contiguous()
    where = None if support is None else torch.from_numpy(support).cuda()
    return capture, where


def render_view(view, light):
    capture, support = view
    image = (light @ capture).permute(1, 2, 0)
    if support is not None:
        filled = torch.zeros(image.shape[0], SIZE**2, 3, device='cuda', dtype=image.dtype)
        filled[:, support] = image
        image = filled
    return image.reshape(len(image), SIZE, SIZE, 3).float()
