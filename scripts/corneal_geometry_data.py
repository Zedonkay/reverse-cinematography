"""Render known scenes into native eye pixels, then recover the stereo RGB images."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.io import file_hash, product, write_json
from reverse_cinematography.sphere import unit

SIZE = 48
EXTENT = .61
SHAPE = (SIZE, SIZE)
TRAIN, VAL, TEST = 65536, 4096, 8192
MODES = ("left", "independent", "simple", "epipolar", "all")


@dataclass
class Rig:
    views: list
    projections: list
    center_dirs: np.ndarray
    origins: np.ndarray
    raster_maps: np.ndarray
    epipolar_rays: np.ndarray | None


def pixel_grid(size=SIZE):
    cells = (np.arange(size, dtype=np.float32) + .5) / size * 2 - 1
    return np.meshgrid(np.tan(EXTENT * cells), -np.tan(EXTENT * cells))


def rig_for(index, *, epipolar_rays=False, image_size=SIZE, focal_scale=1.):
    rng = np.random.default_rng([727, index])
    focal = rng.uniform(5100, 7800) * focal_scale
    depth = rng.uniform(675, 950)
    half = rng.uniform(27, 37)
    center = [rng.uniform(-10, 10), rng.uniform(-10, 10), depth]
    intrinsics = np.array([[focal, 0, 640], [0, focal, 480], [0, 0, 1.]])
    views, estimated_views = [], []
    for side in (-1, 1):
        position = np.asarray(center) + side * np.array([half, rng.uniform(-3.0, 3.0), rng.uniform(-9, 9)])
        gaze = unit([rng.uniform(-.11, .11), rng.uniform(-.12, .12), -1])
        xy = (intrinsics @ position)[:2] / position[2]
        r = focal * 5.5 / position[2]
        row, col = np.mgrid[-int(r)-2:int(r)+3, -int(r)-2:int(r)+3]
        lid = (row > (-.78 + rng.uniform(-.08, .04) + .12 * (col / r)**2) * r)
        lid &= row < (.81 - .10 * (col / r)**2) * r
        pixels = np.c_[col[lid], row[lid]] + np.rint(xy)
        view = stereo.trace(pixels, intrinsics, position, gaze)
        # Reconstruction receives a distinct calibration. Its error grows in
        # the held-out stress regimes while image formation stays unchanged.
        degrees = (0.35, 1.1, 2.25)[index % 3]
        perturbation = np.deg2rad(degrees) * rng.normal(size=2)
        estimated = stereo.trace(view.pixels, intrinsics, position + rng.normal(0, .28, 3),
                                 unit(gaze + np.r_[perturbation, 0.]))
        views.append(view)
        estimated_views.append(estimated)
    frame = stereo.stereo_frame(*estimated_views)
    middle, basis = frame
    world = stereo.stereo_frame(*views)
    true_middle, true_basis = world
    shape = (image_size, image_size)
    x, y = pixel_grid(image_size)
    center_dirs = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    eyes, projections, ray_maps, epipolar_maps = [], [], [], []
    for real, view in zip(views, estimated_views, strict=True):
        rgb_rays = real.directions[view.indices] @ true_basis.T
        origins = (real.points[view.indices] - true_middle) @ true_basis.T
        raw = real.pixels[view.indices] - real.pixels.mean(0)
        phi = np.arctan2(raw[:, 1], raw[:, 0])
        iris = np.clip(.34 + .12 * np.sin(phi * 31 + rng.uniform(0, np.pi)) + .08 * np.cos(phi * 63)
                       - .18 * (np.linalg.norm(raw, axis=1) < .29 * r), 0, 1)
        eyes.append((origins.astype(np.float32), rgb_rays.astype(np.float32), iris.astype(np.float32)))
        epipolar = stereo.epipolar_coordinates(view, frame)
        epipolar[view.directions @ basis[2] <= .03] = np.nan
        # Eq. 20 meridians are about half the scene-ray angular span for a
        # centered spherical mirror. Preserve a wider bound for tilted eyes.
        maps = [
            stereo.raster_weights(stereo.central_coordinates(view, frame), shape, (EXTENT, EXTENT)),
            stereo.raster_weights(epipolar, shape, (EXTENT, .50)),
        ]
        projections.append(maps)
        ray_maps.append((maps[0][0] @ ((view.points - middle) @ basis.T)).reshape(*shape, 3))
        if epipolar_rays:
            values = np.c_[(view.points - middle) @ basis.T, view.directions @ basis.T]
            epipolar_maps.append((maps[1][0] @ values).reshape(*shape, 6))
    # Express the virtual reference in the reconstruction's estimated frame.
    scene_dirs = center_dirs @ basis @ true_basis.T
    scene_origin = (middle - true_middle) @ true_basis.T
    positions = np.array([(v.center - middle) @ basis.T for v in estimated_views], dtype=np.float32)
    rays = np.asarray(epipolar_maps, dtype=np.float32) if epipolar_rays else None
    return Rig(eyes, projections, scene_dirs.astype(np.float32), positions,
               np.asarray(ray_maps, dtype=np.float32), rays), scene_origin.astype(np.float32)


def scenes(rng, count, harder):
    far = rng.uniform(1350, 3800, (count, 1)).astype(np.float32)
    near = rng.uniform(270, 1600, (count, 1)).astype(np.float32)
    foreground = np.c_[rng.uniform(-.40, .40, (count, 1)) * near,
                       rng.uniform(-.32, .32, (count, 1)) * near, near].astype(np.float32)
    disk = near * rng.uniform(.1, .29, (count, 1)).astype(np.float32)
    colors = rng.uniform(.13, .85, (count, 3, 3)).astype(np.float32)
    phases = rng.uniform(0, 2 * np.pi, (count, 1, 3)).astype(np.float32)
    frequencies = rng.uniform(.6, 1.8, (count, 1, 3)).astype(np.float32)
    slant = rng.uniform(-.48 if harder else -.30, .48 if harder else .30, (count, 1)).astype(np.float32)
    return far, foreground, disk, colors, phases, frequencies, slant


def raycast(origins, directions, scene):
    far, center, radius, colors, phases, freq, slant = scene
    x, y, z = directions.T
    ox, oy, oz = origins.T
    dz = np.maximum(z, .02)
    background = (far - oz - slant * ox) / np.maximum(dz + slant * x, .02)
    plane = (center[:, 2:3] - oz) / dz
    plane_x = (ox + plane * x - center[:, :1] + .55 * radius) / radius
    plane_y = (oy + plane * y - center[:, 1:2] - .22 * radius) / radius
    plane = np.where((abs(plane_x) < 1) & (abs(plane_y) < .68), plane, np.inf)
    delta = origins[None] - center[:, None] - radius[..., None] * np.array([.85, -.21, .32], dtype=np.float32)
    norm = np.sum(directions**2, axis=-1)
    dot = np.einsum("bni,ni->bn", delta, directions)
    discriminant = dot**2 - norm * (np.sum(delta**2, axis=-1) - radius**2)
    sphere = (-dot - np.sqrt(np.maximum(discriminant, 0))) / norm
    sphere = np.where((discriminant > 0) & (sphere > 0), sphere, np.inf)
    distances = np.stack([background, plane, sphere], axis=-1)
    surface = distances.argmin(axis=-1)
    distance = distances.min(axis=-1)
    xyz = origins[None] + distance[..., None] * directions[None]
    actual_depth = xyz[..., 2]
    xyz = xyz / (np.choose(surface, [far, center[:, 2:3], center[:, 2:3]])[..., None])
    # The same colored texture appears in each eye when it hits the same 3D point.
    phi = (xyz[..., :1] * np.array([34., 67., 115.], dtype=np.float32)
           + xyz[..., 1:2] * np.array([60., -95., 27.], dtype=np.float32)) * freq + phases
    psi = (xyz[..., :1] * np.array([-59., 21., 79.], dtype=np.float32)
           + xyz[..., 1:2] * np.array([15., 33., -108.], dtype=np.float32)) * freq - phases
    tex = .17 * np.sin(phi) + .10 * np.cos(psi) + .075 * np.sin(phi * .3 + psi * .5)
    rgb = np.clip(colors[np.arange(len(colors))[:, None], surface] + tex, .015, 1)
    return rgb, actual_depth, surface


def raster(rgb, mapping):
    weights, mask = mapping
    texture = np.ascontiguousarray(rgb.transpose(1, 0, 2)).reshape(rgb.shape[1], -1)
    image = (weights @ texture).reshape(*mask.shape, len(rgb), 3).transpose(2, 3, 0, 1)
    return np.concatenate([image, np.broadcast_to(mask, (len(rgb), 1, *mask.shape))], axis=1)


def render_batch(rng, rig, origin, count, split):
    shape = rig.raster_maps.shape[1:3]
    scene = scenes(rng, count, split == "test")
    # In the native image, iris texture and camera response are present before
    # either the independent or epipolar RGB reconstruction is made.
    channels = [[], []]
    mix = rng.uniform(.025, .30 if split == "test" else .21, (count, 1, 1)).astype(np.float32)
    exposure = rng.uniform(.72, 1.1, (count, 1, 1)).astype(np.float32)
    hue = rng.uniform(.60, 1, (count, 1, 3)).astype(np.float32)
    for (eye_origins, directions, iris), layouts in zip(rig.views, rig.projections, strict=True):
        rgb, _, _ = raycast(eye_origins, directions, scene)
        native = (rgb * (1 - mix) + mix * iris[None, :, None] * hue) * exposure
        native += rng.normal(0, .013, native.shape).astype(np.float32)
        native = np.round(255 * np.clip(native, 0, 1)) / 255
        for values, layout in zip(channels, layouts, strict=True):
            values.append(raster(native, layout))
    central, depth, surfaces = raycast(origin[None], rig.center_dirs, scene)
    depth = (depth - origin[2]) / rig.center_dirs[None, :, 2]
    packed = np.column_stack([*channels[0], *channels[1]])
    return (np.rint(packed * 255).astype(np.uint8),
            depth.reshape(-1, *shape).astype(np.float16),
            np.rint(central.reshape(-1, *shape, 3).transpose(0, 3, 1, 2) * 255).astype(np.uint8),
            surfaces.reshape(-1, *shape).astype(np.uint8))


def stage(root, counts):
    spec = {"code": file_hash(__file__), "geometry": file_hash(stereo.__file__),
            "grid": SHAPE, "extent_rad": EXTENT, "split_counts": counts,
            "target_origin": "Estimated stereo midpoint, depth along the stereo forward axis",
            "native_camera": "Exact ellipsoid, vertex-dependent reflection origin; independent fitting perturbation",
            "rgb_channels": ["left independent", "right independent", "left paper epipolar", "right paper epipolar"]}
    with product(root / "dataset", spec) as out:
        if out is None:
            return
        origins, maps = [], []
        for rig_index in range(32):
            rig, origin = rig_for(rig_index)
            origins.append(rig.origins)
            maps.append(rig.raster_maps)
        np.save(out / "eye_centers.npy", origins)
        np.save(out / "noncentral_origins.npy", maps)
        for phase, count, indices in zip(("train", "val", "test"), counts, (range(24), range(24, 28), range(28, 32)), strict=True):
            folder = out / phase
            folder.mkdir()
            shapes = ((count, 16, *SHAPE), (count, *SHAPE), (count, 3, *SHAPE), (count, *SHAPE), (count,))
            keys = ("rgb", "depth_mm", "novel_rgb", "surface_id", "rig")
            dtypes = (np.uint8, np.float16, np.uint8, np.uint8, np.uint8)
            arrays = [np.lib.format.open_memmap(folder / f"{k}.npy", "w+", dtype=d, shape=s)
                      for k, d, s in zip(keys, dtypes, shapes, strict=True)]
            rig_ids = np.resize(list(indices), count)
            arrays[-1][:] = rig_ids
            for rig_id in indices:
                rig, origin = rig_for(rig_id)
                ids = np.flatnonzero(rig_ids == rig_id)
                rng = np.random.default_rng([10542, rig_id])
                for sl in range(0, len(ids), 48):
                    batch = ids[sl:sl + 48]
                    for array, value in zip(arrays[:4], render_batch(rng, rig, origin, len(batch), phase), strict=True):
                        array[batch] = value
                print(f"{phase} rig {rig_id:02d}: {len(ids):,} exact scene renders", flush=True)
            for array in arrays:
                array.flush()
        write_json(out / "protocol.json", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--counts", nargs=3, type=int, default=(TRAIN, VAL, TEST))
    args = parser.parse_args()
    stage(args.root, args.counts)


if __name__ == "__main__":
    main()
