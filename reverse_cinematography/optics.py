"""Limbus geometry and visible corneal reflection in the camera coordinate frame."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label
from scipy.optimize import least_squares

from .io import linear_to_srgb
from .sphere import AXES, SHAPE, cells, unit

LIMBUS = 5.5
CURVATURE = 7.8
P = 1 - .5**2
LIMBUS_DEPTH = (CURVATURE - np.sqrt(CURVATURE**2 - P * LIMBUS**2)) / P


def polygon_mask(shape, points):
    image = Image.new("L", (shape[1], shape[0]))
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def sam_segmenter(config):
    backend = config["backend"]
    if backend == "manual":
        return None
    import torch

    if backend == "sam3":
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        device = config.get("device", "cuda")
        model = build_sam3_image_model(device=device, checkpoint_path=config["checkpoint"], load_from_HF=False)
        predictor = Sam3Processor(model, device=device, confidence_threshold=config.get("confidence", .5))

        @torch.inference_mode()
        def predict(rgb, eye):
            state = predictor.set_image(Image.fromarray(rgb))
            if "prompt_box" in eye:
                x0, y0, x1, y1 = eye["prompt_box"]
                h, w = rgb.shape[:2]
                box = [(x0 + x1) / (2 * w), (y0 + y1) / (2 * h), (x1 - x0) / w, (y1 - y0) / h]
                state = predictor.add_geometric_prompt(box=box, label=True, state=state)
            else:
                state = predictor.set_text_prompt(state=state, prompt="iris")
            return (state["masks_logits"].detach().cpu().numpy() - .5,
                    state["scores"].detach().cpu().numpy())

        return predict
    if backend == "sam2.1":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        predictor = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                                                config["checkpoint"], device=config.get("device", "cuda")))

        @torch.inference_mode()
        def predict(rgb, eye):
            h, w = rgb.shape[:2]
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(box=np.asarray(eye.get("prompt_box", [0, 0, w - 1, h - 1])),
                                                 multimask_output=True, return_logits=True)
            return masks, scores

        return predict
    raise ValueError(f"Unknown eye backend {backend!r}")


def ellipse(points, intrinsics, config):
    """Fit in focal-normalized camera coordinates, retaining native-pixel residuals."""
    if len(points) < 8:
        raise ValueError("fewer than eight limbus samples")
    principal = intrinsics[:2, 2]
    focal = intrinsics.diagonal()[:2]
    scale = float(np.sqrt(np.prod(focal)))
    xy = (points - principal) / focal * scale
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    radius = np.ptp(xy, axis=0).max() / 2
    if radius < config["min_radius_px"] * .5:
        raise ValueError("limbus too small")
    initial = np.r_[center, radius, radius * .9, 0.]

    def coordinates(params):
        x, y, a, b, theta = params
        c, s = np.cos(theta), np.sin(theta)
        return ((xy - [x, y]) @ [[c, -s], [s, c]]) / [a, b]

    def residual(params):
        return (np.linalg.norm(coordinates(params), axis=1) - 1) * min(params[2:4])

    limits = (np.r_[center - radius, radius * .28, radius * .28, -np.inf],
              np.r_[center + radius, radius * 1.8, radius * 1.8, np.inf])
    fit = least_squares(residual, initial, bounds=limits, loss="soft_l1",
                        f_scale=config["max_residual_px"] / 2, max_nfev=250).x
    inliers = abs(residual(fit)) <= config["max_residual_px"]
    if inliers.sum() < 8 or inliers.mean() < config["min_inlier_fraction"]:
        raise ValueError("insufficient limbus inliers")
    phi = np.arctan2(*coordinates(fit)[inliers, ::-1].T)
    phi = np.sort(phi)
    coverage = 1 - max(np.diff(np.r_[phi, phi[0] + 2 * np.pi])) / (2 * np.pi)
    if coverage < config["min_arc_fraction"]:
        raise ValueError("limbus arc too short")
    rms = np.sqrt(np.mean(residual(fit)[inliers] ** 2))
    x, y, a, b, theta = fit
    if b > a:
        a, b, theta = b, a, theta + np.pi / 2
    if a < config["min_radius_px"]:
        raise ValueError("limbus too small")
    tilt = np.arccos(b / a)
    if tilt > np.radians(config["max_tilt_deg"]):
        raise ValueError("limbus tilt exceeds the frontal cohort limit")
    z = LIMBUS * scale / a
    center3 = z * np.array([x / scale, y / scale, 1.])
    minor = np.array([-np.sin(theta), np.cos(theta)])
    return center3, minor, tilt, {"radius_px": float(a), "rms_px": float(rms), "arc": float(coverage),
                                  "tilt_deg": float(np.degrees(tilt))}


def gaze_axis(center, minor, tilt, eye, config):
    # Orthographic ellipse leaves two gaze directions. An annotation supplies
    # the projected direction of gaze in image coordinates, with +y down.
    options = np.c_[np.array([minor, -minor]) * np.sin(tilt), np.full(2, -np.cos(tilt))]
    if "gaze_xy" in eye:
        scores = options[:, :2] @ np.asarray(eye["gaze_xy"], dtype=float)
        if abs(scores[0] - scores[1]) > 1e-6 or tilt < 1e-6:
            return options[int(np.argmax(scores))]
    if np.degrees(tilt) <= config["frontal_tilt_deg"]:
        # The fixed frontal prior only resolves sign. Keep the fitted tilt.
        scores = options @ -unit(center)
        if abs(scores[0] - scores[1]) > 1e-6 or tilt < 1e-6:
            return options[int(np.argmax(scores))]
        if np.degrees(tilt) <= 2:
            return np.array([0., 0., -1.])
    raise ValueError("ambiguous gaze sign; supply a label-blind gaze_xy annotation")


def trace_reflection(rays, limbus_center, outward, *, front_hemisphere=True):
    """Return reflected directions, OpenCV camera intersections in mm, and validity."""
    inward = -outward
    apex = limbus_center - LIMBUS_DEPTH * inward
    offset = -apex
    ray_z = rays @ inward
    offset_z = offset @ inward
    a = np.sum(rays**2, axis=-1) + (P - 1) * ray_z**2
    b = 2 * (rays @ offset + (P - 1) * ray_z * offset_z - CURVATURE * ray_z)
    c = offset @ offset + (P - 1) * offset_z**2 - 2 * CURVATURE * offset_z
    discriminant = b**2 - 4 * a * c
    t = (-b - np.sqrt(np.maximum(discriminant, 0))) / (2 * a)
    hit = t[:, None] * rays
    surface = hit + offset
    height = surface @ inward
    normals = unit(surface + ((P - 1) * height - CURVATURE)[:, None] * inward)
    to_camera = -rays
    cosine = np.sum(normals * to_camera, axis=1)
    incident = (2 * normals * cosine[:, None] - to_camera) * AXES
    valid = ((discriminant >= 0) & (t > 0) & (height <= LIMBUS_DEPTH + 1e-6) & (cosine > 0))
    if front_hemisphere:
        valid &= incident[:, 2] >= 0
    return incident, hit, valid


def limbus_fov_rays(center, outward):
    """Back-trace the full visible ellipsoidal cap bounded by the limbus (IJCV §4.2)."""
    inward = -unit(outward)
    reference = np.eye(3)[np.argmin(np.abs(inward))]
    a = unit(np.cross(inward, reference))
    b = np.cross(inward, a)
    theta = np.linspace(0., 2*np.pi, 720, endpoint=False)
    radius = np.linspace(0., LIMBUS, 181)[:, None, None]
    radial = radius * (np.cos(theta)[:, None]*a + np.sin(theta)[:, None]*b)
    height = ((CURVATURE - np.sqrt(CURVATURE**2 - P*radius**2))/P)
    points = center + radial + (height-LIMBUS_DEPTH)*inward
    normal = unit(radial + (P*height-CURVATURE)*inward)
    to_camera = -unit(points)
    cosine = np.sum(normal*to_camera, axis=-1)
    reflected = 2*normal*cosine[..., None] - to_camera
    return reflected[cosine > 0.] * AXES


def reflect(rays, limbus_center, outward):
    """Intersect the ellipsoid front surface and back-trace mirror rays toward lights."""
    incident, _, valid = trace_reflection(rays, limbus_center, outward)
    return incident, valid


def native_samples(image, mask, origin, inverse_intrinsics, center, outward):
    """Keep each accepted native RGB sample with its pixel and physical ray."""
    y, x = np.nonzero(mask)
    pixels = np.c_[x, y] + origin
    rays = unit(np.c_[pixels, np.ones(len(pixels))] @ inverse_intrinsics.T)
    direction, hit, valid = trace_reflection(rays, center, outward)
    return {
        'image_pixels_xy': pixels[valid],
        'rgb': image[y[valid], x[valid]],
        'light_direction_camera': direction[valid].astype(np.float32),
        'reflection_point_opencv_mm': hit[valid].astype(np.float32),
    }


def project(image, mask, box, intrinsics, center, outward):
    y, x = np.nonzero(mask)
    pixels = np.stack([x + box[0], y + box[1], np.ones_like(x)], axis=-1)
    rays = unit(pixels @ np.linalg.inv(intrinsics).T)
    directions, valid = reflect(rays, center, outward)
    bins = cells(directions[valid])
    projected = np.zeros((*SHAPE, 3), dtype=np.float32)
    counts = np.zeros(SHAPE, dtype=np.int32)
    np.add.at(projected, bins, image[y[valid], x[valid]])
    np.add.at(counts, bins, 1)
    projected /= np.maximum(counts, 1)[..., None]
    return projected, counts > 0


def visible_boundary(mask, logits):
    # Estimate the side arcs, where iris ends at sclera. Horizontal lid
    # boundaries are excluded by taking the ends of the interior scanlines.
    y, x = np.nonzero(mask)
    if len(x) == 0:
        return np.empty((0, 2))
    height = y.max() - y.min()
    points = []
    for row in range(int(y.min() + .12 * height) + 1, int(y.max() - .12 * height) + 1):
        cols = np.flatnonzero(mask[row])
        if len(cols) > 2 and cols[0] > 0 and cols[-1] < mask.shape[1] - 1:
            for col, step in ((cols[0], -1), (cols[-1], 1)):
                inner, outer = logits[row, col], logits[row, col + step]
                fraction = inner / (inner - outer) if inner != outer else .5
                points.append([col + step * np.clip(fraction, 0, 1), row])
    return np.asarray(points).reshape(-1, 2)


def eye_observation(image, eye, intrinsics, config, predict):
    if "limbus" in eye and "visible" in eye:
        candidates = [(polygon_mask(image.shape[:2], eye["visible"]), np.asarray(eye["limbus"]))]
        method = "manual"
    elif predict is None:
        raise ValueError("manual visible polygon and limbus points missing")
    else:
        display = np.rint(linear_to_srgb(image) * 255).astype(np.uint8)
        logits, scores = predict(display, eye)
        candidates = []
        for index in np.argsort(-scores):
            margin = logits[index].reshape(image.shape[:2])
            mask = margin > 0
            components, count = label(mask)
            if count:
                sizes = np.bincount(components.ravel())[1:]
                mask = components == (1 + sizes.argmax())
                candidates.append((mask, visible_boundary(mask, margin)))
        method = config["backend"]

    box = eye["box"]
    problems = []
    for mask, limbus in candidates:
        try:
            if mask.sum() < config["min_visible_px"]:
                raise ValueError("visible iris too small")
            center, minor, tilt, stats = ellipse(limbus + box[:2], intrinsics, config)
            axis = gaze_axis(center, minor, tilt, eye, config)
            mapped, valid = project(image, mask, box, intrinsics, center, axis)
            if valid.sum() < config["min_cells"]:
                raise ValueError("too few measured hemisphere cells")
        except ValueError as error:
            problems.append(str(error))
            continue
        return mapped, valid, mask, {**stats, "pixels": int(mask.sum()), "method": method,
                                     "coverage": int(valid.sum()), "center_mm": center.tolist(),
                                     "gaze": axis.tolist(), "clipped_pixels": int(np.sum((image.max(axis=-1) >= 1) & mask))}
    raise ValueError(", ".join(dict.fromkeys(problems)) or "segmenter found no iris")


DEFAULT_FIT = {
    "backend": "manual", "min_radius_px": 7, "max_residual_px": 1.5,
    "min_inlier_fraction": .55, "min_arc_fraction": .45, "max_tilt_deg": 40,
    "frontal_tilt_deg": 12, "min_visible_px": 50, "min_cells": 8,
}
