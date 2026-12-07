"""Matched direction predictors with a learned gate on corneal evidence."""

import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .optics import LIMBUS, reflect
from .sphere import angles, unit


GRID = 48
FACE_SIZE = 96
CONDITIONS = ("face-only", "raw-eye", "corneal-rays", "shuffled-rays")
REGIMES = ("scratch", "frozen-pretrained")


def projector(iris, intrinsics, size):
    """Map the same native samples to image coordinates and reflected-ray bins."""
    x, y, radius = iris
    width, height = size
    x0, x1 = max(0, int(x - radius)), min(width, int(x + radius) + 2)
    y0, y1 = max(0, int(y - radius)), min(height, int(y + radius) + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    aperture = (xx - x)**2 + (yy - y)**2 <= radius**2
    xs, ys = xx[aperture], yy[aperture]
    inverse = np.linalg.inv(intrinsics)
    center = (inverse @ [x, y, 1.]) * LIMBUS * intrinsics[0, 0] / radius
    rays = unit(np.c_[xs, ys, np.ones_like(xs)] @ inverse.T)
    directions, valid = reflect(rays, center, -unit(center))
    azimuth, elevation = angles(directions[valid])
    projected = ((.5 - elevation / np.pi) * GRID, (.5 + azimuth / np.pi) * GRID)
    raw = ((.5 + (ys[valid] - y) / (2 * radius)) * GRID, (.5 + (xs[valid] - x) / (2 * radius)) * GRID)

    def bins(coords):
        row, col = np.clip(np.floor(coords).astype(int), 0, GRID - 1)
        return row * GRID + col

    return (x0, y0, x1, y1), (ys[valid] - y0, xs[valid] - x0), bins(raw), bins(projected)


def raster(intensity, contrast, indices):
    count = np.bincount(indices, minlength=GRID**2)
    valid = count > 0
    channels = [np.bincount(indices, weights=signal, minlength=GRID**2) / np.maximum(count, 1)
                for signal in (intensity, contrast)]
    return np.rint(np.stack([*channels, valid * 255], axis=-1)).astype(np.uint8).reshape(GRID, GRID, 3)


def inputs(portrait, projectors, iris_anchors, rng, reduction=1):
    gray = portrait.convert("L")
    face = gray.copy()
    eye_maps = [[], [], []]
    for (box, pixels, native_bins, ray_bins), (x, y, radius) in zip(projectors, iris_anchors, strict=True):
        crop = gray.crop(box)
        if reduction > 1:
            small = tuple(max(1, int(round(length / reduction))) for length in crop.size)
            crop = crop.resize(small, Image.Resampling.BOX).resize(crop.size, Image.Resampling.BILINEAR)
        image = np.asarray(crop, dtype=np.float32)
        highlight = np.maximum(image - gaussian_filter(image, 1.5), 0)
        raw = raster(image[pixels], highlight[pixels], native_bins)
        rays = raster(image[pixels], highlight[pixels], ray_bins)
        shuffled = rays.copy()
        mask = rays[..., 2] > 0
        shuffled[mask, :2] = shuffled[mask, :2][rng.permutation(np.count_nonzero(mask))]
        for maps, array in zip(eye_maps, (raw, rays, shuffled), strict=True):
            maps.append(array)
        rim = 1.8 * radius
        face.paste(0, (max(0, int(x - rim)), max(0, int(y - rim)), min(face.width, int(x + rim + 1)),
                       min(face.height, int(y + rim + 1))))
    masked = np.asarray(face.resize((FACE_SIZE, FACE_SIZE), Image.Resampling.LANCZOS).convert("RGB"))
    return masked, *(np.concatenate(maps, axis=-1) for maps in eye_maps)


class DirectionNet(nn.Module):
    """Predict from face structure and learn when the eye branch can shift it."""

    def __init__(self, regime):
        super().__init__()
        if regime not in REGIMES:
            raise ValueError(f"Unknown initialization regime {regime}")
        self.frozen = regime == "frozen-pretrained"
        self.face = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if self.frozen else None)
        self.face.fc = nn.Identity()
        self.face.requires_grad_(not self.frozen)
        self.eye = nn.Sequential(
            nn.Conv2d(6, 24, 5, stride=2, padding=2), nn.GroupNorm(6, 24), nn.ReLU(),
            nn.Conv2d(24, 36, 3, stride=2, padding=1), nn.GroupNorm(6, 36), nn.ReLU(),
            nn.Conv2d(36, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.ReLU(),
            nn.Flatten(), nn.Linear(48 * 6 * 6, 96), nn.ReLU(),
        )
        self.face_projection = nn.Sequential(nn.Linear(512, 96), nn.ReLU())
        self.base_direction = nn.Linear(96, 3)
        self.correction = nn.Sequential(nn.Linear(192, 96), nn.ReLU(), nn.Linear(96, 4))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.face.eval()
        return self

    def forward(self, face, eyes):
        portrait = self.face_projection(self.face((face - self.mean) / self.std)) if face is not None else None
        eye = self.eye(eyes)
        if portrait is None:
            portrait = torch.zeros_like(eye)
        correction = self.correction(torch.cat((portrait, eye), dim=1))
        support = (eyes[:, (2, 5)].amax(dim=(1, 2, 3)) > 0).to(correction.dtype)[:, None]
        blend = torch.sigmoid(correction[:, 3:]) * support
        return F.normalize(self.base_direction(portrait) + blend * correction[:, :3], dim=1)
