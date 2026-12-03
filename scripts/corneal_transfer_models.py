"""Architectures shared between random and ImageNet-initialized corneal experiments."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from scripts import corneal_geometry_train as geometry
from scripts import corneal_source_scale_train as source

INIT = ("scratch", "base")
STEREO = ("portrait", *source.STEREO_MODES)
JOINT = ("portrait", "images", "portrait-all", "portrait-all-misaligned")
GEOMETRY = (*geometry.MODES, "all-calibration-aug")


@lru_cache(maxsize=1)
def base_weights():
    return ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)


class ResNet(nn.Module):
    def __init__(self, full):
        super().__init__()
        model = resnet18(weights=None)
        names = ["conv1", "bn1", "relu", "layer1", "layer2"]
        if full:
            names += ["maxpool", "layer3", "layer4"]
        for name in names:
            self.add_module(name, getattr(model, name))
        self.full = full
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)

    def initialize_base(self):
        weights = base_weights()
        state = self.state_dict()
        for name in state:
            if name in weights or not name.endswith("num_batches_tracked"):
                state[name] = weights[name]
        self.load_state_dict(state)

    def forward(self, image):
        x = (image - self.mean) / self.std
        x = self.relu(self.bn1(self.conv1(x.contiguous(memory_format=torch.channels_last))))
        if self.full:
            x = self.maxpool(x)
        middle = self.layer1(x)
        low = self.layer2(middle)
        if self.full:
            return self.layer4(self.layer3(low))
        return middle, low


def input_adapter(channels, rgb_offsets):
    projection = nn.Conv2d(channels, 3, 1, bias=False)
    with torch.no_grad():
        projection.weight.zero_()
        for offset in rgb_offsets:
            for channel in range(3):
                projection.weight[channel, offset + channel, 0, 0] = 1 / len(rgb_offsets)
    return projection


class EyeTokens(nn.Module):
    def __init__(self, channels, rgb_offsets):
        super().__init__()
        self.adapter = input_adapter(channels, rgb_offsets)
        self.trunk = ResNet(full=False)
        self.raw_features = nn.Conv2d(channels, 32, 4, stride=4)
        self.tokens = nn.Conv2d(160, source.WIDTH, 1)
        self.position = nn.Parameter(torch.randn(1, 64, source.WIDTH) * .025)

    def forward(self, images):
        _, low = self.trunk(self.adapter(images))
        maps = self.tokens(torch.cat([low, self.raw_features(images)], dim=1))
        return maps.flatten(2).transpose(1, 2) + self.position


class Lighting(nn.Module):
    def __init__(self, task, mode, directions, initialization):
        super().__init__()
        self.task, self.mode = task, mode
        self.has_eye = mode != "portrait"
        self.has_photo = mode != "images"
        self.joint = task == "joint"
        self.register_buffer("directions", torch.as_tensor(directions, dtype=torch.float32))
        if self.has_photo:
            self.photo = ResNet(full=True)
            self.photo_projection = nn.Linear(512, source.WIDTH)
            self.photo_position = nn.Parameter(torch.randn(1, 49, source.WIDTH) * .025)
        if self.has_eye:
            offsets = (0, 4, 8, 12, 16, 20) if self.joint else (0, 4)
            self.eye = EyeTokens(28 if self.joint else 12, offsets)
        self.query = nn.Parameter(torch.randn(len(directions), source.WIDTH) * .025)
        self.direction = nn.Sequential(nn.Linear(15, source.WIDTH), nn.GELU(), nn.Linear(source.WIDTH, source.WIDTH))
        layer = nn.TransformerDecoderLayer(source.WIDTH, 5, source.WIDTH * 3, dropout=.10, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 3, norm=nn.LayerNorm(source.WIDTH))
        self.sources = nn.Linear(source.WIDTH, 2)
        self.summary = nn.Sequential(nn.LayerNorm(source.WIDTH), nn.Linear(source.WIDTH, source.WIDTH),
                                     nn.GELU(), nn.Dropout(.1), nn.Linear(source.WIDTH, 2))
        self.view_type = nn.Parameter(torch.zeros(2, 1, source.WIDTH))
        if self.joint:
            self.radiance = nn.Linear(source.WIDTH, 3)
        if initialization == "base":
            if self.has_photo:
                self.photo.initialize_base()
            if self.has_eye:
                self.eye.trunk.initialize_base()

    def forward(self, batch):
        d = self.directions
        pos = torch.cat([d, torch.sin(math.pi * d), torch.cos(math.pi * d),
                         torch.sin(2 * math.pi * d), torch.cos(2 * math.pi * d)], dim=1)
        tokens = []
        if self.has_photo:
            x = self.photo(batch["portrait"]).flatten(2).transpose(1, 2)
            tokens.append(self.photo_projection(x) + self.photo_position + self.view_type[0])
        if self.has_eye:
            tokens.append(self.eye(batch["eyes"]) + self.view_type[1])
        q = self.query + self.direction(pos)
        hidden = self.decoder(q[None].expand(len(tokens[0]), -1, -1), torch.cat(tokens, dim=1))
        direction = self.sources(hidden).float()
        summary = self.summary(hidden.mean(1)).float()
        layout = (direction[:, :, 0], direction[:, :, 1], summary[:, 0], summary[:, 1].sigmoid() * 65 + 3)
        return (layout, F.softplus(self.radiance(hidden).float())) if self.joint else layout


class Scene(nn.Module):
    def __init__(self, mode, initialization):
        super().__init__()
        offsets = {"left": (0,), "independent": (0, 4), "simple": (0, 4),
                   "epipolar": (8, 12), "all": (0, 4, 8, 12), "all-calibration-aug": (0, 4, 8, 12)}
        channels = 16 + 2 * geometry.DEPTHS
        self.adapter = input_adapter(channels, offsets[mode])
        self.trunk = ResNet(full=False)
        self.high = geometry.block(channels, 32)
        self.mid = geometry.block(128 + 64, 48)
        self.output = geometry.block(48 + 32, 32)
        self.prediction = nn.Conv2d(32, 5, 1)
        if initialization == "base":
            self.trunk.initialize_base()

    def forward(self, values):
        mid, low = self.trunk(self.adapter(values))
        combined = self.mid(torch.cat([F.interpolate(low, size=mid.shape[-2:], mode="nearest"), mid], dim=1))
        joined = torch.cat([F.interpolate(combined, size=values.shape[-2:], mode="nearest"), self.high(values)], dim=1)
        result = self.prediction(self.output(joined))
        return result[:, 0].float().clamp(-2.3, 2.5), result[:, 1:4].float().sigmoid(), result[:, 4].float()


def scene_features(images, centers, origins, mode, jitter=0):
    fields = torch.zeros_like(images)
    if mode == "left":
        fields[:, :4] = images[:, :4]
    if mode in ("independent", "simple", "all", "all-calibration-aug"):
        fields[:, :8] = images[:, :8]
    if mode in ("epipolar", "all", "all-calibration-aug"):
        fields[:, 8:] = images[:, 8:]
    if jitter:
        # Simulate a systematic error in recovered image rows at training time.
        for start in (4, 12):
            fields[:, start:start + 4] = torch.roll(fields[:, start:start + 4], jitter, dims=-2)
            rows = slice(None, jitter) if jitter > 0 else slice(jitter, None)
            fields[:, start:start + 4, rows] = 0
    n, _, h, w = images.shape
    empty = images.new_zeros((n, geometry.DEPTHS, h, w))
    central, exact = empty, empty
    if mode in ("simple", "all", "all-calibration-aug"):
        central, _, _ = geometry.sweep(fields, centers)
    if mode in ("all", "all-calibration-aug"):
        exact, _, _ = geometry.sweep(fields, centers, origins)
    return torch.cat([fields, central, exact], dim=1)
