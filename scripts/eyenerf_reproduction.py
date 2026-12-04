"""Stage a released EyeNeRF capture and run matched ablations with the authors' trainer."""

import argparse
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image

from reverse_cinematography.io import file_hash, ident, product, read_json, workspace_lock, write_json
from scripts.stage_eyenerf_sample import BLOCK, URL, RemoteArchive, matches

REVISION = "9005f9a462a4ca5bcaeb1e101008a2e12798c915"
ABLATIONS = ("full", "fixed-pose", "no-texture", "no-radial")
TRAIN_ENTRYPOINT = """
import json
import os
from pathlib import Path
from eyenerf.eyenerf_model import EyeNeRFModel
from nerfstudio.scripts.train import entrypoint

populate_modules = EyeNeRFModel.populate_modules

def populate_with_local_outputs(self):
    populate_modules(self)
    self.base_dir = str(Path.cwd())

EyeNeRFModel.populate_modules = populate_with_local_outputs

if os.environ.get("RC_EYENERF_CAP_TO_OBSERVED") == "1":
    from eyenerf.eyenerf_datamanager import EyenerfDataManager
    setup_train = EyenerfDataManager.setup_train

    def setup_with_observed_budget(self):
        setup_train(self)
        indices = self.nonzero_indices[:, 0]
        counts = indices.bincount(minlength=len(self.train_dataset)).tolist()
        if len(counts) < 2 or min(counts) == 0:
            raise ValueError("Each staged eye observation needs sampled rays.")
        sampler = self.train_pixel_sampler
        requested = sampler.num_rays_per_batch
        effective = min(requested, len(indices))
        sampler.set_num_rays_per_batch(effective)
        Path("sampling.json").write_text(json.dumps({
            "post_erosion_samples": counts,
            "requested_rays_per_step": requested,
            "effective_rays_per_step": effective,
        }, indent=2) + "\\n")

    EyenerfDataManager.setup_train = setup_with_observed_budget
entrypoint()
"""


def member_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid archive member path: {value!r}")
    return path


def collect(capture, output, cache):
    """Restore the authors' folder layout and both official split files."""
    capture = ident(capture)
    prefix = PurePosixPath("captured_data", capture)
    local_members = read_json(cache / "selection.json")["members"] if cache else {}
    request = Request(URL, method="HEAD", headers={"Range": "bytes=-65536"})
    with urlopen(request, timeout=30) as response:
        size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
    with ZipFile(RemoteArchive(size)) as archive:
        splits = {split: json.loads(archive.read(str(prefix / f"transforms_{split}.json")))
                  for split in ("train", "test")}
        names = sorted({member_path(row[key]) for split in splits.values() for row in split["frames"]
                        for key in ("file_path", "mask_path")})
        members = {str(name): {"size": archive.getinfo(str(prefix / name)).file_size,
                               "zip_crc32": f"{archive.getinfo(str(prefix / name)).CRC:08x}"}
                   for name in names}
        spec = {"source": URL, "capture": capture, "splits": splits, "members": members}
        with workspace_lock(output.parent), product(output, spec) as dest:
            if dest is None:
                return
            for name in names:
                key = str(prefix / name)
                target = dest / name
                target.parent.mkdir(exist_ok=True, parents=True)
                existing = local_members.get(key)
                if existing and matches(cache / existing["path"], members[str(name)]):
                    shutil.copyfile(cache / existing["path"], target)
                else:
                    with archive.open(key) as source, target.open("wb") as sink:
                        shutil.copyfileobj(source, sink, length=BLOCK)
                if not matches(target, members[str(name)]):
                    raise ValueError(f"The released file did not pass its CRC check: {name}")
            for split, metadata in splits.items():
                write_json(dest / f"transforms_{split}.json", metadata)
    print(f"Verified {len(names)} released images and masks for {capture}. {output}", flush=True)


def centered_crop(source, output):
    """Reduce dense buffers by trimming empty borders while retaining native samples."""
    import tifffile

    splits = {split: read_json(source / f"transforms_{split}.json") for split in ("train", "test")}
    width, height = splits["train"]["image_width"], splits["train"]["image_height"]
    assert (width, height) == (splits["test"]["image_width"], splits["test"]["image_height"])
    rows = [frame for metadata in splits.values() for frame in metadata["frames"]]
    masks = sorted({member_path(row["mask_path"]) for row in rows})
    images = sorted({member_path(row["file_path"]) for row in rows})
    bounds = []
    for path in masks:
        with Image.open(source / path) as mask:
            if mask.size != (width, height) or (box := mask.convert("L").getbbox()) is None:
                raise ValueError(f"Empty mask or inconsistent image size: {path}")
            bounds.append(box)
    left = max(0, min(min(x0, width - x1) for x0, _, x1, _ in bounds) - 8)
    top = max(0, min(min(y0, height - y1) for _, y0, _, y1 in bounds) - 8)
    box = (left, top, width - left, height - top)
    spec = {"capture": file_hash(source / "provenance.json"), "box": list(box),
            "crop_format": 1}
    with workspace_lock(output.parent), product(output, spec) as dest:
        if dest is None:
            return
        for path in masks:
            target = dest / path
            target.parent.mkdir(exist_ok=True, parents=True)
            with Image.open(source / path) as mask:
                mask.crop(box).save(target)
        for path in images:
            target = dest / path
            target.parent.mkdir(exist_ok=True, parents=True)
            image = tifffile.imread(source / path)
            if image.shape[:2] != (height, width) or image.dtype.name != "uint16":
                raise ValueError(f"Expected a native-size 16-bit image: {path}")
            tifffile.imwrite(target, image[top:box[3], left:box[2]], photometric="rgb")
        for row in rows:
            row["ellipse_params"][0] -= left
            row["ellipse_params"][1] -= top
        for split, metadata in splits.items():
            metadata.update(image_width=width - 2 * left, image_height=height - 2 * top)
            write_json(dest / f"transforms_{split}.json", metadata)
    print(f"Native center crop {width - 2 * left} × {height - 2 * top}. {output}", flush=True)


def train(data, vendor, output, ablation, steps, rays, seed, cap_to_observed=False):
    vendor_revision = subprocess.check_output(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if vendor_revision != REVISION:
        raise ValueError(f"Use the recorded EyeNeRF revision {REVISION}, found {vendor_revision}")
    mode = "off" if ablation == "fixed-pose" else "depth"
    texture = "False" if ablation == "no-texture" else "True"
    radial = 0.0 if ablation in ("no-texture", "no-radial") else 0.1
    output.mkdir(parents=True, exist_ok=False)
    (output / "imgs").mkdir()
    shutil.copyfile(vendor / "config_hash.json", output / "config_hash.json")
    command = [
        sys.executable, "-c", TRAIN_ENTRYPOINT, "cornea", "--data", str(data),
        "--output-dir", str(output / "runs"),
        "--experiment-name", ablation, "--vis", "tensorboard", "--machine.seed", str(seed),
        "--max-num-iterations", str(steps), "--pipeline.datamanager.train-num-rays-per-batch", str(rays),
        "--steps-per-eval-batch", "0", "--steps-per-eval-image", "0", "--steps-per-eval-all-images", "0",
        "--pipeline.datamanager.camera-optimizer.mode", mode,
        "--pipeline.model.use-texture-field", texture, "--pipeline.model.rot-loss-mult", str(radial),
    ]
    write_json(output / "invocation.json", {"eyenerf": vendor_revision, "command": command,
                                          "data": file_hash(data / "provenance.json"),
                                          "cap_to_observed": cap_to_observed,
                                          "packages": {name: version(name)
                                                       for name in ("torch", "nerfstudio", "tinycudann")}})
    env = {**os.environ, "RC_EYENERF_CAP_TO_OBSERVED": "1" if cap_to_observed else "0"}
    subprocess.run(command, cwd=output, env=env, check=True)


def render(data, run, output, camera_reference=None):
    """Render the same three virtual camera poses for each trained ablation."""
    import numpy as np
    import torch
    from nerfstudio.cameras.cameras import CameraType, Cameras
    from nerfstudio.utils.eval_utils import eval_setup

    configs = list(run.glob("runs/*/cornea/*/config.yml"))
    if len(configs) != 1:
        raise ValueError(f"Expected one completed EyeNeRF run in {run}, found {len(configs)}")
    invocation = read_json(run / "invocation.json")
    if invocation["data"] != file_hash(data / "provenance.json"):
        raise ValueError("The requested capture differs from the data used for the checkpoint.")
    metadata = read_json(data / "transforms_train.json")
    poses = np.array([row["transform_matrix"] for row in metadata["frames"]])
    if not np.allclose(poses, poses[0]):
        raise ValueError("Virtual cameras currently require a stationary capture camera.")
    pose = poses[0]
    if camera_reference is not None:
        metadata = read_json(camera_reference / "transforms_train.json")
        reference_poses = np.array([row["transform_matrix"] for row in metadata["frames"]])
        if not np.allclose(reference_poses, pose):
            raise ValueError("The virtual camera reference must use the same stationary camera frame.")
    right, up, backward = pose[:3, :3].T
    eye_positions = []
    for row in metadata["frames"]:
        x, y, radius, *_ = row["ellipse_params"]
        focal = row.get("fl_x", metadata.get("fl_x"))
        depth = (5.518562874251497 / 1000) * focal / radius
        native = np.array([(x - metadata["image_width"] / 2) * depth / focal,
                           (metadata["image_height"] / 2 - y) * depth / focal, -depth])
        eye_positions.append(pose[:3, :3] @ native + pose[:3, 3])
    center = np.median(eye_positions, axis=0)
    target = center + 0.55 * backward

    def unit(vector):
        return vector / np.linalg.norm(vector)

    width, height = 320, 240
    focal = (width / 2) / np.tan(np.deg2rad(65 / 2))
    views = []
    for shift in (-0.06, 0.0, 0.06):
        origin = center + shift * right
        look = unit(target - origin)
        horizontal = unit(np.cross(look, up))
        vertical = np.cross(horizontal, look)
        views.append(np.column_stack((horizontal, vertical, -look, origin)))
    output.mkdir(parents=True, exist_ok=False)
    previous = Path.cwd()
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    # The author checkpoint includes NumPy learning rates in the optimizer state.
    known_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    try:
        os.chdir(run)
        with safe_globals(known_types) if safe_globals else nullcontext():
            _, pipeline, _, step = eval_setup(configs[0], eval_num_rays_per_chunk=1024, test_mode="inference")
    finally:
        os.chdir(previous)
    pipeline.model.base_dir = str(output)
    pipeline.model.get_outputs = partial(pipeline.model.get_outputs, save_state_dict=False)
    cameras = Cameras(camera_to_worlds=torch.tensor(np.array(views), dtype=torch.float32),
                      fx=focal, fy=focal, cx=width / 2, cy=height / 2, width=width,
                      height=height, camera_type=CameraType.PERSPECTIVE).to(pipeline.device)
    with torch.no_grad():
        for i in range(len(views)):
            rays = cameras.generate_rays(i, keep_shape=True)
            images = pipeline.model.get_outputs_for_camera_ray_bundle(rays)
            rgb = images["rgb"].float().cpu().numpy()
            geometry = {name: images[name].float().cpu().numpy()
                        for name in ("depth", "accumulation")}
            for name, values in {"rgb": rgb, **geometry}.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite {name} in virtual view {i + 1}")
            Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)).save(output / f"view-{i + 1}-rgb.png")
            for name, values in geometry.items():
                np.save(output / f"view-{i + 1}-{name}.npy", values)
    write_json(output / "views.json", {"checkpoint_step": step, "camera_to_worlds": np.array(views).tolist(),
                                       "focal_px": focal, "width": width, "height": height})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("capture")
    stage.add_argument("output", type=Path)
    stage.add_argument("--existing-sample", type=Path)
    crop = commands.add_parser("crop")
    crop.add_argument("source", type=Path)
    crop.add_argument("output", type=Path)
    fit = commands.add_parser("train")
    for name in ("data", "vendor", "output"):
        fit.add_argument(name, type=Path)
    fit.add_argument("--ablation", choices=ABLATIONS, default="full")
    fit.add_argument("--steps", type=int, default=30000)
    fit.add_argument("--rays", type=int, default=4096)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--cap-to-observed", action="store_true",
                     help="For a single still, cap the batch at its two eyes' available rays")
    preview = commands.add_parser("render")
    for name in ("data", "run", "output"):
        preview.add_argument(name, type=Path)
    preview.add_argument("--camera-reference", type=Path,
                         help="Use one staged capture to select identical virtual cameras across fits")
    args = parser.parse_args()
    if args.command == "stage":
        collect(args.capture, args.output.resolve(), args.existing_sample)
    elif args.command == "crop":
        centered_crop(args.source.resolve(), args.output.resolve())
    elif args.command == "render":
        camera_reference = args.camera_reference.resolve() if args.camera_reference else None
        render(args.data.resolve(), args.run.resolve(), args.output.resolve(), camera_reference)
    else:
        if args.steps < 1 or args.rays < 1:
            parser.error("--steps and --rays must be positive")
        train(args.data.resolve(), args.vendor.resolve(), args.output.resolve(), args.ablation,
              args.steps, args.rays, args.seed, args.cap_to_observed)


if __name__ == "__main__":
    main()
