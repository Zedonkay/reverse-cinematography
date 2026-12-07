"""Export matched EyeNeRF film-sequence renders and the report figure."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from matplotlib import colormaps, pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from reverse_cinematography.io import file_hash, read_json, write_json
from scripts.export_eyenerf_film import OPACITY_THRESHOLD, option

ARMS = ("single-frame", "sequence")
NEAR_DEPTH = .02


def matched_fits(runs, staged, budgets):
    expected_counts = {arm: len(read_json(staged / arm / "transforms_train.json")["frames"]) for arm in ARMS}
    reference = None
    training_protocol = None
    for steps in budgets:
        for arm in ARMS:
            directory = runs / f"comparison-{steps}"
            model, renders = directory / arm, directory / f"{arm}-views"
            invocation = read_json(model / "invocation.json")
            commands = invocation["command"]
            if invocation["data"] != file_hash(staged / arm / "provenance.json"):
                raise ValueError(f"Mismatched staged data for {model}")
            views = read_json(renders / "views.json")
            if views.pop("checkpoint_step") != steps - 1 or len(views["camera_to_worlds"]) != 3:
                raise ValueError(f"Incomplete render for {model}")
            sampling = read_json(model / "sampling.json")
            counts = sampling["post_erosion_samples"]
            rays = sampling["effective_rays_per_step"]
            if len(counts) != expected_counts[arm] or min(counts) <= 0 or rays != 512:
                raise ValueError(f"Mismatched observed-ray budget for {model}")
            protocol = {"rays_per_step": rays, "seed": int(option(commands, "--machine.seed")),
                        "pose_mode": option(commands, "--pipeline.datamanager.camera-optimizer.mode"),
                        "iris_texture": option(commands, "--pipeline.model.use-texture-field") == "True",
                        "radial_weight": float(option(commands, "--pipeline.model.rot-loss-mult")),
                        "eyenerf_revision": invocation["eyenerf"], "packages": invocation["packages"]}
            if reference is None:
                reference, training_protocol = views, protocol
            if views != reference or protocol != training_protocol:
                raise ValueError(f"Different cameras or training settings in {model}")
            yield steps, arm, renders, views, protocol, sampling


def export(runs, staged, source, output, budgets):
    columns = []
    for steps, arm, renders, views, protocol, sampling in matched_fits(runs, staged, budgets):
        size = (views["height"], views["width"])
        rgb = renders / "view-2-rgb.png"
        depth = np.load(renders / "view-2-depth.npy", allow_pickle=False)[..., 0]
        opacity = np.load(renders / "view-2-accumulation.npy", allow_pickle=False)[..., 0]
        if depth.shape != size or opacity.shape != size or not (np.isfinite(depth).all() and np.isfinite(opacity).all()):
            raise ValueError(f"Invalid center-view geometry in {renders}")
        with Image.open(rgb) as color:
            if color.mode != "RGB" or color.size != size[::-1]:
                raise ValueError(f"Invalid center-view RGB in {renders}")
        support = (depth > 0) & (opacity >= OPACITY_THRESHOLD)
        if not support.any():
            raise ValueError(f"The archived comparison expects displayed depth in each center view: {renders}")
        columns.append((steps, arm, rgb, depth, support, sampling))

    levels = np.concatenate([depth[mask] for _, _, _, depth, mask, _ in columns])
    low, high = np.quantile(levels, [.05, .95]).tolist()
    norm = Normalize(low, high, clip=True)
    palette = colormaps["cividis_r"]
    index = {"source": source, "shot": read_json(staged / "shot.json"), "virtual_camera": views,
             "training_protocol": protocol, "depth_opacity_threshold": OPACITY_THRESHOLD,
             "near_depth_threshold_scene_units": NEAR_DEPTH, "depth_display_interval_scene_units": [low, high],
             "fits": {}, "asset_sha256": {}}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        folder = Path(temporary) / output.name
        folder.mkdir()
        figure, axes = plt.subplots(2, len(columns), figsize=(3.1 * len(columns) + .9, 5.55), layout="constrained")
        figure.suptitle("Film EyeNeRF pilot · matched center virtual views", fontsize=16)
        for j, (steps, arm, rgb, depth, support, sampling) in enumerate(columns):
            stem = Path(str(steps)) / arm
            rgb_file, depth_file = stem / "center-rgb.png", stem / "center-depth.png"
            (folder / stem).mkdir(parents=True)
            shutil.copyfile(rgb, folder / rgb_file)
            Image.fromarray(palette(norm(np.ma.array(depth, mask=~support)), bytes=True)).save(folder / depth_file)
            fraction = float(support.mean())
            index["fits"].setdefault(str(steps), {})[arm] = {
                "center_rgb": rgb_file.as_posix(), "center_depth": depth_file.as_posix(),
                "depth_visible_fraction": fraction,
                "depth_supported_quantiles_p05_p50_p95": np.quantile(depth[support], [.05, .50, .95]).tolist(),
                "fraction_of_supported_depth_below_near_threshold": float((depth[support] < NEAR_DEPTH).mean()),
                "sampling": sampling,
            }
            with Image.open(rgb) as color:
                axes[0, j].imshow(color, interpolation="nearest")
            with Image.open(folder / depth_file) as geometry:
                axes[1, j].imshow(geometry, interpolation="nearest")
            frame_label = "One frame" if arm == "single-frame" else f"{len(sampling['post_erosion_samples']) // 2} frames"
            axes[0, j].set_title(f"{frame_label} · {steps:,} steps", fontsize=12)
            axes[1, j].set_facecolor("#EDEAE4")
            axes[1, j].set_xlabel(f"{fraction:.1%} displayed depth", fontsize=11)
            for panel in axes[:, j]:
                panel.set(xticks=[], yticks=[])
        axes[0, 0].set_ylabel("Scene RGB", fontsize=13)
        axes[1, 0].set_ylabel("Masked estimated depth", fontsize=13)
        figure.colorbar(ScalarMappable(norm=norm, cmap=palette), ax=axes[1, :],
                        label="Depth in scene coordinates", shrink=.82, pad=.015, extend="both")
        figure.savefig(folder / "comparison.png", dpi=180)
        plt.close(figure)
        index["asset_sha256"] = {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob("*.png"))}
        write_json(folder / "index.json", index)
        folder.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "staged", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, nargs="+", default=[800, 2400])
    args = parser.parse_args()
    export(args.runs, args.staged, read_json(args.source), args.output, args.steps)
