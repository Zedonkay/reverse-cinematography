"""Plot the lighting ambiguity results and render a two-layout shadow demo."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reverse_cinematography.io import linear_to_srgb, read_json, srgb_to_linear, write_json
from reverse_cinematography.sphere import RGB, unit, xyz
from scripts.cornea_tasks_data import ASSETS, GEOMETRY
from scripts.lighting_ambiguity_trials import LEVELS
from scripts.polar_calibration_audit import upright


VIEW_NAMES = {
    "native": "Native eye sampling", "quarter": "Quarter linear resolution",
    "occluded": "Upper half of each aperture masked",
}
NAMES = {"face": "Masked face", "raw": "Raw iris", "ray": "Traced rays",
         "face+raw": "Face + raw iris", "face+ray": "Face + traced rays",
         "face+shuffle": "Face + shuffled rays", "physical rays": "Physical ray score",
         "masked face": "Masked face", "raw templates": "Raw iris templates",
         "shuffled physics": "Shuffled glint positions", "face + optical score": "Face + optical score"}
COLORS = {"face": "#545d72", "raw": "#d58743", "ray": "#3b8d9f", "face+raw": "#b45736",
          "face+ray": "#24588c", "face+shuffle": "#8e638a", "physical rays": "#28796f",
          "masked face": "#545d72", "raw templates": "#c77d35", "shuffled physics": "#a78cad",
          "face + optical score": "#325a93"}


def plot(report, output, physics=None):
    groups = report["results"]["by_design"]
    if physics is None:
        modes = ("face", "raw", "ray", "face+raw", "face+ray", "face+shuffle", "physical rays")
        delta_modes = ("face+raw", "face+ray")
        baseline = "face"
    else:
        groups = {level: {**group, "views": physics["result"][level]} for level, group in groups.items()}
        modes = ("masked face", "raw templates", "physical rays", "face + optical score", "shuffled physics")
        delta_modes = ("physical rays", "face + optical score")
        baseline = "masked face"
    x = np.arange(3)
    labels = ["Unmatched", "Harmonic\nmatched", "Full face\nmatched"]
    labels = [f"{label}\n{groups[level]['median_face_rms']:.1%}"
              for label, level in zip(labels, LEVELS, strict=True)]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8.8), sharex=True)
    figure.subplots_adjust(left=.095, right=.984, top=.78, bottom=.13, wspace=.20, hspace=.29)
    figure.suptitle("Do eye reflections resolve lighting ambiguity?", y=.975, fontsize=23, fontweight="bold")
    figure.text(.5, .918,
                f"{report['held_out_pairs']:,} held-out layout pairs · {report['people']} people · "
                f"{report['families']} lighting families", ha="center", fontsize=14, color="#334756")
    legend = {}
    delta_limit = max(
        abs(limit)*100 for level in LEVELS for view in VIEW_NAMES
        for mode in delta_modes
        for limit in groups[level]["views"][view]["paired"][f"{mode} vs {baseline}"]["ci95"]
    )
    for col, (view, heading) in enumerate(VIEW_NAMES.items()):
        left, bottom = axes[:, col]
        left.set_title(heading, fontsize=14, fontweight="semibold", pad=12)
        left.axhline(50, color="#a0a8ae", ls="--", lw=1.2)
        bottom.axhline(0, color="#a0a8ae", ls="--", lw=1.2)
        for mode in modes:
            points = [groups[level]["views"][view]["accuracy"].get(mode) for level in LEVELS]
            if any(value is None for value in points):
                continue
            line, = left.plot(x, np.asarray(points)*100, marker="o", lw=2,
                              ls="-" if mode in delta_modes or mode == baseline else "--",
                              color=COLORS[mode], label=NAMES[mode])
            legend.setdefault(mode, line)
            if mode in delta_modes:
                paired = [groups[level]["views"][view]["paired"][f"{mode} vs {baseline}"] for level in LEVELS]
                change = np.array([pair["delta"] for pair in paired])*100
                lower, upper = np.array([pair["ci95"] for pair in paired]).T*100
                bottom.plot(x, change, marker="o", lw=2, color=COLORS[mode])
                bottom.fill_between(x, lower, upper, color=COLORS[mode], alpha=.14)
        left.set_ylim(30, 100)
        bottom.set_ylim(-max(8, delta_limit+2), max(8, delta_limit+2))
        bottom.set_xticks(x, labels, fontsize=10)
        for axis in (left, bottom):
            axis.set_xlim(-.20, 2.20)
            axis.grid(axis="y", alpha=.2)
            axis.spines[["right", "top"]].set_visible(False)
            axis.tick_params(axis="y", labelsize=10)
    axes[0, 0].set_ylabel("Correct layout choice (%)", fontsize=13)
    axes[1, 0].set_ylabel("Gain over masked face (points)", fontsize=13)
    figure.text(.5, .037, "Pair construction and median native masked-face RMS change", ha="center", fontsize=13)
    figure.legend(list(legend.values()), [NAMES[mode] for mode in legend],
                  loc="upper center", bbox_to_anchor=(.5, .875), ncol=4, fontsize=11, frameon=False)
    figure.savefig(output, dpi=155, facecolor="white")
    plt.close(figure)


def render_object(directions, weights):
    resolution = 360
    right = np.linspace(-1.35, 1.35, resolution)
    yy, xx = np.meshgrid(right[::-1], right, indexing="ij")
    view = unit(np.array([.65, 1.10, 1.75]))
    tangent = unit(np.cross([0., 1., 0.], view))
    vertical = np.cross(view, tangent)
    camera = xx[..., None]*tangent + yy[..., None]*vertical + 5.*view + [0., .42, 0.]
    center = np.array([0., .48, 0.])
    radius = .48
    offset = camera-center
    along = offset @ view
    discriminant = along**2 - (np.sum(offset**2, axis=-1)-radius**2)
    sphere_t = along-np.sqrt(np.maximum(discriminant, 0))
    floor_t = camera[..., 1]/view[1]
    sphere = (discriminant >= 0) & (sphere_t < floor_t)
    surface = camera-np.where(sphere, sphere_t, floor_t)[..., None]*view
    normals = np.where(sphere[..., None], (surface-center)/radius, [0., 1., 0.])
    ground = surface-center
    ground_sq = np.sum(ground*ground, axis=-1)-radius**2
    light = np.zeros((2, resolution, resolution, 3), dtype=np.float32)
    for index, direction in enumerate(directions):
        strength = weights[:, index]
        if not np.any(strength > 1e-5):
            continue
        cosine = np.maximum(normals @ direction, 0)
        toward = ground @ direction
        blocked = (~sphere) & (toward < 0) & (toward**2 >= ground_sq)
        visible = cosine * (~blocked)
        light += strength[:, None, None, :]*visible[None, ..., None]
    albedo = np.where(sphere, .68, .55)
    return light * albedo[None, ..., None], ~sphere


def demo(root, output):
    fold = root / "fold-1"
    rows = read_json(fold / "rows.json")
    sample, row = min(((index, row) for index, row in enumerate(rows)
                       if row["split"] == "test" and row["level"] == "face-matched"),
                      key=lambda item: item[1]["native_face_rms"])
    person = row["person"]
    spec = read_json(root / "protocol.json")
    pose = read_json(GEOMETRY)[person]
    take = Path(read_json(ASSETS)["polar"]["subjects"][person]["path"])
    mask = np.load(root / "face-basis" / f"{person}-mask.npy")
    yy, xx = np.nonzero(mask)
    x0, x1 = max(int(xx.min())-15, 0), min(int(xx.max())+16, mask.shape[1])
    y0, y1 = max(int(yy.min())-15, 0), min(int(yy.max())+16, mask.shape[0])
    mixing = np.load(fold / "radiance.npy")[sample]
    layouts = np.load(fold / "layouts.npy")[sample]
    degrees = np.asarray(spec["lamp_degrees"])
    directions = xyz(*np.deg2rad(degrees.T))
    portrait = np.zeros((2, y1-y0, x1-x0, 3), dtype=np.float32)
    for name, weights in zip(spec["lamp_names"], mixing.transpose(1, 0, 2), strict=True):
        if np.any(weights > 0):
            frame = np.asarray(upright(take / name).crop((x0, y0, x1, y1)), dtype=np.float32)/255
            portrait += weights[:, None, None, :]*srgb_to_linear(frame)
    gain = .78 / max(float(np.quantile(portrait @ RGB, .98)), .04)
    photos = linear_to_srgb(gain * portrait)
    object_rgb, ground = render_object(directions, mixing)
    display = linear_to_srgb(.80 / max(float(np.quantile(object_rgb @ RGB, .98)), .04) * object_rgb)
    floor_change = float(np.linalg.norm((object_rgb[0]-object_rgb[1])[ground])
                         / np.linalg.norm((object_rgb.mean(axis=0))[ground]))
    figure, axes = plt.subplots(4, 2, figsize=(11, 13), gridspec_kw={"height_ratios": [3., 1.15, 1.45, 2.8]})
    figure.subplots_adjust(top=.87, bottom=.058, left=.10, right=.97, hspace=.25, wspace=.10)
    figure.suptitle("Two layouts with similar face shading", y=.972, fontsize=23, fontweight="bold")
    figure.text(.535, .930,
                f"Same total added light and low-order illumination · {row['native_face_rms']:.1%} masked-face RMS change",
                ha="center", fontsize=12, color="#334756")
    for col, title in enumerate(("Layout A", "Layout B")):
        axes[0, col].imshow(photos[col])
        axes[0, col].set_title(title, fontsize=16, fontweight="semibold", pad=8)
        crops = []
        for eye in pose["eyes"]:
            xmin, ymin, xmax, ymax = eye["box"]
            edge = round(1.5*eye["radius_px"])
            cx, cy = (xmin+xmax)//2-x0, (ymin+ymax)//2-y0
            crops.append(photos[col, cy-edge:cy+edge, cx-edge:cx+edge])
        height = max(crop.shape[0] for crop in crops)
        crops = [np.pad(crop, ((0, height-crop.shape[0]), (0, 0), (0, 0))) for crop in crops]
        axes[1, col].imshow(np.concatenate([crops[0], np.zeros((height, 4, 3)), crops[1]], axis=1))
        active = layouts[col] >= .005
        by_power = layouts[col, active]
        axes[2, col].scatter(*degrees[active].T, s=24+850*by_power, color="#176b85", alpha=.8)
        axes[2, col].set(xlim=(-100, 100), ylim=(-35, 65), xlabel="Azimuth (°)")
        axes[2, col].tick_params(labelsize=10)
        axes[2, col].grid(alpha=.16)
        axes[2, col].set_ylabel("Elevation (°)", fontsize=10)
        axes[3, col].imshow(display[col])
        for line in (0, 1, 3):
            axes[line, col].set_axis_off()
    for line, name in ((0, "Portrait"), (1, "Native eyes"), (2, "Added lamps"), (3, "Relit neutral object")):
        pos = axes[line, 0].get_position()
        figure.text(.025, (pos.ymin+pos.ymax)/2, name, va="center", ha="center",
                    rotation=90, fontweight="semibold", fontsize=12)
    figure.savefig(output, dpi=145, facecolor="white")
    plt.close(figure)
    write_json(root / "demo.json", {"fold": 1, "pair_index": sample, "pair": row, "ground_relative_rms": floor_change,
                                  "selection": "Minimum native masked-face RMS among fold 1 held-out face-matched pairs."})
    print(f"Illustrative held-out pair {sample}: {row['native_face_rms']:.1%} face change, "
          f"{floor_change:.1%} rendered floor change.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    report = read_json(root / "runs/report.json")
    if (root / "physics/report.json").is_file():
        plot(report, root / "learned-benchmark.png")
        plot(report, root / "benchmark.png", read_json(root / "physics/report.json"))
    else:
        plot(report, root / "benchmark.png")
    demo(root, root / "demo.png")


if __name__ == "__main__":
    main()
