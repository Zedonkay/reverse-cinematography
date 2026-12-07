"""Prepare a corneal ray schematic and an offline POLAR catchlight demo."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reverse_cinematography.io import atomic_file, read_json
from reverse_cinematography.optics import CURVATURE, LIMBUS, LIMBUS_DEPTH, P
from reverse_cinematography.sphere import unit


def schematic(output):
    def sag(height):
        return (CURVATURE - np.sqrt(CURVATURE**2 - P * height**2)) / P

    height = np.linspace(-LIMBUS, LIMBUS, 300)
    glint = np.array([sag(1.5), 1.5])
    camera = np.array([-12., -.8])
    normal = unit([-1, 1.5 / np.sqrt(CURVATURE**2 - P * 1.5**2)])
    toward_camera = unit(camera - glint)
    reflected = 2 * (normal @ toward_camera) * normal - toward_camera
    source = glint + 8.4 * reflected

    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    ax.fill_betweenx(height, sag(height), LIMBUS_DEPTH, color="#dfeff0")
    ax.plot(sag(height), height, color="#2b6c71", linewidth=3, label="Ellipsoidal cornea")
    ax.plot([LIMBUS_DEPTH] * 2, [-LIMBUS, LIMBUS], "--", color="#81999c", linewidth=1.5)
    ax.scatter([LIMBUS_DEPTH] * 2, [-LIMBUS, LIMBUS], color="#2b6c71", s=38)
    ax.annotate("", xy=glint, xytext=camera, arrowprops={"arrowstyle": "->", "color": "#265684", "lw": 2.6})
    ax.annotate("", xy=source, xytext=glint, arrowprops={"arrowstyle": "->", "color": "#b76835", "lw": 2.6})
    ax.annotate("", xy=glint + 3.2 * normal, xytext=glint,
                arrowprops={"arrowstyle": "->", "color": "#536574", "lw": 1.5, "linestyle": "--"})
    ax.scatter(*glint, s=55, color="#b76835", zorder=4)
    ax.scatter(*camera, s=80, facecolor="white", edgecolor="#265684", linewidth=2.4)
    ax.text(-12.1, -1.45, "Camera lens", fontsize=13)
    ax.text(-8.4, -.68, "Camera ray", color="#265684", fontsize=13)
    ax.text(-10.75, source[1] + .45, "Estimated light direction", color="#9a4b21", fontsize=13)
    ax.text(-3.7, 2.38, "Normal", color="#536574", fontsize=11)
    ax.text(.52, .85, "Glint", color="#9a4b21", fontsize=12)
    ax.text(2.55, 1.52, "Cornea", color="#2b6c71", fontsize=12)
    ax.text(2.65, -5.8, "Limbus", color="#2b6c71", fontsize=12)
    ax.set(xlim=(-13.5, 5.1), ylim=(-6.3, 7.1), aspect="equal")
    fig.suptitle("Back-tracing a catchlight through the corneal mirror", fontsize=16)
    ax.axis("off")
    with atomic_file(output) as temporary:
        fig.savefig(temporary, dpi=180, format="png")
    plt.close(fig)


def demo(take, pilot, output):
    spec = read_json(pilot / "summary.json")
    with (pilot / "horizontal-sweep.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 41)
    text = ImageFont.truetype("DejaVuSans.ttf", 25)
    with TemporaryDirectory() as folder:
        for index, (name, entries) in enumerate(groupby(rows, key=lambda row: row["frame"])):
            frame = Image.new("RGB", (1280, 720), "#14222d")
            draw = ImageDraw.Draw(frame)
            draw.text((64, 58), "One face, seven known light directions", font=title, fill="white")
            with Image.open(take / name) as image:
                upright = image.transpose(Image.Transpose.ROTATE_270)
                for side, row in enumerate(entries):
                    eye = row["eye"]
                    crop = upright.crop(spec["eye_boxes_upright_xyxy"][eye])
                    crop = crop.resize((480, 260), Image.Resampling.NEAREST)
                    x, y = 102 + side * 594, 234
                    frame.paste(crop, (x, y))
                    gx, gy = x + 2 * float(row["crop_x_px"]), y + 2 * float(row["crop_y_px"])
                    draw.ellipse((gx - 12, gy - 12, gx + 12, gy + 12), outline="#73f3cc", width=3)
                    draw.text((x, y + 272), eye.replace("_", " ").title(), font=text, fill="#c7d9e4")
                    azimuth = int(row["azimuth_deg"])
            draw.text((64, 142), f"POLAR · Rig azimuth {azimuth:+}° · Elevation 0°", font=text, fill="#a6dacc")
            draw.text((64, 620), "The circle marks the measured catchlight centroid.", font=text, fill="#c7d9e4")
            frame.save(Path(folder) / f"{index:02d}.png")
        with atomic_file(output) as temporary:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "1",
                            "-i", str(Path(folder) / "%02d.png"), "-c:v", "libx264",
                            "-vf", "fps=24,format=yuv420p", "-movflags", "+faststart",
                            "-f", "mp4", str(temporary)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    schematic(args.output / "catadioptric-rays.png")
    demo(args.take, args.pilot, args.output / "polar-catchlight-sweep.mp4")


if __name__ == "__main__":
    main()
