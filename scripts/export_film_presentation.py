"""Build the private Reverse Cinematography slide-asset handoff from tracked inputs."""

import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw

from reverse_cinematography.io import file_hash, ident, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "project-results"
DEMO = RESULTS / "demos"
EYENERF = RESULTS / "eyenerf/film"
NAME = "reverse-cinematography-presentation-handoff"
MEDIA = "reverse-cinematography-film-slide-assets"
HDR_MODEL = "frozen/combined"
SCENE_MODEL = "all"
INPUTS = {"Portrait": "#D27F2E", "Recovered eyes": "#F5F3EE", "Portrait + recovered eyes": "#63A9F5"}
TARGETS = {"direct": ("o", "Dominant direction"), "mixed": ("s", "Lighting centroid"),
           "direction": ("^", "Brightest direction")}


def export_annotations(still, boxes, target):
    size = max(2, round(still.width / 850))
    annotated = still.copy()
    outline = ImageDraw.Draw(annotated)
    for x0, y0, x1, y1 in boxes.values():
        if not (0 <= x0 < x1 <= still.width and 0 <= y0 < y1 <= still.height):
            raise ValueError(f"Eye box outside the original image in {target}")
        dark = (x0 - size, y0 - size, x1 - 1 + size, y1 - 1 + size)
        light = (x0, y0, x1 - 1, y1 - 1)
        outline.rectangle(dark, outline="#131C26", width=size * 3)
        outline.rectangle(light, outline="#8AC4FF", width=size)
    annotated.save(target / "annotated-still.jpg", quality=94, subsampling=0)
    x0, y0 = (min(box[i] for box in boxes.values()) for i in (0, 1))
    x1, y1 = (max(box[i] for box in boxes.values()) for i in (2, 3))
    pad_x, pad_y = max(8, (x1 - x0) // 6), max(8, (y1 - y0) // 2)
    annotated.crop((max(0, x0 - pad_x), max(0, y0 - pad_y), min(still.width, x1 + pad_x),
                    min(still.height, y1 + pad_y))).save(target / "eye-region-detail.png")


def direction_rows(still_id, estimates):
    for checkpoint, estimate in estimates.items():
        cohort, task, regime, arm = checkpoint.split("/")
        input_type = ("Portrait" if arm == "portrait" else
                      "Recovered eyes" if arm.endswith("eyes") else "Portrait + recovered eyes")
        azimuth, elevation = estimate["degrees"]
        if not (-180 <= azimuth <= 180 and -90 <= elevation <= 90):
            raise ValueError(f"Direction out of camera-coordinate bounds for {still_id} and {checkpoint}")
        yield dict(still_id=still_id, checkpoint=checkpoint, cohort=cohort, task=task, regime=regime,
                   arm=arm, input_type=input_type, target=TARGETS[task][1], azimuth_deg=azimuth,
                   elevation_deg=elevation)


def export_direction_plot(rows, target, hdr):
    navy, beige = "#131C26", "#F5F3EE"
    figure = Figure(figsize=(8.5, 5.5), facecolor=beige)
    FigureCanvasAgg(figure)
    axis = figure.add_axes((.105, .21, .865, .69), facecolor="#E8E3D8")
    if hdr:
        with Image.open(hdr) as background:
            axis.imshow(background, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    axis.set(xlim=(-180, 180), ylim=(-90, 90), aspect="equal", xticks=range(-180, 181, 60),
             yticks=range(-90, 91, 45), xlabel="Camera azimuth (°)", ylabel="Camera elevation (°)")
    axis.tick_params(colors=navy, labelsize=10)
    axis.grid(color="#6D7884", linewidth=.55, alpha=.45)
    for task, (marker, _) in TARGETS.items():
        for input_type, color in INPUTS.items():
            group = [r for r in rows if r["task"] == task and r["input_type"] == input_type]
            if group:
                axis.scatter([r["azimuth_deg"] for r in group], [r["elevation_deg"] for r in group],
                             marker=marker, s=43, c=color, edgecolors=navy, linewidths=.75, zorder=3)
    counts = Counter(r["target"] for r in rows)
    input_handles = [Line2D([], [], linestyle="none", marker="o", markerfacecolor=color,
                            markeredgecolor=navy, label=name) for name, color in INPUTS.items()]
    task_handles = [Line2D([], [], linestyle="none", marker=marker, markerfacecolor="#D0D7DF",
                           markeredgecolor=navy, label=f"{label} ({counts[label]})")
                    for marker, label in TARGETS.values()]
    figure.legend(handles=input_handles, loc="lower center", bbox_to_anchor=(.54, .085), ncol=3,
                  frameon=False, fontsize=10)
    figure.legend(handles=task_handles, loc="lower center", bbox_to_anchor=(.54, .028), ncol=3,
                  frameon=False, fontsize=10)
    figure.text(.105, .945, f'{len(rows)} direction predictions · ' +
                ("Relative HDR backdrop at EV 0" if hdr else "Relative HDR unavailable"),
                color=navy, fontsize=12, weight="semibold")
    figure.savefig(target / "direction-overlay.png", dpi=160)
    figure.savefig(target / "direction-overlay.svg", metadata={"Date": None})


def copy_fit(fit, target):
    target.mkdir(parents=True)
    for view in fit["views"]:
        for kind in ("rgb", "depth"):
            source = EYENERF / view[kind]
            if file_hash(source) != view[f"{kind}_sha256"]:
                raise ValueError(f"EyeNeRF archive hash mismatch for {source}")
            shutil.copyfile(source, target / source.name)


def export_still(still_id, media_row, fit, demo, bundle, target):
    ident(still_id)
    base = Path("stills") / still_id
    folder = target / base
    folder.mkdir(parents=True)
    assets = {}
    for source_key, asset in (("still", "still"), ("image_left_panorama", "left_panorama"),
                              ("image_right_panorama", "right_panorama")):
        if media_row[source_key]:
            source = Path(media_row[source_key])
            if source.parent != Path(still_id):
                raise ValueError(f"Film media path does not match {still_id}")
            (folder / source.name).write_bytes(bundle.read(f"{MEDIA}/{source.as_posix()}"))
            assets[asset] = (base / source.name).as_posix()
    samples = [int(media_row[k]) if media_row[k] else None for k in
               ("image_left_native_samples", "image_right_native_samples")]
    selection = still_id.rsplit("--", 1)[-1]
    if ((demo["native_samples"] or [None, None]) != samples or fit["native_samples"] != demo["native_samples"]
            or media_row["source_credit"] != fit["source_credit"] or media_row["title"] != fit["title"]
            or int(media_row["year"]) != fit["year"] or selection not in ("primary", "backup")
            or media_row["selection"] not in (selection, demo["role"])):
        raise ValueError(f"Film metadata disagree for {still_id}")

    row = dict(still_id=still_id, title=fit["title"], year=fit["year"], selection=selection,
               status=fit["status"], exclusion_reason=fit.get("reason", ""), credit=fit["source_credit"],
               image_left_native_samples=samples[0], image_right_native_samples=samples[1], **assets)
    if fit["status"] == "rendered":
        still = folder / "still.jpg"
        if file_hash(still) != fit["source_sha256"]:
            raise ValueError(f"The class still for {still_id} differs from the EyeNeRF training source")
        with Image.open(still) as image:
            export_annotations(image.convert("RGB"), fit["eye_boxes_xyxy"], folder)
        copy_fit(fit, folder / "eyenerf")
        view = fit["views"][1]
        fraction = view["depth_visible_fraction"]
        percentage = "<0.01%" if 0 < fraction < .0001 else f"{fraction:.2%}"
        row.update(annotated_still=(base / "annotated-still.jpg").as_posix(),
                   eye_detail=(base / "eye-region-detail.png").as_posix(),
                   eyenerf_center_rgb=(base / "eyenerf/view-2-rgb.png").as_posix(),
                   eyenerf_center_depth=(base / "eyenerf/view-2-depth.png").as_posix(),
                   eyenerf_center_depth_label=(f"{percentage} displayed depth" if fraction else
                                               "No depth above the opacity threshold"),
                   eyenerf_center_depth_fraction=fraction, eyenerf_center_rgb_p99_8bit=view["rgb_p99_8bit"],
                   eyenerf_training_steps=fit["training_steps"], eyenerf_rays_per_step=fit["rays_per_step"])

    hdr = None
    if HDR_MODEL in demo["hdr"]:
        hdr = folder / "relative-hdr-ev0.png"
        shutil.copyfile(DEMO / demo["hdr"][HDR_MODEL] / "ev+0.png", hdr)
        row["relative_hdr"] = (base / hdr.name).as_posix()
    if SCENE_MODEL in demo["scene"]:
        scene = demo["scene"][SCENE_MODEL]
        shutil.copyfile(DEMO / scene["folder"] / "depth.png", folder / "project-stereo-depth.png")
        row.update(project_stereo_depth=(base / "project-stereo-depth.png").as_posix(),
                   project_stereo_depth_fraction=scene["coverage"])
    directions = list(direction_rows(still_id, demo["directions"]))
    if len(directions) != int(media_row["available_direction_checkpoints"]):
        raise ValueError(f"Direction count differs for {still_id}")
    export_direction_plot(directions, folder, hdr)
    row.update(direction_checkpoint_count=len(directions),
               direction_overlay=(base / "direction-overlay.png").as_posix(),
               direction_overlay_svg=(base / "direction-overlay.svg").as_posix())
    return row, directions


def write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def copy_reference_assets(target):
    shutil.copyfile(ROOT / "docs/PRESENTATION_HANDOFF.md", target / "README.md")
    shutil.copyfile(ROOT / "docs/SLIDESHOW_EDIT_PROMPT.md", target / "SLIDESHOW_EDIT_PROMPT.md")
    report = target / "report"
    report.mkdir()
    shutil.copyfile(RESULTS / "report/corneal-imaging-siggraph-report.pdf", report / "corneal-imaging-siggraph-report.pdf")
    shutil.copyfile(RESULTS / "FINDINGS.md", report / "FINDINGS.md")
    figures = target / "figures"
    figures.mkdir()
    shutil.copyfile(RESULTS / "report/figures/catadioptric-rays.png", figures / "catadioptric-rays.png")
    for name in ("camera", "depth-ambiguity", "external", "held-out-model-hdr", "matched", "people", "sampling", "stereo"):
        shutil.copyfile(RESULTS / "figures" / f"{name}.png", figures / f"{name}.png")
    for name in ("capture-6-full.png", "capture-6-ablations.png", "capture-6.json", "film-comparison.png"):
        shutil.copyfile(EYENERF.parent / name, figures / name)


def export(output):
    from matplotlib import rc_context

    demos = read_json(DEMO / "predictions.json")["stills"]
    eye_index = read_json(EYENERF / "index.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch, ZipFile(ROOT / "presentation-assets" / f"{MEDIA}.zip") as media:
        target = Path(scratch) / NAME
        target.mkdir()
        media_csv = StringIO(media.read(f"{MEDIA}/index.csv").decode("utf-8-sig"))
        media_rows = {row["film_key"]: row for row in csv.DictReader(media_csv)}
        if media_rows.keys() != demos.keys() or media_rows.keys() != eye_index["stills"].keys():
            raise ValueError("The class, EyeNeRF, and gallery rosters differ")
        films, directions = [], []
        with rc_context({"svg.hashsalt": NAME}):
            for still_id, demo in demos.items():
                row, points = export_still(still_id, media_rows[still_id], eye_index["stills"][still_id], demo, media, target)
                films.append(row)
                directions.extend(points)
        diagnostics = {}
        for name, fit in eye_index["diagnostics"].items():
            path = Path("diagnostics") / ident(name) / ident(fit["still_key"])
            copy_fit(fit, target / path)
            diagnostics[name] = {"still_id": fit["still_key"], "folder": path.as_posix(),
                                 "training_steps": fit["training_steps"], "iris_texture": fit["iris_texture"],
                                 "center_depth_fraction": fit["views"][1]["depth_visible_fraction"]}
        rendered = [row for row in films if row["status"] == "rendered"]
        write_csv(target / "film-roster.csv", films)
        write_csv(target / "direction-checkpoints.csv", directions)
        write_json(target / "index.json", {"depth_opacity_threshold": eye_index["depth_opacity_threshold"],
                                           "stills_total": len(films), "rendered": len(rendered),
                                           "unavailable": len(films) - len(rendered),
                                           "films_covered": len({row["title"] for row in rendered}),
                                           "center_views_with_zero_depth": sum(not row["eyenerf_center_depth_fraction"]
                                                                                for row in rendered),
                                           "max_center_depth_fraction": max(row["eyenerf_center_depth_fraction"]
                                                                            for row in rendered),
                                           "diagnostics": diagnostics, "stills": films})
        copy_reference_assets(target)
        paths = sorted(p for p in target.rglob("*") if p.is_file())
        write_json(target / "asset-hashes.json", {p.relative_to(target).as_posix(): file_hash(p) for p in paths})
        temporary_zip = Path(scratch) / output.name
        with ZipFile(temporary_zip, "w") as archive:
            for source in sorted(p for p in target.rglob("*") if p.is_file()):
                item = ZipInfo(source.relative_to(target.parent).as_posix())
                archive.writestr(item, source.read_bytes(), compress_type=ZIP_DEFLATED)
        temporary_zip.replace(output)
    print(f"Exported {len(rendered)} EyeNeRF fits and {len(directions)} direction points for {len(films)} stills to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
