"""Compute the same frozen SPLiT input and inclusion decision for all conditions."""

from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .io import (TB, disk_check, file_hash, manifest, png, product, read_json, read_rgb, signature,
                 write_json, linear_to_srgb)
from .optics import DEFAULT_FIT, eye_observation, sam_segmenter
from .sphere import DIRECTIONS, mirror_ball


class FrozenSplit:
    WEIGHTS = ("deeplab_model.pth", "intrinsic_decom_f_AN.pth", "intrinsic_decom_f_DS.pth",
               "lighting_estim_indoor.pth")

    def __init__(self, repo, python):
        self.repo = Path(repo).resolve()
        self.python = python or sys.executable
        dirty = subprocess.check_output(["git", "-C", self.repo, "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
        if dirty:
            raise ValueError("Use an unmodified SPLiT checkout")
        revision = subprocess.check_output(["git", "-C", self.repo, "rev-parse", "HEAD"], text=True).strip()
        self.provenance = {"backend": "split-indoor", "revision": revision, "weights": {
            name: file_hash(self.repo / "model_files" / name) for name in self.WEIGHTS}}

    def run(self, entries, scratch):
        images = scratch / "images" / "face"
        images.mkdir(parents=True)
        (scratch / "images" / "mask").mkdir()
        (scratch / "model_files").symlink_to(self.repo / "model_files", target_is_directory=True)
        for row in entries:
            (images / (row["id"] + ".png")).symlink_to((row["path"] / "portrait.png").resolve())
        env = {**os.environ, "OPENCV_IO_ENABLE_OPENEXR": "1"}
        subprocess.run([self.python, str(Path(__file__).with_name("split_worker.py").resolve()), str(self.repo)],
                       cwd=scratch, env=env, check=True)
        for row in entries:
            name = row["id"]
            output = scratch / "lighting" / (name + ".npy")
            if not output.is_file():
                yield None, None
                continue
            predicted = np.load(output, allow_pickle=False)
            if not np.isfinite(predicted).all() or not np.any(predicted > 0):
                raise ValueError(f"Invalid indoor SPLiT map for {name}")
            yield np.maximum(mirror_ball(predicted), 0), scratch / "images" / "pre_processed" / (name + ".png")


class FixtureSplit:
    provenance = {"backend": "analytic-fixture"}

    def run(self, entries, scratch):
        if any(row["dataset"] != "fixture" for row in entries):
            raise ValueError("Analytic baseline is reserved for generated fixtures")
        for row in entries:
            bias = np.exp(2 * (DIRECTIONS @ [.22, .15, .96] - 1))
            portrait = row["path"] / "portrait.png"
            yield np.broadcast_to(.2 + bias[..., None], (*bias.shape, 3)).astype(np.float32), portrait


def optics(row, config, segmenter, crop_file):
    intrinsics = np.array(row["K"])
    fits, diagnostics = [], {}
    with np.load(crop_file, allow_pickle=False) as eyes:
        for eye, spec in row["eyes"].items():
            try:
                projection, mask, iris, stats = eye_observation(eyes[eye], spec, intrinsics, config, segmenter)
            except ValueError as error:
                diagnostics[eye] = {"reason": str(error)}
                continue
            diagnostics[eye] = stats
            fits.append((stats["pixels"], eye, projection, mask, iris))
    if fits:
        _, eye, projection, mask, iris = max(fits, key=lambda item: (item[0], item[1]))
        return eye, projection, mask, iris, diagnostics
    return None, None, None, None, diagnostics


def prepare(root, config_path, baseline, selected=None, batch_size=16, budget=TB, annotations_path=None):
    root = Path(root)
    config = {**DEFAULT_FIT, **read_json(config_path)}
    annotations = read_json(annotations_path) if annotations_path else {}
    if config["backend"] != "manual":
        config["checkpoint_sha256"] = file_hash(config["checkpoint"])
        if not config.get("revision"):
            raise ValueError("Record the installed SAM revision in the fit configuration")
    rows = [row for row in manifest(root / "rendered") if not selected or row["id"] in selected]
    if selected and len(rows) != len(set(selected)):
        raise ValueError("Unknown sample in the requested sample list")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    fit_config = {key: value for key, value in config.items() if key != "checkpoint"}
    baseline_meta = baseline.provenance
    segmenter = None
    started = monotonic()
    for offset in range(0, len(rows), batch_size):
        with ExitStack() as stack:
            batch = []
            for row in rows[offset:offset + batch_size]:
                row = dict(row)
                override = annotations.get(row["id"], {})
                if any(key not in {"prompt_box", "limbus", "visible", "gaze_xy"}
                       for additions in override.values() for key in additions):
                    raise ValueError("Annotations can refine fit prompts without changing native crop coordinates")
                row["eyes"] = {eye: {**spec, **override.get(eye, {})} for eye, spec in row["eyes"].items()}
                target = root / "prepared" / row["id"]
                source = read_json(row["path"] / "provenance.json")["signature"]
                meta = {"render": source, "fit": fit_config, "baseline": baseline_meta, "eyes": row["eyes"]}
                temp = stack.enter_context(product(target, meta))
                if temp is None:
                    continue
                if segmenter is None and config["backend"] != "manual":
                    segmenter = sam_segmenter(config)
                eye, cornea, mask, iris, diagnostics = optics(row, config, segmenter, row["path"] / "eyes.npz")
                record = {**row, "eye": eye, "fits": diagnostics, "fit_protocol": signature(fit_config),
                          "baseline_protocol": signature(baseline_meta)}
                del record["path"]
                write_json(temp / "record.json", record)
                if eye:
                    batch.append((row, temp, cornea, mask, iris))
            if batch:
                # Reserve space for retained outputs plus upstream per-image intermediates.
                disk_check(root, len(batch) * 24 * 1024**2, budget)
                with TemporaryDirectory(dir=root, prefix=".rc-partial-split-") as folder:
                    predictions = baseline.run([job[0] for job in batch], Path(folder))
                    for (row, temp, cornea, mask, iris), (face, face_png) in zip(batch, predictions, strict=True):
                        if face_png is None:
                            record = read_json(temp / "record.json")
                            record["baseline_failure"] = "official SPLiT preprocessing found no usable face region"
                            write_json(temp / "record.json", record)
                            continue
                        shutil.copyfile(face_png, temp / "face.png")
                        with np.load(row["path"] / "eyes.npz") as eyes:
                            eye_name = read_json(temp / "record.json")["eye"]
                            png(temp / "eye.png", linear_to_srgb(eyes[eye_name]))
                        png(temp / "iris.png", np.repeat(iris[..., None], 3, axis=-1))
                        args = {"face": face, "cornea": cornea, "valid": mask}
                        ref = row["path"] / "reference.npy"
                        if ref.exists():
                            args["target"] = np.load(ref, allow_pickle=False)
                        np.savez_compressed(temp / "maps.npz", **args)
    return {"samples": len(rows), "seconds": monotonic() - started}


def optics_pilot(root, config_path, selected=None):
    """Optics-only known-light smoke, with no pretrained estimator or learned head."""
    from .metrics import DEFAULT_METRICS, luminance, peak_region
    from .sphere import angular

    root = Path(root)
    config = {**DEFAULT_FIT, **read_json(config_path)}
    segmenter = sam_segmenter(config)
    findings = {}
    for row in manifest(root / "rendered"):
        if selected and row["id"] not in selected:
            continue
        if row["dataset"] in {"film", "split-measured"} or len(row["sources"]) != 1:
            continue
        truth = row["sources"][0]
        if truth["directions"] != 1:
            continue
        eye, rgb, mask, _, diagnostics = optics(row, config, segmenter, row["path"] / "eyes.npz")
        result = {"eye": eye, "fits": diagnostics, "known_direction": truth["direction"]}
        if eye:
            estimate, _ = peak_region(luminance(rgb, DEFAULT_METRICS["smoothing_deg"], mask), mask)
            if estimate is not None:
                result["estimated_direction"] = estimate.tolist()
                result["error_deg"] = float(angular(estimate, truth["direction"]))
        findings[row["id"]] = result
    if not findings:
        raise ValueError("Render a set of measured single-light setups for the optics pilot")
    write_json(root / "optics-pilot.json", findings)
    return findings
