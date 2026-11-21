import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from reverse_cinematography.fixture import create
from reverse_cinematography.ingest import Take, appearance, becominglit, faceolat, partition, reference, stage
from reverse_cinematography.io import read_json, read_rgb, srgb_to_linear, workspace_lock, write_json
from reverse_cinematography.metrics import DEFAULT_METRICS, component_center, match, peaks, scores
from reverse_cinematography.model import UNet, inputs
from reverse_cinematography.optics import DEFAULT_FIT, eye_observation, reflect
from reverse_cinematography.sphere import AREA, DIRECTIONS, RGB, SHAPE, angular, mirror_ball, panorama, unit, xyz


def direction(degrees):
    return xyz(np.radians(degrees), 0)


def test_hemisphere_camera_mirror_and_panorama():
    assert AREA.sum() == pytest.approx(2 * np.pi)
    y, x = np.mgrid[:128, :128]
    u, v = (x + .5) / 64 - 1, 1 - (y + .5) / 64
    for az, el in ((-36, 0), (36, 0), (0, 30)):
        truth = xyz(np.radians(az), np.radians(el))
        half = unit(truth + [0, 0, 1])
        patch = np.exp(-((u - half[0])**2 + (v - half[1])**2) / .001)
        mapped = mirror_ball(np.repeat(patch[..., None], 3, axis=-1))
        assert angular(truth, DIRECTIONS.reshape(-1, 3)[np.argmax(mapped[..., 0])]) < 3.2
    yy, xx = np.mgrid[:90, :180]
    patch = np.exp(-((xx - 89.5)**2 + (yy - 44.5)**2) / 12)
    rotation = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    field = panorama(np.repeat(patch[..., None], 3, axis=-1), rotation)[..., 0]
    assert DIRECTIONS.reshape(-1, 3)[field.argmax(), 0] > .99


def test_ellipsoid_returns_outgoing_light_rays():
    rays = unit([[0., 0., 1.], [.01, 0, 1], [-.01, 0, 1], [0, -.01, 1]])
    result, valid = reflect(rays, np.array([0., 0., 300.]), np.array([0., 0., -1.]))
    assert valid.all()
    assert result[0] == pytest.approx([0, 0, 1])
    assert result[1, 0] > .6
    assert result[2, 0] < -.6
    assert result[3, 1] > .6


def test_auto_limbus_uses_subpixel_boundary():
    y, x = np.mgrid[:80, :80]
    center = 40.2
    probability_margin = 12 - np.hypot(x - center, y - center)
    camera = np.array([[650., 0, center], [0, 650, center], [0, 0, 1]])
    image = np.ones((80, 80, 3), np.float32) * .3
    config = {**DEFAULT_FIT, "backend": "sam3"}
    output, valid, _, stat = eye_observation(
        image, {"box": [0, 0, 80, 80]}, camera, config,
        lambda rgb, eye: (probability_margin[None], np.array([.93])),
    )
    assert stat["radius_px"] == pytest.approx(12, abs=.2)
    assert angular(stat["gaze"], [0, 0, -1]) < 3
    assert valid.any() and np.all(output[~valid] == 0)


def test_split_rejects_scaled_duplicates_and_declared_derivatives(tmp_path):
    source = create(tmp_path)
    study = read_json(source / "study.json")
    partition(study)
    test = study["setups"][-1]
    other = study["setups"][0]
    test["groups"] = [{name: [2 * value for value in weight] for name, weight in other["groups"][0].items()}]
    with pytest.raises(ValueError, match="arrangement crosses"):
        partition(study)
    test["origin"] = other["family"]
    with pytest.raises(ValueError, match="origin crosses"):
        partition(study)


def test_radiometry_sums_after_calibration_and_before_tonemap(tmp_path):
    source = create(tmp_path)
    path = source / "person-a" / "take.json"
    spec = read_json(path)
    spec["color_matrix"] = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    spec["black_level_rgb"] = [.1, .1, .1]
    spec["lights"] = [{"id": "one", "frame": "left.npy", "direction": [.1, .3, 1],
                       "incident_rgb": [5, 1, 1], "capture_gain": 2},
                      {"id": "two", "frame": "right.npy", "direction": [-.1, .3, 1],
                       "incident_rgb": [1, 3, 1], "capture_gain": 1}]
    np.save(path.parent / "left.npy", np.array([[[.25, .75, .1]]], dtype=np.float32))
    np.save(path.parent / "right.npy", np.array([[[.5, .35, .1]]], dtype=np.float32))
    write_json(path, spec)
    take = Take(path)
    target, groups, weights = reference(take, {"groups": [{"one": [1, 0, 0]}, {"two": [0, .5, 0]}]})
    composite = take.render(weights)
    assert composite[0, 0] == pytest.approx([1.3, .2, 0])
    assert appearance(composite, {"exposure": 1, "tone": "reinhard"})[0, 0] == pytest.approx([1.3 / 2.3, .2 / 1.2, 0])
    assert (target * AREA[..., None]).sum(axis=(0, 1)) == pytest.approx([5, 1.5, 0])
    assert groups[0]["energy"] == pytest.approx(5 * RGB[0])


def test_source_matching_cardinality_and_pooled_cases():
    matched = match([direction(4), direction(-4)], [direction(0), direction(10)], 7)
    assert {(i, j) for i, j, _ in matched} == {(0, 1), (1, 0)}
    assert len(match([direction(4)], [direction(0), direction(10)], 7)) == 1
    output = np.zeros((*SHAPE, 3))
    output[16, 9] = 1
    output[16, 21] = .55
    output[16, 48] = .55
    sources = [{"direction": DIRECTIONS[16, cell], "energy": energy}
               for cell, energy in ((9, 70), (21, 23), (35, 7))]
    config = {**DEFAULT_METRICS, "smoothing_deg": 0, "match_deg": 4}
    result = scores(output, output, sources, config, np.ones(SHAPE, bool))
    assert result["weighted_recall"] == pytest.approx(.93)
    assert result["precision"] == pytest.approx(2 / 3)
    result = scores(np.zeros_like(output), output, sources, config, np.ones(SHAPE, bool))
    assert (result["weighted_recall"], result["precision"], result["detections"]) == (0, None, 0)


def test_tied_peaks_and_width_support():
    field = np.zeros(SHAPE)
    field[12, 10:13] = [1, .95, 1]
    assert len(peaks(field, .10)) == 1
    field[:] = 0
    for cell in [(8, 10), (8, 30), (19, 10), (19, 30)]:
        field[cell] = 1
    target = np.repeat(field[..., None], 3, axis=-1)
    config = {**DEFAULT_METRICS, "smoothing_deg": 0}
    sources = [{"energy": 4, "directions": 4}]
    assert "width_deg" not in scores(target, target, sources, config, np.ones(SHAPE, bool))
    target[:] = 0
    target[10:12, 23:25] = 1
    result = scores(target, target, sources, config, np.ones(SHAPE, bool))
    assert result["width_deg"] == 0
    assert result["reference_width_deg"] > 0


def test_heads_have_paired_initialization_and_only_expected_inputs():
    torch.set_num_threads(2)
    shape = (*SHAPE, 3)
    obs = {"face": np.full(shape, .2, np.float32), "cornea": np.full(shape, .4, np.float32),
           "valid": np.zeros(SHAPE, dtype=np.float32)}
    obs["valid"][:, 16:] = 1
    maps = {condition: inputs(obs, condition) for condition in ("face-only", "face-cornea", "cornea-only")}
    control, face_base = maps["face-only"]
    treatment, treatment_base = maps["face-cornea"]
    cornea, uniform = maps["cornea-only"]
    assert np.array_equal(control[:3], treatment[:3])
    assert not control[3:].any() and not cornea[:3].any()
    assert np.array_equal(cornea[3:], treatment[3:])
    assert np.array_equal(face_base, treatment_base)
    assert np.all(uniform == 1)
    torch.manual_seed(7)
    head = UNet().eval()
    for x, base in maps.values():
        with torch.inference_mode():
            prediction = head(torch.tensor(x[None]), torch.tensor(base[None]))
        assert torch.allclose(prediction, torch.tensor(base[None]))


def test_budget_restart_and_selective_extraction(tmp_path):
    archive = tmp_path / "capture.zip"
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("front/frame", "x" * 100)
        zip_file.writestr("profile/frame", "x" * 200)
    spec = tmp_path / "select.json"
    write_json(spec, {"take": "front-neutral", "archive": archive.name, "members": ["front/frame"]})
    root = tmp_path / "work"
    with pytest.raises(ValueError, match="Disk budget"):
        stage(spec, root, archive.stat().st_size + 99)
    partial = root / "stage" / ".rc-partial-product-dead"
    partial.mkdir()
    (partial / "large").write_bytes(b"x" * 4096)
    with workspace_lock(root, ("stage",)):
        target = stage(spec, root, archive.stat().st_size + 4096)
    assert not partial.exists()
    assert (target / "front" / "frame").stat().st_size == 100
    assert not (target / "profile").exists()
    assert stage(spec, root) == target
    write_json(spec, {"take": "front-neutral", "archive": archive.name, "members": ["profile/frame"]})
    with pytest.raises(ValueError, match="Inputs changed"):
        stage(spec, root)
    assert (target / "front" / "frame").exists()


def test_vendor_indexes_keep_only_one_camera_and_correct_pattern_frames(tmp_path):
    config = tmp_path / "config.json"
    output = tmp_path / "output.json"
    common = {"identity": "person", "take": "ID10001", "camera": {"id": "Cam06"}, "eyes": {},
              "transfer": "linear", "frame_patterns": "pattern.json"}
    calibration = {"incident_rgb": [1, 1, 1], "capture_gain": 2, "direction": [1, 0, 1]}
    write_json(tmp_path / "pattern.json", [[0, 0], [1, 7], [2, 2]])
    write_json(config, {**common, "light_calibration": {"7": calibration},
                        "frame_template": "{camera}/{take}/{take}.{frame:06d}.npy"})
    faceolat(config, output)
    assert read_json(output)["lights"][0]["frame"] == "Cam06/ID10001/ID10001.000001.npy"
    write_json(tmp_path / "pattern.json", [[27, 1]])
    write_json(tmp_path / "lights.json", {"light_positions": [[2, -1, -2]],
                                          "light_patterns": [{"light_pulses": []}, {"light_pulses": [[0, 25]]}]})
    write_json(config, {**common, "frames": ["27"], "light_metadata": "lights.json", "pattern_key": "light_pulses",
                        "calibration": {"world_to_cam": np.eye(4).tolist(), "subject_center_world": [1, 0, 0],
                                        "color_matrix": np.eye(3).tolist()},
                        "light_calibration": {"0": {**calibration, "id": "rig-0"}},
                        "frame_template": "Cam06/{frame}.png"})
    becominglit(config, output)
    assert read_json(output)["lights"][0]["direction"] == pytest.approx(unit([1, 1, 2]))
    assert read_json(output)["lights"][0]["capture_gain"] == pytest.approx(.08)


def test_native_16bit_png_preserves_levels(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "native.png"
    levels = np.repeat(np.array([256, 257, 258, 259], dtype=np.uint16)[None, :, None], 3, axis=-1)
    assert cv2.imwrite(str(path), levels)
    result = read_rgb(path, "srgb")
    assert len(np.unique(result[..., 0])) == 4
    assert result[0, 0, 0] == pytest.approx(srgb_to_linear(256 / 65535))


def test_polar_selects_parquet_columns_and_native_rotation(tmp_path):
    import io

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rgb = np.zeros((24, 40, 3), dtype=np.uint8)
    rgb[:12] = [200, 0, 0]
    blob = io.BytesIO()
    Image.fromarray(rgb).save(blob, format="JPEG")
    pq.write_table(pa.table({"info": ["OLAT_1/Photos/C03"], "light1": [blob.getvalue()],
                             "unused": [b"not JPEG"]}), tmp_path / "take.parquet")
    spec = {"dataset": "polar", "camera": {"K": [[500, 0, 12], [0, 500, 20], [0, 0, 1]]},
            "transfer": "srgb", "parquet": "take.parquet", "parquet_info": "OLAT_1/Photos/C03",
            "rotation_ccw": 1, "lights": [{"id": "one", "frame": "light1", "direction": [0, 0, 1],
                                           "incident_rgb": [1, 1, 1], "capture_gain": 1}]}
    path = tmp_path / "take.json"
    write_json(path, spec)
    frame = Take(path).render({"one": [1, 1, 1]})
    assert frame.shape == (40, 24, 3)
    assert frame[:, :8, 0].mean() > .5
    assert frame[:, -8:, 0].mean() < .01


def test_measured_room_roster_enforces_disjoint_splits(tmp_path):
    from reverse_cinematography.model import measured_cohort

    study = tmp_path / "rooms.json"
    rooms = {"train": ["a"], "val": ["b"], "test": ["c"]}
    write_json(study, {"rooms": rooms})
    for split, (room,) in rooms.items():
        write_json(tmp_path / "prepared" / split / "record.json",
                   {"room": room, "split": split, "id": split, "dataset": "split-measured",
                    "fit_protocol": "one", "baseline_protocol": "two"})
    assert {row["room"] for row in measured_cohort(tmp_path, study, ("train", "val"))} == {"a", "b"}
    rooms["test"].append("a")
    write_json(study, {"rooms": rooms})
    with pytest.raises(ValueError, match="Room crosses splits"):
        measured_cohort(tmp_path, study, ("train", "val"))
