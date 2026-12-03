"""Measure corneal registration sensitivity and recover unconstrained lamp directions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.sphere import RGB, angular, unit, xyz
from scripts import cornea_tasks_data as eyes
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_ambiguity_physics import accuracy, model_for, normalized, raw_templates, template_kernel
from scripts.lighting_ambiguity_trials import LEVELS, eye_maps
from scripts.polar_calibration_audit import robust_rotation, target, trace


PERTURBATIONS = (3, 6, 12, 20)


def captured_directions(person, heldout, directions, geometry, rotation, templates):
    scores = {name:np.zeros((len(heldout), len(directions)), dtype=np.float32)
              for name in ("traced rays", "raw iris templates", "shuffled glint locations")}
    observed = np.zeros(len(heldout), dtype=bool)
    for side in (0, 1):
        model = model_for(person, side, geometry, rotation)
        response = np.einsum("clp,c->lp", model.data[:, heldout], RGB)
        (raw, _), local_glints = eye_maps(response, model)
        observed |= (directions[heldout] @ model.directions.T).max(axis=1) >= np.cos(np.deg2rad(8))
        expected = normalized(template_kernel(directions, model.directions, 8))
        scores["traced rays"] += normalized(local_glints) @ expected.T
        rng = eyes.rng("absolute-lamp-null", person, side)
        shuffled = np.stack([row[rng.permutation(len(row))] for row in local_glints])
        scores["shuffled glint locations"] += normalized(shuffled) @ expected.T
        support = model.raw_map[1]
        raw_templates_here = normalized(templates[side][:, support])
        scores["raw iris templates"] += normalized(raw[:, 1, support]) @ raw_templates_here.T
    return {name:directions[value.argmax(axis=1)] for name, value in scores.items()}, observed


def optical_sensitivity(people, rows, queries, radiance, geometry, rotation, directions):
    variation = {"registered":rotation, "nominal camera":Rotation.identity()}
    for degrees in PERTURBATIONS:
        for axis, sign in ((0,-1), (0,1), (1,-1), (1,1)):
            axis_angle = np.eye(3)[axis]*np.deg2rad(degrees*sign)
            variation[f"{degrees}° {axis} {sign}"] = Rotation.from_rotvec(axis_angle)*rotation
    scores = {name:np.zeros((len(rows), 2), dtype=np.float32) for name in variation}
    for person in people:
        ids = np.flatnonzero([row["person"]==person for row in rows])
        weights = radiance[ids].reshape(-1, len(directions), 3)
        for side in (0, 1):
            eye = model_for(person, side, geometry, rotation)
            response = np.clip(np.einsum("clp,nlc->npc", eye.data, weights, optimize=True), 0, 1) @ RGB
            _, native = eye_maps(response, eye)
            contrast = normalized(native.reshape(len(ids), 2, -1))
            for key, viewpoint in variation.items():
                rays = (viewpoint*rotation.inv()).apply(eye.directions)
                expected = normalized(queries[ids] @ template_kernel(directions, rays, 8))
                scores[key][ids] += np.einsum("nwp,np->nw", contrast, expected[:, 0]-expected[:, 1])
    output = {name:accuracy(values) for name, values in scores.items()}
    output.update({f"{degrees}°":np.mean([values for name, values in output.items() if name.startswith(f"{degrees}° ")],
                                       axis=0) for degrees in PERTURBATIONS})
    return output


def run(root):
    protocol = read_json(root/"protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(protocol["lamp_degrees"]).T))
    geometry = read_json(eyes.GEOMETRY)
    glints = read_json(eyes.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    sensitivity, test_rows, inverse, coverage, registration = {}, [], {}, [], []
    for fold, roster in enumerate(protocol["folds"], 1):
        test_lamps = roster["test"]["families"]
        omitted = roster["val"]["families"] + test_lamps
        withheld = {protocol["lamp_names"][i] for i in omitted}
        keep = valid & np.array([row["person"] in roster["train"]["people"] and row["lamp"] not in withheld
                                 for row in glints])
        rotation = robust_rotation(reflected[keep], truth[keep])
        registration.append(float(np.rad2deg(rotation.magnitude())))
        available = ~np.isin(np.arange(len(directions)), omitted)
        templates = raw_templates(roster["train"]["people"], geometry, rotation, directions, available)
        prior = unit(directions[roster["train"]["families"]].mean(axis=0))
        for person in roster["test"]["people"]:
            predicted, seen = captured_directions(person, test_lamps, directions, geometry, rotation, templates)
            predicted["training-set direction prior"] = prior
            for name, guesses in predicted.items():
                inverse.setdefault(name, []).extend(angular(guesses, directions[test_lamps]).tolist())
            coverage.extend(seen.tolist())
        folder = root/f"fold-{fold}"
        records = read_json(folder/"rows.json")
        ids = np.flatnonzero([row["split"]=="test" for row in records])
        records = [records[i] for i in ids]
        queries = np.load(folder/"layouts.npy")[ids]
        radiance = np.load(folder/"radiance.npy")[ids]
        scores = optical_sensitivity(roster["test"]["people"], records, queries, radiance, geometry,
                                     rotation, directions)
        np.testing.assert_array_equal(scores["registered"], accuracy(np.load(folder/"optical.npy")[ids]))
        for name, values in scores.items():
            sensitivity.setdefault(name, []).extend(values.tolist())
        test_rows.extend(records)
        print(f"Fold {fold}: replayed {len(records)} pairs and scored {len(test_lamps)*2} actual photos", flush=True)
    results = {}
    for level in LEVELS:
        selected = np.array([row["level"]==level for row in test_rows])
        pairs = [dict(person=row["person"], environment=str(row["family"]))
                 for row, use in zip(test_rows, selected, strict=True) if use]
        reference = np.asarray(sensitivity["registered"])[selected]
        results[level] = {
            "accuracy":{name:float(np.mean(np.asarray(score)[selected])) for name, score in sensitivity.items()},
            "delta_vs_registered":{name:paired_bootstrap(np.asarray(score)[selected]-reference, pairs, 47)
                                   for name, score in sensitivity.items() if name != "registered"},
        }
    include = np.asarray(coverage)
    absolute = {}
    for condition, mask in {"all":np.ones_like(include), "lamp within traced support":include}.items():
        conditional = {}
        for method, raw in inverse.items():
            values = np.asarray(raw)[mask]
            conditional[method] = {"median_degrees":float(np.median(values)), "mean_degrees":float(values.mean()),
                                   "within_15_degrees":float(np.mean(values <= 15))}
        absolute[condition] = {"photos":int(mask.sum()), "lighting_directions":len(directions), "metrics":conditional}
    write_json(root/"calibration"/"report.json", {"code":file_hash(__file__), "registration_angle_degrees":registration,
                                                "layout_ranking":results, "blind_lamp_direction":absolute})
    print(absolute, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study.resolve())


if __name__ == "__main__":
    main()
