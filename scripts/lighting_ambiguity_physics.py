"""Audit physical layout ranking against raw iris templates and masked face fusion."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.sphere import RGB, xyz
from scripts import cornea_tasks_data as eyes
from scripts.cornea_tasks_study import paired_bootstrap
from scripts.lighting_ambiguity_study import CandidateRanker, SEEDS, score, shading_inputs
from scripts.lighting_ambiguity_trials import EYE_STUDY, LEVELS, VIEWS, eye_maps, quarter_sample, stop_eye
from scripts.polar_calibration_audit import robust_rotation, target, trace


def template_kernel(lamps, rays, degrees):
    return np.exp((lamps @ rays.T - 1) / np.deg2rad(degrees)**2).astype(np.float32)


def model_for(person, side, geometry, rotation):
    basis = np.load(EYE_STUDY / "native-basis" / f"{person}-{side}.npy")
    return eyes.eye_model(geometry[person], geometry[person]["eyes"][side], rotation, basis)


def normalized(values):
    return values / (np.linalg.norm(values, axis=-1, keepdims=True) + 1e-7)


def raw_templates(train, geometry, rotation, lamps, available):
    missing = ~available
    interpolate = template_kernel(lamps[missing], lamps[available], 12)
    interpolate /= interpolate.sum(axis=1, keepdims=True)
    templates = []
    for side in (0, 1):
        value = np.zeros((len(lamps), eyes.GRID**2), dtype=np.float32)
        coverage = np.zeros(eyes.GRID**2, dtype=np.float32)
        for person in train:
            eye = model_for(person, side, geometry, rotation)
            responses = np.einsum("clp,c->lp", eye.data, RGB)
            contrast, _ = eyes.native_contrast(responses[available], eye)
            projection, support = eye.raw_map
            value[available] += (projection @ np.maximum(contrast, 0).T).T
            coverage += support
        value /= np.maximum(coverage, 1)
        value[missing] = interpolate @ value[available]
        templates.append(value)
    return templates


def trial_margins(rows, queries, rgb, geometry, people, rotation, directions, templates, fold):
    methods = ("physical rays", "raw templates", "shuffled physics")
    scores = {view: {mode: np.zeros((len(rows), 2), dtype=np.float32) for mode in methods} for view in VIEWS}
    for person in people:
        selected = np.flatnonzero([row["person"]==person for row in rows])
        if not len(selected):
            continue
        for side in (0, 1):
            eye = model_for(person, side, geometry, rotation)
            weights = rgb[selected].reshape(-1, len(directions), 3)
            values = np.clip(np.einsum("clp,nlc->npc", eye.data, weights, optimize=True), 0, 1) @ RGB
            kept, occluded = stop_eye(eye)
            views = {"native": (values, eye), "quarter": (quarter_sample(values, eye), eye),
                     "occluded": (values[:, kept], occluded)}
            for view, (pixels, model) in views.items():
                (raw, _), contrast = eye_maps(pixels, model)
                expected = normalized(queries[selected] @ template_kernel(directions, model.directions, 8))
                ray_delta = expected[:, 0] - expected[:, 1]
                measured = normalized(contrast.reshape(len(selected), 2, -1))
                scores[view]["physical rays"][selected] += np.einsum("nwp,np->nw", measured, ray_delta)
                control = measured.copy()
                for local, global_index in enumerate(selected):
                    permutation = eyes.rng("ambiguity-physical-shuffle", fold, int(global_index), side).permutation(
                        measured.shape[-1])
                    control[local] = measured[local][:, permutation]
                scores[view]["shuffled physics"][selected] += np.einsum("nwp,np->nw", control, ray_delta)
                raw_support = model.raw_map[1]
                eye_template = normalized(queries[selected] @ templates[side][:, raw_support])
                raw_delta = eye_template[:, 0] - eye_template[:, 1]
                raw_contrast = normalized(raw[:, 1, raw_support].reshape(len(selected), 2, -1))
                scores[view]["raw templates"][selected] += np.einsum("nwp,np->nw", raw_contrast, raw_delta)
    return scores


def face_scores(root, folder, saved, queries, rows, directions, indices):
    face = torch.from_numpy(np.load(folder / "face.npy")).cuda()
    tensors = {"face": face, "shading": torch.from_numpy(shading_inputs(folder, rows, root/"face-pooling")).cuda(),
               "candidates": torch.from_numpy(queries @ template_kernel(directions, directions, 8)).cuda()}
    model = CandidateRanker("face", len(directions), face.shape[-1]).cuda()
    scores = []
    for seed in SEEDS:
        state = torch.load(saved / f"face-{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        scores.append(score(model, tensors, "face", indices, "native")[1])
    return np.mean(scores, axis=0)


def fit_fusion(face, glint):
    values = np.stack((face, glint), axis=-1).reshape(-1, 2)
    labels = np.tile([1., -1.], len(face))
    signed = values * labels[:, None]

    def classification(weight):
        margin = signed @ weight
        objective = np.logaddexp(0, -margin).mean() + .001 * (weight @ weight)
        jacobian = -(signed.T @ np.exp(-np.logaddexp(0, margin))) / len(margin) + .002*weight
        return objective, jacobian

    fit = minimize(classification, [1., 1.], jac=True, bounds=((0., None), (0., None)), method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Could not calibrate on validation trials: {fit.message}")
    return fit.x


def accuracy(scores):
    signed = scores * [1., -1.]
    return ((signed > 0) + .5*(signed == 0)).mean(axis=1)


def run(root):
    spec = read_json(root / "protocol.json")
    directions = xyz(*np.deg2rad(np.asarray(spec["lamp_degrees"]).T))
    geometry = read_json(eyes.GEOMETRY)
    glints = read_json(eyes.GLINTS)
    reflected, valid = trace(glints, geometry, "limbus")
    truth = target(glints)
    aggregate = {view: {} for view in VIEWS}
    combined, calibration = [], []
    for fold, roster in enumerate(spec["folds"], 1):
        folder = root / f"fold-{fold}"
        rows = read_json(folder / "rows.json")
        queries = np.load(folder / "layouts.npy")
        radiance = np.load(folder / "radiance.npy")
        held_out = roster["val"]["families"] + roster["test"]["families"]
        omitted = {spec["lamp_names"][i] for i in held_out}
        keep = valid & np.asarray([row["person"] in roster["train"]["people"] and row["lamp"] not in omitted
                                   for row in glints])
        rotation = robust_rotation(reflected[keep], truth[keep])
        available = ~np.isin(np.arange(len(directions)), held_out)
        templates = raw_templates(roster["train"]["people"], geometry, rotation, directions, available)
        validation = np.flatnonzero([row["split"] == "val" for row in rows])
        test = np.flatnonzero([row["split"] == "test" for row in rows])
        ids = np.r_[validation, test]
        selected = [rows[i] for i in ids]
        scores = trial_margins(selected, queries[ids], radiance[ids], geometry,
                              roster["val"]["people"] + roster["test"]["people"],
                              rotation, directions, templates, fold)
        face = face_scores(root, folder, root/"runs"/f"fold-{fold}", queries, rows, directions, ids)
        published_optics = np.load(folder / "optical.npy")[ids]
        np.testing.assert_allclose(scores["native"]["physical rays"], published_optics, atol=5e-6)
        rows_val = len(validation)
        coefficients = fit_fusion(face[:rows_val], scores["native"]["physical rays"][:rows_val])
        calibration.append({"fold": fold, "fit": coefficients.tolist(), "n_validation": rows_val})
        combined.extend([{**rows[i], "fold": fold, "index": int(i)} for i in test])
        for view in VIEWS:
            controls = scores[view]
            controls["masked face"] = face
            controls["face + optical score"] = coefficients[0]*face + coefficients[1]*controls["physical rays"]
            for mode, values in controls.items():
                aggregate[view].setdefault(mode, []).append(accuracy(values[rows_val:]))
        print(f"Fold {fold}: verified native optical replay and calibrated fusion on {rows_val} validation pairs", flush=True)
    views = {view: {mode: np.concatenate(values) for mode, values in metrics.items()}
             for view, metrics in aggregate.items()}
    by_level = {}
    for level in LEVELS:
        subset = np.array([row["level"] == level for row in combined])
        rows = [dict(person=row["person"], environment=str(row["family"])) for row, take in zip(combined, subset) if take]
        by_level[level] = {}
        for view, metrics in views.items():
            comparisons = (("physical rays", "masked face"), ("physical rays", "raw templates"),
                           ("physical rays", "shuffled physics"), ("face + optical score", "masked face"))
            by_level[level][view] = {
                "accuracy": {method: float(np.mean(vector[subset])) for method, vector in metrics.items()},
                "paired": {f"{method} vs {reference}": paired_bootstrap(
                    metrics[method][subset] - metrics[reference][subset], rows, 23) for method, reference in comparisons},
            }
    output = root / "physics"
    write_json(output / "report.json", {"code": file_hash(__file__), "fits_on_validation": calibration,
                                       "result": by_level})
    write_json(output / "scores.json", {"pair": combined, "views": {
        view: {mode: values.tolist() for mode, values in metrics.items()} for view, metrics in views.items()
    }})
    print(by_level["face-matched"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.output.resolve())


if __name__ == "__main__":
    main()
