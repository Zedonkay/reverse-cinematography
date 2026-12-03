"""Stage a matched angular calibration experiment and score its held-out runs."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, product, read_json, write_json
from scripts import cornea_tasks_data as optics, corneal_source_sweep as sweep
from scripts import corneal_source_personal_calibration as calibration
from scripts.corneal_source_scale_compare import at_false_alarm_rate


ARMS = ("shared-pose", "personal-pose")


def stage(source, output, fold):
    original = (source / "trials" / f"fold-{fold}").resolve()
    provenance = read_json(original / "provenance.json")
    directions = np.asarray(provenance["inputs"]["directions"])
    rows = read_json(original / "rows.json")
    geometry, glints, rig = map(read_json, (optics.GEOMETRY, optics.GLINTS, sweep.RIG))
    registration = calibration.fold_registration(fold, geometry, glints, rig, directions, rows)
    spec = {"source": provenance["signature"], "code": file_hash(Path(__file__)),
            "projector": file_hash(Path(calibration.__file__)), "glints": file_hash(optics.GLINTS),
            "geometry": file_hash(optics.GEOMETRY), "directions": directions.tolist(), "fold": fold,
            "known_lamps_per_eye_cap": calibration.LAMP_BUDGET}
    with ExitStack() as stack:
        staging = [stack.enter_context(product(output / arm / "trials" / f"fold-{fold}", {**spec, "arm": arm}))
                   for arm in ARMS]
        if all(destination is None for destination in staging):
            return
        maps = np.load(original / "rays.npy", mmap_mode="r")
        illumination = np.load(original / "illumination.npy", mmap_mode="r")
        destination = [np.lib.format.open_memmap(path / "rays.npy", mode="w+", dtype=np.float16, shape=maps.shape)
                       if path is not None else None for path in staging]
        people = np.asarray([row["person"] for row in rows])
        excluded, reserved_by_person = {}, {}
        for person in np.unique(people):
            at = np.flatnonzero(people == person)
            view = geometry[person]
            reserved = set()
            for side, eye in enumerate(view["eyes"]):
                samples = [r for r in glints if r["person"] == person and r["eye"] == side]
                known = np.flatnonzero([r["calibration_lamp"] for r in samples])
                check = np.flatnonzero([not r["calibration_lamp"] for r in samples])
                basis = np.load(calibration.EYE_STUDY / "native-basis" / f"{person}-{side}.npy")
                projected = calibration.measure_eye(eye, view, basis, samples, known, check,
                                                    registration, directions, illumination[at].astype(np.float32),
                                                    calibration.LAMP_BUDGET)
                channels = slice(6 * side, 6 * (side + 1))
                if projected is None:
                    for array in destination:
                        if array is not None:
                            array[at, :, channels] = maps[at, :, channels]
                else:
                    matched, lamps, _details = projected
                    reserved.update(lamps)
                    for array, values in zip(destination, matched, strict=True):
                        if array is not None:
                            array[at, :, channels] = values
            reserved_by_person[person] = sorted(reserved)
            held = [i for i in at if rows[i]["split"] in ("val", "test")]
            for name in ("key", "fill"):
                nearest = (np.asarray([rows[i][name] for i in held]).reshape(-1, 3) @ directions.T).argmax(1)
                for i, lamp in zip(held, nearest, strict=True):
                    if rig["lamp_names"][lamp] in reserved:
                        excluded[i] = rows[i]["split"]
            print(f"Fold {fold}, person {person}: {len(at):,} matched calibration renders", flush=True)
        for i in excluded:
            rows[i]["split"] = "reserved calibration direction"
        parts = sweep.folds_parts(rows)
        for path, maps_out in zip(staging, destination, strict=True):
            if path is None:
                continue
            maps_out.flush()
            (path / "illumination.npy").symlink_to(original / "illumination.npy")
            write_json(path / "rows.json", rows)
            write_json(path / "calibration-roster.json", {"reserved_lamps": reserved_by_person,
                       "excluded_from_validation": sum(s == "val" for s in excluded.values()),
                       "excluded_from_test": sum(s == "test" for s in excluded.values()),
                       "splits": {name: len(ids) for name, ids in parts.items()}})


def report(output, destination, folds):
    cases = {}
    for fold in folds:
        matched = {}
        for arm in ARMS:
            folder = output / arm / "trials" / f"fold-{fold}"
            run = output / arm / "runs" / f"fold-{fold}" / "seed-0"
            protocol = read_json(run / "test-report.json")["protocol"]
            history = read_json(run / "history.json")
            if history[-1]["updates_per_model"] != protocol["expected_updates_per_model"]:
                raise ValueError(f"Unfinished budget for fold {fold}, {arm}")
            rows = [r for r in read_json(folder / "rows.json") if r["split"] == "test"]
            if matched and rows != previously:
                raise ValueError("The calibration arms must share the same test rows")
            previously = rows
            matched[arm] = {name: at_false_alarm_rate(np.load(run / f"test-{name}.npy"), rows)
                            for name in protocol["modes"]}
        cases[str(fold)] = {"positive_rows": sum(bool(r["ratio"]) for r in rows), "results": matched}
    write_json(destination, {"scope": "Same eye pixels, architecture, and scored rows. Each arm retrained independently.",
                             "folds": cases})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        report(args.output, args.report, args.folds)
    else:
        for fold in args.folds:
            stage(args.source, args.output, fold)


if __name__ == "__main__":
    main()
