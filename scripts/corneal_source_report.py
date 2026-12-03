"""Summarize matched source-layout decisions with crossed-cluster uncertainty."""

import argparse
from pathlib import Path

import numpy as np

from reverse_cinematography.io import file_hash, read_json, write_json
from reverse_cinematography.sphere import xyz
from scripts.paper_scale_lightmatch_data import sh_basis


CONTROLS = ("optical solver","raw-template control","shuffled optical control")
SH_MATCH = "second-order SH matching"
FIXED_FUSION = "portrait plus fixed optical score"
PRIMARY = ("scratch portrait","scratch explicit-cornea","scratch hybrid")
RIG_PROTOCOL = Path("/data/ishayu/datasets/reverse-cinematography-lighting-ambiguity/protocol.json")


def lamp_directions(protocol):
    if file_hash(RIG_PROTOCOL) != protocol["layouts"]:
        raise ValueError("The lighting rig protocol changed after the candidates were staged")
    return xyz(*np.deg2rad(np.asarray(read_json(RIG_PROTOCOL)["lamp_degrees"]).T))


def accuracy(logits):
    scores = logits*np.array([1.,-1.])
    return ((scores>0)+.5*(scores==0)).mean(axis=1)


def crossed_interval(difference, rows):
    labels = [np.unique([row[field] for row in rows],return_inverse=True)[1]
              for field in ("person","family","environment")]
    sizes = [labels.max()+1 for labels in labels]
    rng = np.random.default_rng(1684)
    draws = 5000
    count = [rng.multinomial(n,np.full(n,1./n),draws) for n in sizes]
    values = []
    for start in range(0,draws,128):
        block = slice(start,start+128)
        weights = count[0][block][:,labels[0]]*count[1][block][:,labels[1]]*count[2][block][:,labels[2]]
        totals = weights.sum(axis=1)
        present = totals>0
        values.extend(((weights[present] @ difference)/totals[present]).tolist())
    return {"difference":float(np.mean(difference)),"ci95":np.quantile(values,[.025,.975]).tolist(),
            "subjects":int(sizes[0]),"lighting_families":int(sizes[1]),"panoramas":int(sizes[2])}


def summarize(root):
    protocol = read_json(root/"protocol.json")
    rows_by_fold = {}
    predictions = {mode:{} for mode in (*CONTROLS,SH_MATCH)}
    coverage = {}
    invariant = 0.
    basis = sh_basis(lamp_directions(protocol))
    qdata = root/"trials"
    target = root/"summary.json"
    for i in range(1,len(protocol["folds"])+1):
        file = qdata/f"fold-{i}"/"rows.json"
        if not file.is_file():
            continue
        r = read_json(file)
        use = np.flatnonzero([row["split"]=="test" for row in r])
        rows_by_fold[i] = [r[ix] for ix in use]
        margins = np.load(file.parent/"optical.npy")[use]
        for column,method in enumerate(CONTROLS):
            predictions[method][i] = accuracy(margins[:,:,column])
        choices = np.load(file.parent/"queries.npy")
        sh = (choices[:,0]-choices[:,1]) @ basis
        invariant = max(invariant,float(np.abs(sh).max()))
        predictions[SH_MATCH][i] = np.full(len(use),.5)
        coverage[i] = np.load(file.parent/"coverage.npy")[use]
        runs = root/"runs"/f"fold-{i}"
        for filename in sorted(runs.glob("*/*/result.json")):
            target_name = f"{filename.parent.parent.name} {filename.parent.name}"
            result = read_json(filename)
            if len(result["history"])!=24 or result["steps"]!=12336:
                raise ValueError(f"Skipped training budget at {filename}")
            values = np.load(filename.with_name("held-out-adaptation.npy"))
            if values.shape!=(len(use),2) or not np.isfinite(values).all():
                raise ValueError(f"Invalid held-out predictions at {filename}")
            predictions.setdefault(target_name,{})[i] = accuracy(values)
            if target_name=="scratch portrait":
                predictions.setdefault(FIXED_FUSION,{})[i] = accuracy(values+8*margins[:,:,0])
    if not rows_by_fold:
        return
    if invariant > 2e-6:
        raise ValueError(f"Candidate layout SH mismatch: {invariant}")
    all_folds = sorted(rows_by_fold)
    full_count = len(protocol["folds"])
    methods = {}
    for method,data in predictions.items():
        indices = sorted(data)
        n = sum(map(len,data.values()))
        methods[method] = {"folds":indices,"test_pairs":n,"accuracy":float(np.concatenate(list(data.values())).mean())}
    required = [*PRIMARY,"imagenet portrait","imagenet hybrid","scratch implicit-iris","scratch implicit-hybrid"]
    tests = {}
    predeclared = [
        ("optical solver","scratch portrait"),
        (FIXED_FUSION,"scratch portrait"),
        ("scratch explicit-cornea","scratch portrait"),
        ("scratch hybrid","scratch portrait"),
        ("scratch hybrid","scratch explicit-cornea"),
        ("scratch explicit-cornea","scratch implicit-iris"),
        ("scratch hybrid","scratch implicit-hybrid"),
        ("imagenet hybrid","imagenet portrait"),
        ("optical solver","raw-template control"),
        ("optical solver","shuffled optical control"),
        ("optical solver",SH_MATCH),
    ]
    if len(all_folds)==full_count:
        rows = [row for fold in all_folds for row in rows_by_fold[fold]]
        selections = {"all":np.ones(len(rows),dtype=bool),
                      "both-candidate-difference-in-view":np.concatenate([coverage[i] for i in all_folds])>=.65}
        for group, include in selections.items():
            cohort = [row for row, use in zip(rows,include,strict=True) if use]
            scored = {method:np.concatenate([data[i] for i in all_folds])[include]
                      for method,data in predictions.items() if len(data)==full_count}
            comparisons = {f"{left} vs {right}":crossed_interval(scored[left]-scored[right],cohort)
                           for left,right in predeclared if left in scored and right in scored}
            tests[group] = {"pairs":len(cohort),"accuracy":{method:float(value.mean()) for method,value in scored.items()},
                            "paired":comparisons}
    main_results = tests.get("all",{}).get("paired",{})
    primary_contrasts = ("scratch explicit-cornea vs scratch portrait","scratch hybrid vs scratch portrait")
    confirmation = ({name:main_results[name]["ci95"][0]>0 for name in primary_contrasts}
                    if all(name in main_results for name in primary_contrasts) else None)
    write_json(target,{"held_out_folds":all_folds,"expected_folds":full_count,
                       "max_second_order_sh_difference":invariant,"methods":methods,"comparisons":tests,
                       "primary_differences_exclude_zero_in_favor_of_cornea":confirmation,
                       "complete":len(all_folds)==full_count and all(len(predictions.get(name,{}))==full_count
                                                                   for name in required)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    summarize(parser.parse_args().root.resolve())


if __name__ == "__main__":
    main()
