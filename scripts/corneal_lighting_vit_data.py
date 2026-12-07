"""Stage portrait and independently recovered two-eye RGB for one matched lighting split."""

import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from torch.nn import functional as F

from reverse_cinematography.io import file_hash, product, read_json, workspace_lock, write_json
from scripts import corneal_source_scale_train as source
from scripts import corneal_source_sweep as sweep

ROOT = Path("work/corneal-lighting-vit")
SOURCE = Path("work/corneal-source-scale")
EYES = Path("work/corneal-stereo-study/stereo")
PRIOR = Path("/data/ishayu/datasets/reverse-cinematography-paper-scale")
BASE = PRIOR / "runs/fold-1/scratch/combined/best-adaptation.pt"
PORTRAIT_SIZE = 128
TOKENS = 16
TRAIN = 12288
VIEW_NAMES = ("portrait", "left", "right")


def split():
    kinds = ("train", "val", "test")
    originals = {f: read_json(SOURCE / "trials" / f"fold-{f}" / "rows.json") for f in (1, 5)}
    val = [(1, i) for i, row in enumerate(originals[1]) if row["split"] == "val"]
    test = [(f, i) for f, person in ((1, "038"), (5, "042")) for i, row in enumerate(originals[f])
            if row["split"] == "test" and row["person"] == person]

    def rows(refs):
        return [originals[f][i] for f, i in refs]

    holdouts = rows(val + test)
    exclude_people = {r["person"] for r in holdouts}
    exclude_locations = {r["family"] for r in holdouts}
    groups = {}
    for i, row in enumerate(originals[1]):
        if row["split"] == "train" and row["person"] not in exclude_people and row["family"] not in exclude_locations:
            key = row["person"], row["environment"], row["render_draw"]
            groups.setdefault(key, []).append((1, i))
    if set(map(len, groups.values())) != {6}:
        raise ValueError("Incomplete matched fill ratio groups")
    chosen = np.random.default_rng(487).choice(len(groups), size=TRAIN // 6, replace=False)
    roster = list(groups.values())
    train = [ref for index in chosen for ref in roster[index]]
    indices = {"train": train, "val": val, "test": test}
    rows_by_split = {s: rows(ref) for s, ref in indices.items()}
    for field in ("person", "environment", "family"):
        group = [{row[field] for row in rows_by_split[key]} for key in kinds]
        if len(set.union(*group)) != sum(map(len, group)):
            raise ValueError(f"Shared {field} across downstream splits")
    prior = read_json(PRIOR / "pairs/protocol.json")
    trained_people = set(prior["folds"][1]["train_people"])
    if exclude_people & trained_people:
        raise ValueError("A development or test person was used to train the frozen base")
    seen_environments = set()
    for person in trained_people:
        for row in read_json(PRIOR / "pairs" / person / "rows.json"):
            if row["split"] in ("train", "val") or row["stage"] == "adaptation":
                seen_environments.add(row["panorama"])
    if seen_environments & {r["environment"] for r in rows_by_split["test"]}:
        raise ValueError("A test panorama was used to train or select the frozen base")
    validation_overlap = seen_environments & {r["environment"] for r in rows_by_split["val"]}
    return indices, rows_by_split, {"base_training_people": sorted(trained_people),
                                   "base_selection_overlap_with_development_panoramas": len(validation_overlap),
                                   "base_selection_overlap_with_test_panoramas": 0}


def load_frozen_base(device):
    state = torch.load(BASE, weights_only=True, map_location="cpu", mmap=True)["weights"]
    weights = {name.removeprefix("image.").replace("patch_embed.patch_embed.", "patch_embed."): weight
               for name, weight in state.items() if name.startswith("image.")}
    model = timm.create_model("vit_base_patch16_dinov3", pretrained=False, num_classes=0, img_size=PORTRAIT_SIZE)
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).to(device).eval()


def encode(base, rgb):
    if rgb.shape[-1] != PORTRAIT_SIZE:
        rgb = F.interpolate(rgb, (PORTRAIT_SIZE, PORTRAIT_SIZE), mode="bilinear", align_corners=False)
    mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = base.forward_features((rgb - mean) / std)[:, base.num_prefix_tokens:]
    rows = PORTRAIT_SIZE // 16
    return F.adaptive_avg_pool2d(tokens.transpose(1, 2).reshape(len(tokens), 768, rows, rows), (4, 4)).flatten(2).transpose(1, 2)


@torch.inference_mode()
def stage(root, device):
    partitions, groups, separation = split()
    refs = sum((partitions[s] for s in partitions), [])
    rows = [dict(r, split=s, source_fold=f, source_index=i)
            for s in partitions for r, (f, i) in zip(groups[s], partitions[s], strict=True)]
    specs = {fold: read_json(SOURCE / "trials" / f"fold-{fold}" / "provenance.json") for fold in (1, 5)}
    maps = {fold: read_json(EYES / f"fold-{fold}" / "provenance.json") for fold in specs}
    for fold, spec in specs.items():
        if maps[fold]["inputs"]["source"] != spec["signature"]:
            raise ValueError(f"Fold {fold} eye images originate in another lighting corpus")
    spec = {"code": file_hash(__file__), "task_pretrained_checkpoint": str(BASE), "base_digest": file_hash(BASE),
            "trial_signatures": {str(k): v["signature"] for k, v in specs.items()},
            "rgb_signatures": {str(k): v["signature"] for k, v in maps.items()},
            "optical_input": "Separate camera-frame spherical RGB views with measured apertures",
            "counts": {s: len(p) for s, p in partitions.items()}, **separation}
    with product(root / "dataset", spec) as out:
        if out is None:
            return
        base = load_frozen_base(device)
        roster = sorted({row["person"] for row in rows})
        people = np.asarray([roster.index(row["person"]) for row in rows])
        basis = source.load_basis(roster, device)
        native_eye = {f: np.load(EYES / f"fold-{f}" / "portrait-independent.npy", mmap_mode="r") for f in specs}
        all_targets = {f: np.load(SOURCE / "trials" / f"fold-{f}" / "illumination.npy", mmap_mode="r") for f in specs}
        lamps = np.asarray(specs[1]["inputs"]["directions"])
        families = np.asarray([f for f, _ in refs])
        ids = np.asarray([i for _, i in refs])
        fields = np.empty((len(rows), len(lamps), 3), dtype=np.float16)
        for f, source_rows in all_targets.items():
            mask = families == f
            fields[mask] = source_rows[ids[mask]]
        brightness = torch.from_numpy(fields).to(device)
        portraits = np.lib.format.open_memmap(out / "portrait.npy", "w+", dtype=np.uint8, shape=(len(rows), 3, PORTRAIT_SIZE, PORTRAIT_SIZE))
        eyes = np.lib.format.open_memmap(out / "eyes.npy", "w+", dtype=np.uint8, shape=(len(rows), 2, 3, 32, 32))
        tokens = np.lib.format.open_memmap(out / "frozen.npy", "w+", dtype=np.float16, shape=(len(rows), 3, TOKENS, 768))
        for start in range(0, len(rows), 96):
            batch = np.arange(start, min(start + 96, len(rows)))
            raw = np.empty((len(batch), 12, 32, 32), dtype=np.uint8)
            for f, source_rows in native_eye.items():
                mask = families[batch] == f
                raw[mask] = source_rows[ids[batch[mask]]]
            a = raw[:, :3] * (raw[:, 3:4] > 0)
            b = raw[:, 4:7] * (raw[:, 7:8] > 0)
            eye_rgb = np.stack([a, b], axis=1)
            rgb = source.render_portraits(batch, people, brightness, basis, device)
            rgb = F.interpolate(rgb, (PORTRAIT_SIZE, PORTRAIT_SIZE), mode="area")
            portrait = (rgb * 255).round().clamp(0, 255).byte()
            portraits[batch] = portrait.cpu().numpy()
            eyes[batch] = eye_rgb
            for k, image in enumerate((portrait, torch.from_numpy(a).to(device), torch.from_numpy(b).to(device))):
                tokens[batch, k] = encode(base, image.float() / 255).cpu().half().numpy()
            if start % 960 == 0 or start + 96 >= len(rows):
                print(f"Staged {len(batch) + start:,}/{len(rows):,} matched portraits and eye pairs", flush=True)
        np.save(out / "illumination.npy", fields)
        np.save(out / "directions.npy", lamps)
        write_json(out / "rows.json", rows)
        for field in (portraits, eyes, tokens):
            field.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with workspace_lock(args.root / "stage-lock"):
        stage(args.root, "cuda")


if __name__ == "__main__":
    main()
