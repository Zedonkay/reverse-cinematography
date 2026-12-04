"""Local HTML case studies using only frames and prior notes supplied by the user."""

from html import escape
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .evaluate import fixed_fusion
from .io import atomic_file, ident, linear_to_srgb, manifest, png, read_json
from .model import eligible, infer, load_heads, observe

FILMS = (
    "Moonlight", "The Godfather", "Get Out", "The Passion of Joan of Arc", "Vivre sa vie",
    "Persona", "Come and See", "A Clockwork Orange", "Casablanca", "Battleship Potemkin",
    "In the Mood for Love", "Apocalypse Now",
)


def gallery(root, roster, output, run=None, seed=0, device="cpu", transfer_protocol=None):
    root, output = Path(root), Path(output)
    requested = read_json(roster)
    if set(requested) != set(FILMS):
        raise ValueError("Gallery roster must include all twelve films")
    rows = {}
    for path in sorted((root / "prepared").glob("*/record.json")):
        row = read_json(path)
        if row["dataset"] == "film":
            rows[row["id"]] = {**row, "path": path.parent}
    if run and transfer_protocol:
        raise ValueError("Select trained heads or a locked fixed-fusion protocol")
    heads, config, alpha = {}, {}, None
    if run:
        config, heads, _ = load_heads(run, device)
    if transfer_protocol:
        alpha = read_json(transfer_protocol)["alpha"]
        if alpha not in (.25, .5, .75):
            raise ValueError("Expected a validation-selected fixed fusion weight")
    panels = []
    for title in FILMS:
        item = requested[title]
        cards = []
        for kind in ("primary", "backup"):
            name = item.get(kind)
            if not name:
                continue
            name = ident(name)
            source = root / "rendered" / name
            row = rows.get(name)
            panel = output / name
            panel.mkdir(parents=True, exist_ok=True)
            if not source.exists():
                cards.append(f"<p>{escape(kind.title())} frame pending.</p>")
                continue
            raw = read_json(source / "record.json")
            if raw["dataset"] != "film":
                raise ValueError(f"{name} is not a film frame")
            note = raw.get("prior_reading", "")
            if not note:
                raise ValueError(f"Record a prior lighting reading for {name} before predictions")
            original = next(source.glob("still.*"))
            shutil.copyfile(original, panel / original.name)
            images = [(original.name, "Full still")]
            if row and eligible(row):
                obs = observe(row)
                if run and row["baseline_protocol"] != config["baseline_protocol"]:
                    raise ValueError("Gallery SPLiT checkpoint differs from training")
                for filename, caption in (("face.png", "Face crop"), ("eye.png", "Native eye"), ("iris.png", "Iris mask")):
                    shutil.copyfile(row["path"] / filename, panel / filename)
                    images.append((filename, caption))
                status = "Usable corneal fit"
                maps = {"Corneal reprojection": obs["cornea"], "Visibility": np.repeat(obs["valid"][..., None], 3, -1)}
                if run:
                    for condition, caption in (("face-only", "Face only"), ("cornea-only", "Cornea only"),
                                               ("face-cornea", "Face + cornea")):
                        if (condition, seed) in heads:
                            maps[caption] = infer(heads[(condition, seed)], obs, condition, device)
                else:
                    maps["Frozen SPLiT"] = obs["face"]
                    if alpha is not None:
                        maps["Fixed corneal fusion"] = fixed_fusion(obs["face"], obs["cornea"],
                                                                   obs["valid"].astype(bool), alpha)
                for index, (caption, image) in enumerate(maps.items()):
                    filename = f"map-{index}.png"
                    display = image if caption == "Visibility" else linear_to_srgb(image / (1 + image))
                    png(panel / filename, display)
                    with Image.open(panel / filename) as pic:
                        pic.resize((320, 160), Image.Resampling.NEAREST).save(panel / filename)
                    images.append((filename, caption))
            else:
                status = "Awaiting fit"
                if row:
                    reasons = [fit["reason"] for fit in row["fits"].values() if "reason" in fit]
                    if row.get("baseline_failure"):
                        status = "Face input excluded. " + row["baseline_failure"]
                    else:
                        status = "Fit excluded. " + ", ".join(reasons)
                with np.load(source / "eyes.npz") as eyes:
                    for eye in eyes.files:
                        filename = ident(eye) + "-native.png"
                        png(panel / filename, linear_to_srgb(eyes[eye]))
                        images.append((filename, f"Native eye ({eye})"))
            figures = "".join(f'<figure><img src="{name}/{filename}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>'
                              for filename, label in images)
            meta = " · ".join(str(raw[key]) for key in ("version", "timecode") if raw.get(key))
            cards.append(f"<h3>{escape(kind.title())} {escape(meta)}</h3><p>{escape(status)}</p>"
                         f"<p><b>Prior reading</b> {escape(note)}</p><div>{figures}</div>"
                         f"<p>{escape(item.get(kind + '_interpretation', ''))}</p>")
        panels.append(f"<section><h2>{escape(title)}</h2>{''.join(cards) or '<p>Awaiting a user-supplied frame.</p>'}</section>")
    with atomic_file(output / "index.html") as temp:
        temp.write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><title>Reverse Cinematography</title>
<style>body{background:#181713;color:#e9e4d8;font:17px system-ui;max-width:1100px;margin:3rem auto;padding:0 1rem}
section{border-top:1px solid #58534a;padding:1rem 0}section div{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:0}
img{display:block;max-width:min(440px,85vw);max-height:340px;object-fit:contain}figcaption{margin:.3rem 0 0}</style>
<h1>Reverse Cinematography</h1><p>Directional maps show image left to right and high to low.</p>"""
                        + "".join(panels) + "</html>")
    return output / "index.html"
