"""Present every archived film still beside the available eye, lighting, and gaze outputs."""

import argparse
from html import escape
from pathlib import Path
from shutil import copy2
from textwrap import fill

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from reverse_cinematography.io import file_hash, read_json, write_json


INTAKE = Path("work/film-stills").resolve()
EARLIER = Path("/data/ishayu/datasets/reverse-cinematography-controlled-20261123/film")
ANALYSIS = Path("/data/ishayu/datasets/reverse-cinematography-film-analysis")
FONT = Path("/usr/share/fonts/truetype/dejavu")
RESAMPLE = getattr(Image, "Resampling", Image)

STYLE = """
:root{color-scheme:dark;--paper:#111517;--panel:#191d20;--line:#353c41;--text:#f5f0e8;--muted:#b5c1c5;--accent:#ecbf85;font:16px/1.53 system-ui}
*{box-sizing:border-box}html{scroll-padding-top:1rem}body{margin:0 auto;width:min(1340px,94vw);background:var(--paper);color:var(--text)}
header{padding:3rem 0 1.65rem;border-bottom:1px solid var(--line)}h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.08;margin:.15em 0 .28em}h1{font-size:clamp(2.6rem,6.5vw,5.4rem)}h2{font-size:clamp(1.9rem,4vw,3.3rem)}h3{margin:.1rem 0 .16rem;font-size:1.18rem}h4{margin:1rem 0 .48rem;font-size:1rem}
p{margin:.45rem 0}.lead{color:var(--muted);max-width:74ch}.counts{color:var(--accent);margin-bottom:.5rem}.muted,figcaption,small{color:var(--muted)}
nav{display:flex;flex-wrap:wrap;gap:.5rem 1.2rem;padding:1.08rem 0 1.4rem;border-bottom:1px solid var(--line)}a{color:var(--accent);text-underline-offset:.24em}a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
section{border-bottom:1px solid var(--line);padding:1.65rem 0 2.35rem}.pair,.media,.eyes,.maps{display:grid;gap:.9rem;grid-template-columns:repeat(2,minmax(0,1fr))}
article{padding:1rem;background:var(--panel);border:1px solid var(--line);border-radius:.4rem;min-width:0}.media{margin:.75rem 0}
figure{margin:0;min-width:0}figure a{display:block;background:#0b0e10;border-radius:.22rem;overflow:hidden}img{display:block;width:100%;height:auto}
.media img{aspect-ratio:16/10;object-fit:contain}.eyes img{height:98px;object-fit:contain;image-rendering:pixelated}.maps{grid-template-columns:repeat(3,minmax(0,1fr))}.maps img{aspect-ratio:2;object-fit:contain;image-rendering:pixelated}
figcaption{font-size:.79rem;margin:.3rem 0 .25rem}.note{padding:.5rem .65rem;border-left:2px solid #987451;font-size:.93rem}
details{border-top:1px solid var(--line);margin-top:.85rem;padding-top:.65rem}summary{cursor:pointer;color:#f5e2c9;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:.86rem;margin:.5rem 0}th,td{text-align:left;padding:.36rem .32rem;border-bottom:1px solid var(--line)}td.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}.raw{display:flex;gap:.3rem .9rem;flex-wrap:wrap;font-size:.83rem;margin:.8rem 0}
footer{padding:1.6rem 0 3rem}.sheets{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem}
.board-card{padding:.8rem}.board-card img{aspect-ratio:1600/1536}
@media(max-width:1240px){.boards .pair{grid-template-columns:1fr}}
@media(max-width:960px){.pair{grid-template-columns:1fr}article{padding:.8rem}}
@media(max-width:500px){.maps,.sheets{grid-template-columns:repeat(2,1fr)}.media{gap:.55rem}header{padding-top:2rem}}
"""


def figure(path, caption):
    uri, label = escape(path, quote=True), escape(caption)
    return (f'<figure><a href="{uri}"><img loading="lazy" src="{uri}" alt="{label}"></a>'
            f'<figcaption>{label}</figcaption></figure>')


def copy_asset(root, src, subpath):
    output = root / subpath
    output.parent.mkdir(parents=True, exist_ok=True)
    copy2(src, output)
    return subpath


def annotate_eye(raw, fit_dir, side, chosen, box, glint, destination):
    with Image.open(raw) as image:
        rgba = image.convert("RGB")
    with np.load(fit_dir, allow_pickle=False) as fields:
        points = fields["limbus_xy_crop"]
    # Magnify the native pixels for display before drawing the fit and the detected highlight.
    scale = 3
    result = rgba.resize((rgba.width * scale, rgba.height * scale), RESAMPLE.NEAREST)
    draw = ImageDraw.Draw(result)
    for x, y in points:
        draw.ellipse((scale*x-1, scale*y-1, scale*x+1, scale*y+1), fill="#6ee4be")
    if side == chosen and glint.get("pixel") is not None:
        x, y = (np.asarray(glint["pixel"]) - box[:2]) * scale
        draw.ellipse((x-7, y-7, x+7, y+7), outline="#ffd394", width=2)
    result.save(destination)


def show_conditional(frame, heat_path, destination):
    with Image.open(frame) as src:
        image = src.convert("RGB")
        image.thumbnail((1280, 720))
    values = np.load(heat_path, allow_pickle=False)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite gaze heatmap in {heat_path}")
    normalized = np.maximum(values, 0) / max(float(values.max()), 1e-9)
    heat = Image.fromarray(normalized.astype(np.float32)).resize(image.size, RESAMPLE.BILINEAR)
    power = np.asarray(heat).clip(0, 1)[..., None] * .48
    tone = np.asarray(image, dtype=np.float32) * (1-power) + np.array([255., 170., 61.]) * power
    Image.fromarray(np.rint(tone).astype(np.uint8)).save(destination, quality=89)


def probability(value):
    return f"{value:.2%}" if value >= .0001 else "<0.01%"


def fit_summary(fit, chosen, glint):
    lines = []
    for side, eye in fit["eyes"].items():
        label = side.replace("image-", "Image ")
        if eye["status"] == "geometry accepted":
            data = eye["main"]
            choice = " · selected" if side == chosen else ""
            lines.append(
                f"{label}{choice} · {data['native_pixels']:,} native pixels · "
                f"{data['tilt_deg']:.1f}° limbus tilt · {data['rms_px']:.2f} px fit residual · "
                f"{data['solid_angle_fraction']:.1%} hemisphere coverage · {data['gaze_sign']}"
            )
        else:
            lines.append(f"{label} · {eye['reason']}")
    if glint.get("pixel") is not None:
        spread = f" · {glint['spread_deg']:.1f}° perturbation spread" if "spread_deg" in glint else ""
        xy = ", ".join(f"{p:.1f}" for p in glint["pixel"])
        lines.append(f"Compact-highlight check · {glint['status']} at native pixel ({xy}){spread}")
    else:
        lines.append(f"Compact-highlight check · {glint['status']}")
    return "<ul>" + "".join(f"<li>{escape(line)}</li>" for line in lines) + "</ul>"


def methods_table(light, old):
    cells = []
    for name, (azimuth, elevation) in light["estimates"].items():
        label = name.replace("Learned HDR face-cornea", "Learned HDR portrait + cornea")
        label = label.replace("Learned HDR face-only", "Learned HDR portrait only")
        label = label.replace("Learned HDR cornea-only", "Learned HDR cornea only")
        if name == "Gated sparse fusion" and light.get("sparse_fusion_gate") != "accepted":
            label += " · SPLiT fallback"
        cells.append(f'<tr><th scope="row">{escape(label)}</th>'
                     f'<td class="num">{azimuth:+.1f}°</td><td class="num">{elevation:+.1f}°</td></tr>')
    shift = old.get("peak_shift_deg")
    comparison = (f'<p class="muted">Fixed dense fusion moved the SPLiT peak by {shift:.1f}°.</p>'
                  if shift is not None else "")
    gate = light.get("sparse_fusion_gate")
    if gate and gate != "accepted":
        comparison += f'<p class="muted">Sparse fusion gate · {escape(gate)}.</p>'
    return ('<table><thead><tr><th>Lighting method</th><th class="num">Azimuth</th>'
            '<th class="num">Elevation</th></tr></thead><tbody>' + "".join(cells)
            + "</tbody></table>" + comparison)


def shot_card(root, key, title, role, still, shot, fit, reading):
    folder = f"assets/{key}"
    source = INTAKE / still["path"]
    if file_hash(source) != still["sha256"]:
        raise ValueError(f"Original frame changed for {key}")
    light = read_json(ANALYSIS / "light" / f"{key}.json")
    gaze = read_json(ANALYSIS / "gaze" / f"{key}.json")
    original = copy_asset(root, source, f"{folder}/original.jpg")
    overlay = copy_asset(root, ANALYSIS / "gaze" / f"{key}.jpg", f"{folder}/gaze-overlay.jpg")
    conditional = f"{folder}/conditional-heatmap.jpg"
    show_conditional(source, ANALYSIS / "gaze" / f"{key}-heatmap.npy", root / conditional)
    chosen = fit["selected_eye"]
    frames = figure(original, "Original frame · click for the full archive raster")
    frames += figure(overlay, f"Gaze-LLE · {probability(gaze['in_frame_probability'])} in-frame score")
    eyes = []
    for side, details in still["eyes_screen"].items():
        image = EARLIER / "labels" / "native" / f"{key}--{side}.png"
        name = copy_asset(root, image, f"{folder}/{side}.png")
        label = side.replace("image-", "Image ") + f" eye · {details['diameter_px']:.1f} px iris estimate"
        eyes.append(figure(name, label))
        if side == chosen:
            marked = f"{folder}/selected-eye-fit.png"
            annotate_eye(image, EARLIER / "fits" / f"{key}.npz", side, chosen,
                         shot["eyes"][side]["box"], light["glint"], root / marked)
            label = "Selected limbus samples"
            if light["glint"].get("pixel") is not None:
                label += " · amber ring marks a detected highlight"
            eyes.append(figure(marked, label))
    maps = []
    optional = [
        (EARLIER / "maps" / key / "face-crop.png", "SPLiT analysis crop"),
        (EARLIER / "fits" / f"{key}-mask.png", "Selected visible iris mask"),
        (EARLIER / "maps" / key / "visibility.png", "Directions sampled by the cornea"),
        *((Path(path), name) for name, path in light["images"].items()),
    ]
    for src, caption in optional:
        if src.is_file():
            copied = copy_asset(root, src, f"{folder}/{src.name}")
            maps.append(figure(copied, caption))
    machine_readable = [
        (ANALYSIS / "light" / f"{key}.json", "Lighting estimates", "lighting.json"),
        (ANALYSIS / "gaze" / f"{key}.json", "Gaze estimates", "gaze.json"),
        (ANALYSIS / "gaze" / f"{key}-heatmap.npy", "Gaze heatmap array", "gaze-heatmap.npy"),
        (EARLIER / "fits" / f"{key}-source.json", "Camera and native crop metadata", "camera.json"),
    ]
    if chosen is not None:
        machine_readable.append((EARLIER / "fits" / f"{key}.npz", "Corneal samples and visibility", "cornea.npz"))
    dense = EARLIER / "maps" / key / "maps.npz"
    if dense.is_file():
        machine_readable.append((dense, "Dense lighting arrays", "lighting-maps.npz"))
    write_json(root / folder / "fit-details.json", fit)
    pointers = []
    for src, caption, name in machine_readable:
        asset = copy_asset(root, src, f"{folder}/{name}")
        pointers.append(f'<a href="{asset}">{caption}</a>')
    pointers.append(f'<a href="{folder}/fit-details.json">Fit diagnostics and focal-length sweep</a>')
    vector = ", ".join(f"{v:+.2f}" for v in gaze["l2cs_camera_xyz"])
    board = analysis_board(root / folder, title, role, still, fit, light, gaze)
    explanation = (
        f'<p class="muted">L2CS gaze vector in camera coordinates ({vector}), with '
        f'{gaze["l2cs_consensus_spread_deg"]:.1f}° crop-and-flip spread. '
        'The conditional heatmap displays the model’s preferred image region if a target is in frame.</p>'
    )
    return (
        f'<article id="{key}"><h3>{role.title()}</h3><p class="muted">{escape(still["shot"])}</p>'
        f'<p><a href="{folder}/{board}">Open full-size analysis board</a></p>'
        f'<div class="media">{frames}</div><p class="muted">{still["width"]} × {still["height"]} '
        f'· {escape(still["archive_frame"])} · <a href="{escape(still["image_url"], quote=True)}">FilmGrab JPEG</a></p>'
        f'<p><strong>Before inference</strong> {escape(still["prior_reading"])}</p>'
        f'<p class="note"><strong>Shot reading</strong> {escape(reading)}</p>'
        f'<h4>Native eye evidence</h4><div class="eyes">{"".join(eyes)}</div>'
        f'<details><summary>Corneal fit and highlight checks</summary>{fit_summary(fit, chosen, light["glint"])}'
        f'<p class="muted">{escape(still.get("review_note", ""))}</p></details>'
        f'<h4>Lighting maps</h4><div class="maps">{"".join(maps)}</div>'
        f'<details><summary>Lighting angles and fusion</summary>{methods_table(light, fit)}</details>'
        f'<details><summary>Gaze direction and conditional heatmap</summary>{explanation}'
        f'{figure(conditional, "Conditional gaze heatmap · inspect alongside the in-frame score")}</details>'
        f'<div class="raw">{"".join(pointers)}</div></article>'
    )


def font(size, bold=False):
    return ImageFont.truetype(str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def contact(root, titles, metrics, page):
    sheet = Image.new("RGB", (1600, 1135), "#15191b")
    draw = ImageDraw.Draw(sheet)
    draw.text((36, 22), "Reverse cinematography", font=font(38, True), fill="#faf3eb")
    draw.text((37, 74), f"Film stills · {page} of 2  /  Primary and backup frames", font=font(21), fill="#c4cdd0")
    for index, (slug, film) in enumerate(titles):
        col, row = index % 2, index // 2
        x, y = 36 + col*778, 130 + row*329
        draw.text((x, y), film["title"], font=font(26, True), fill="#f6e9dc")
        draw.line((x, y+40, x+740, y+40), fill="#475157")
        for offset, (role, item) in enumerate(film["stills"].items()):
            x0 = x + offset*377
            key = f"{slug}--{role}"
            with Image.open(root / f"assets/{key}/original.jpg") as source:
                image = ImageOps.contain(source.convert("RGB"), (362, 215))
            draw.rectangle((x0, y+51, x0+361, y+265), fill="#080b0c")
            sheet.paste(image, (x0+(362-image.width)//2, y+51+(215-image.height)//2))
            draw.text((x0, y+274), f"{role.title()} · {item['width']} × {item['height']}", font=font(18), fill="#e8b981")
            fit = metrics[key]
            coverage = []
            if fit["face"] is not None:
                coverage.append("SPLiT map")
            if fit["selected_eye"] is not None:
                coverage.append("corneal map")
            if not coverage:
                coverage.append("LightMatch lighting estimate")
            draw.text((x0, y+300), " · ".join(coverage), fill="#ced8d9", font=font(16))
    sheet.save(root / f"contact-sheet-{page}.jpg", quality=91, optimize=True)


def direction_panel(draw, x, y, width, height, estimates):
    left, right = x + 46, x + width - 27
    top, bottom = y + 22, y + height - 82
    center = (left + right) / 2
    horizon = (top + bottom) / 2
    draw.rectangle((left, top, right, bottom), outline="#526065")
    draw.line((left, horizon, right, horizon), fill="#384147")
    draw.line((center, top, center, bottom), fill="#384147")
    tick = font(15)
    for value, xpos in (("−180°", left), ("0°", center), ("+180°", right)):
        draw.text((xpos, bottom + 4), value, fill="#bac5c7", font=tick, anchor="mt")
    for value, ypos in (("+90°", top), ("0°", horizon), ("−90°", bottom)):
        draw.text((left - 5, ypos), value, fill="#bac5c7", font=tick, anchor="rm")
    entries = (
        ("LightMatch first-order centroid", "LightMatch centroid", "#ecbf85"),
        ("Sparse corneal glint", "Corneal glint", "#6ee4be"),
    )
    for index, (method, label, color) in enumerate(entries):
        if method not in estimates:
            continue
        azimuth, elevation = estimates[method]
        px = left + (azimuth + 180) * (right - left) / 360
        py = top + (90 - elevation) * (bottom - top) / 180
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color, outline="#111517", width=1)
        draw.text((x + 19, bottom + 28 + index * 24),
                  f"{label}  ·  {azimuth:+.1f}° azimuth  {elevation:+.1f}° elevation",
                  fill=color, font=font(17))


def analysis_board(folder, title, role, still, fit, light, gaze):
    sheet = Image.new("RGB", (1600, 1536), "#15191b")
    draw = ImageDraw.Draw(sheet)
    heading, caption, note = font(27, True), font(21), font(20)
    text, muted, accent = "#f5eee5", "#c4cdd0", "#ecbf85"
    draw.text((36, 24), title, font=font(42, True), fill=text)
    draw.text((36, 82), f"{role.title()} still · {still['width']} × {still['height']} archived raster",
              font=font(23), fill=muted)

    def panel(col, y, height, label, filename=None, reason=None, resampling=RESAMPLE.NEAREST):
        x = 36 + col * 515
        width = 497
        draw.rectangle((x, y, x + width - 1, y + height - 1), fill="#080b0c")
        if filename:
            with Image.open(folder / filename) as source:
                image = ImageOps.contain(source.convert("RGB"), (width, height), method=resampling)
            sheet.paste(image, (x + (width - image.width) // 2, y + (height - image.height) // 2))
        elif reason:
            draw.multiline_text((x + width / 2, y + height / 2), reason, font=note, fill=muted,
                                align="center", anchor="mm", spacing=8)
        draw.text((x, y + height + 8), label, font=caption, fill=text)
        return x, width

    panel(0, 132, 270, "Original frame", "original.jpg", resampling=RESAMPLE.LANCZOS)
    score = probability(gaze["in_frame_probability"])
    panel(1, 132, 270, f"Gaze-LLE · {score} in-frame score", "gaze-overlay.jpg", resampling=RESAMPLE.LANCZOS)
    x, width = panel(2, 132, 270, "Estimated light directions")
    direction_panel(draw, x, 132, width, 270, light["estimates"])

    draw.text((36, 451), "Native eye evidence", font=heading, fill=text)
    for col, side in enumerate(("image-left", "image-right")):
        diameter = still["eyes_screen"][side]["diameter_px"]
        panel(col, 492, 202, f"{side.capitalize()} eye · {diameter:.1f} px iris", f"{side}.png")
    chosen = fit["selected_eye"]
    if chosen:
        panel(2, 492, 202, f"Selected {chosen} eye · limbus fit", "selected-eye-fit.png")
    else:
        reasons = "\n\n".join(fill(f"{side.capitalize()} · {eye['reason']}", width=41)
                              for side, eye in fit["eyes"].items())
        panel(2, 492, 202, "No eye passed the corneal fit checks", reason=reasons)

    draw.text((36, 745), "Lighting maps", font=heading, fill=text)
    for col, label in enumerate(("Portrait only", "Cornea only", "Portrait + cornea")):
        draw.text((36 + col * 515, 794), label, font=heading, fill=accent)
    missing_face = "SPLiT found no usable portrait crop" if fit["face"] is None else ""
    missing_eye = "No qualifying corneal fit" if chosen is None else ""
    fusion_reason = "\n".join(filter(None, (missing_face, missing_eye)))
    rows = (
        (841, "Frozen SPLiT and geometric projection", (
            ("SPLiT", "SPLiT", missing_face),
            ("Dense corneal projection", "Corneal projection", missing_eye),
            ("Fixed dense fusion", "Fixed dense fusion", fusion_reason),
        )),
        (1155, "Learned HDR", (
            ("Learned HDR face-only", "Learned HDR portrait only", missing_face),
            ("Learned HDR cornea-only", "Learned HDR cornea only", missing_eye),
            ("Learned HDR face-cornea", "Learned HDR portrait + cornea", fusion_reason),
        )),
    )
    for y, row_title, maps in rows:
        draw.text((36, y), row_title, font=note, fill=muted)
        for col, (method, label, reason) in enumerate(maps):
            source = light["images"].get(method)
            panel(col, y + 33, 225, label, Path(source).name if source else None,
                  reason=reason or "No saved map")
    draw.text((36, 1491), "Positive angles point image-right and up. All lighting and gaze outputs are estimates.",
              font=note, fill=muted)
    name = "analysis-board.jpg"
    sheet.save(folder / name, quality=93, optimize=True)
    return name


def build(root):
    films = read_json(INTAKE / "manifest.json")
    shots = read_json(EARLIER / "labels" / "shots.json")
    old = read_json(EARLIER / "maps" / "metrics.json")
    readings = read_json(EARLIER / "interpretations.json")
    coverage = read_json(ANALYSIS / "coverage.json")["methods"]
    expected = {f"{slug}--{role}" for slug, film in films.items() for role in film["stills"]}
    if len(films) != 12 or len(expected) != 24 or set(shots) != expected or set(old) != expected:
        raise ValueError("Expected a complete set of 24 stills from twelve films")
    root.mkdir(parents=True, exist_ok=True)
    sections, board_sections, links = [], [], []
    for slug, film in films.items():
        title = escape(film["title"])
        links.append(f'<a href="#{slug}">{title}</a>')
        cards, board_cards = [], []
        for role, still in film["stills"].items():
            key = f"{slug}--{role}"
            cards.append(shot_card(root, key, film["title"], role, still, shots[key], old[key],
                                   readings[slug][role]))
            folder = f"assets/{key}"
            board = figure(f"{folder}/analysis-board.jpg", f"{film['title']} · {role} · open at full size")
            board_cards.append(f'<article class="board-card" id="{key}"><h3>{role.title()}</h3>{board}'
                               f'<p><a href="{folder}/original.jpg">Original frame</a> · '
                               f'<a href="index.html#{key}">Analysis details</a></p></article>')
        sections.append(f'<section id="{slug}"><h2>{title} <small>({film["year"]})</small></h2>'
                        f'<div class="pair">{"".join(cards)}</div></section>')
        board_sections.append(f'<section id="{slug}"><h2>{title} <small>({film["year"]})</small></h2>'
                              f'<div class="pair">{"".join(board_cards)}</div></section>')
    all_film = list(films.items())
    for page in (1, 2):
        contact(root, all_film[(page-1)*6:page*6], old, page)
    copy2(root / "assets/the-passion-of-joan-of-arc--primary/analysis-board.jpg",
          root / "joan-of-arc-analysis.jpg")
    proposals = []
    for path in sorted((EARLIER / "review").glob("limbus-*.jpg")):
        asset = copy_asset(root, path, f"assets/review/{path.name}")
        proposals.append(figure(asset, f"Eye segmentation proposals · sheet {path.stem.rsplit('-', 1)[-1]}"))
    details = (
        f'<footer><details><summary>Original SAM 2.1 and SAM 3.1 segmentation proposals</summary>'
        f'<p class="muted">Each sheet puts the native iris pixels beside the candidate boundaries from both segmenters.</p>'
        f'<div class="sheets">{"".join(proposals)}</div></details><p><a href="#top">Back to the films</a></p></footer>'
    )
    intro = (
        f'<header id="top"><p class="counts">12 films · 24 frames · {coverage["Dense corneal projection"]} corneal maps</p>'
        '<h1>Reverse cinematography</h1><p class="lead">Original film stills, eye measurements, lighting predictions, '
        'and gaze estimates in one film-by-film view. Click any image to open it at its saved size.</p>'
        '<p class="lead">Positive lighting angles point image-right and up. Corneal maps show the camera-facing '
        'hemisphere and the sampled directions have a separate visibility mask. Film camera intrinsics '
        'were estimated. The archived stills have no measured light positions or gaze targets.</p>'
        '<p><a href="boards.html">View all 24 analysis boards</a></p></header>'
    )
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Reverse cinematography · Film stills</title>'
            f'<style>{STYLE}</style><body>{intro}<nav aria-label="Film titles">{"".join(links)}</nav>'
            f'<main>{"".join(sections)}</main>{details}</body></html>')
    (root / "index.html").write_text(html, encoding="utf8")
    boards_html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>Film analysis boards</title>'
        f'<style>{STYLE}</style><body class="boards"><header id="top"><p class="counts">12 films · 24 stills</p>'
        '<h1>Film analysis boards</h1><p class="lead">Open any board to see it at full size. '
        'The original frames and per-shot diagnostics are linked below each board.</p>'
        '<p><a href="index.html">Open the detailed film gallery</a></p></header>'
        f'<nav aria-label="Film titles">{"".join(links)}</nav><main>{"".join(board_sections)}</main>'
        '<footer><a href="#top">Back to the films</a></footer></body></html>'
    )
    (root / "boards.html").write_text(boards_html, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.output.resolve())
