"""Record landmark-scale eye detail and build a local sourcing gallery."""
from collections import Counter
from hashlib import sha256
from html import escape

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from source_stills import ROOT, read_json, write_json
from split_measured_pilot import find_eyes


def screen(data):
    counts = Counter()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,
                                        max_num_faces=1,min_detection_confidence=.5) as mesh:
        for slug,film in data.items():
            for role, still in film["stills"].items():
                path = ROOT/still["path"]
                assert still["sha256"]==sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as source:
                    rgb = source.convert("RGB")
                _,eyes = find_eyes(np.asarray(rgb),mesh)
                eye_data = {}
                for name,eye in eyes.items():
                    preview = ROOT/"eye-previews"/slug/role/f"{name}.png"
                    preview.parent.mkdir(parents=True,exist_ok=True)
                    rgb.crop(tuple(eye["box"])).save(preview)
                    eye_data[name] = {"diameter_px":round(eye["landmark_radius_px"]*2,1),
                                      "box":eye["box"],"preview":str(preview.relative_to(ROOT))}
                best = max((item["diameter_px"] for item in eye_data.values()),default=None)
                if best is None:
                    status = "No landmark detection"
                elif best < 14:
                    status = "Below the 14 px iris sizing cue"
                else:
                    status = "Iris sizing cue met"
                still["eyes_screen"] = eye_data
                still["largest_estimated_iris_diameter_px"] = best
                still["eye_screen_status"] = status
                counts[status] += 1
    return counts


def open_fit(image, w, h):
    with Image.open(image) as path:
        img=path.convert("RGB")
    img.thumbnail((w,h),Image.Resampling.LANCZOS)
    return img


def preview(data):
    for name, subset in ((1,list(data.items())[:6]),(2,list(data.items())[6:])):
        cell_w,cell_h=302,204
        sheet=Image.new("RGB",(cell_w*4,cell_h*3),(19,21,24))
        draw=ImageDraw.Draw(sheet)
        font=ImageFont.load_default(size=14)
        for pos,(slug,film) in enumerate(subset):
            for j,(role, still) in enumerate(film["stills"].items()):
                col,row=2*(pos%2)+j,pos//2
                x,y=col*cell_w,row*cell_h
                name_tag=f"{film['title']}  ·  {role}"
                draw.text((x+8,y+4),name_tag,fill="white",font=font)
                main=open_fit(ROOT/still["path"],cell_w-12,126)
                sheet.paste(main,(x+(cell_w-main.width)//2,y+24))
                if still["eyes_screen"]:
                    for k,(side,eye) in enumerate(still["eyes_screen"].items()):
                        with Image.open(ROOT/eye["preview"]) as path:
                            img=path.convert("RGB")
                        # Nearest-neighbor enlargement makes the archived image pixels explicit.
                        img=img.resize((52,52),Image.Resampling.NEAREST)
                        origin=x+80+82*k
                        sheet.paste(img,(origin,y+149))
                        draw.text((origin+54,y+167),f"{eye['diameter_px']:.0f}",fill="white",font=font)
                else:
                    draw.text((x+61,y+169),"No landmark detection",fill="#ddbb88",font=font)
        sheet.save(ROOT/f"eye-review-{name}.jpg",quality=89)


def gallery(data):
    cards = []
    for film in data.values():
        pictures = []
        for key,still in film["stills"].items():
            eye_detail = "".join(
                f'<figure><img src="{escape(eye["preview"])}" alt="{escape(side)} eye crop">'
                f'<figcaption>{escape(side)} · {eye["diameter_px"]:g} px</figcaption></figure>'
                for side,eye in still["eyes_screen"].items()
            )
            notes=still.get("review_note","")
            pictures.append(
                f'<article><h3>{key.title()}</h3><a href="{escape(still["path"])}">'
                f'<img loading="lazy" class="frame" src="{escape(still["path"])}" alt="{escape(still["shot"])}"></a>'
                f'<p>{escape(still["shot"])}</p>'
                f'<p>{escape(still.get("prior_reading",""))}</p><p class="meta">{still["width"]} × {still["height"]} · '
                f'<a href="{escape(still["image_url"])}">{escape(still["archive_frame"])}</a></p>'
                f'<div class="eyes">{eye_detail}</div>'
                f'<p class="meta">{escape(still["eye_screen_status"])}'
                f'{". "+escape(notes) if notes else ""}</p></article>'
            )
        cards.append(f'<section><h2>{escape(film["title"])} <small>{film["year"]}</small></h2>'
                     f'<a href="{escape(film["source_page"])}">FilmGrab source</a>'
                     f'<div class="comparison">{"".join(pictures)}</div></section>')
    style = """
:root{color-scheme:dark;background:#151619;color:#eceef1;font:16px/1.5 system-ui}
body{margin:0 auto;padding:1.5rem;width:min(1100px,91vw)}
h1{font-size:clamp(2rem,4vw,3.6rem);line-height:1.06;margin:0 0 .65em}
h2{margin:0}h3{margin:.7rem 0}.frame{display:block;width:100%;max-height:440px;object-fit:contain;background:#0b0b0d}
p{margin:.55rem 0}section{padding:1.6rem 0;border-top:1px solid #40424b}
small,.meta{color:#b8bdcb}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem}
a{color:#a9d5f8}img{border-radius:3px}.eyes{display:flex;flex-wrap:wrap;gap:1rem}
figure{margin:.3em 0}figure img{width:95px;max-width:100%;image-rendering:pixelated}
figcaption{font-size:.8rem;color:#b8bdcb}@media(max-width:700px){.comparison{grid-template-columns:1fr}}
"""
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Reverse Cinematography Film Stills</title>'
            f'<style>{style}</style><body><h1>Reverse Cinematography Film Stills</h1>'
            '<p>Primary and backup frames in their published dimensions. Eye crops show native pixels. '
            'Iris diameters are landmark estimates for triage. A corneal fit requires a visible limbus.</p>'
            + "".join(cards) + "</body></html>")
    (ROOT/"index.html").write_text(html)


def main():
    data=read_json(ROOT/"manifest.json")
    counts=screen(data)
    note_path=ROOT/"review-notes.json"
    if note_path.exists():
        for slug,rows in read_json(note_path).items():
            for role,detail in rows.items():
                data[slug]["stills"][role].update(detail)
    write_json(ROOT/"manifest.json",data)
    preview(data)
    gallery(data)
    print(dict(counts))


if __name__=="__main__":
    main()
