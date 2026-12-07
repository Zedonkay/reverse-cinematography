"""Build local contact sheets from FilmGrab's published frame galleries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import threading
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageDraw, ImageFont
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
FILMS = [
    ("moonlight","Moonlight",2016,"2019/03/15/moonlight"),
    ("the-godfather","The Godfather",1972,"2010/07/27/the-godfather"),
    ("get-out","Get Out",2017,"2019/05/08/get-out"),
    ("the-passion-of-joan-of-arc","The Passion of Joan of Arc",1928,"2015/07/14/the-passion-of-joan-of-arc"),
    ("vivre-sa-vie","Vivre sa vie",1962,"2013/11/09/vivre-sa-vie"),
    ("persona","Persona",1966,"2014/04/22/persona"),
    ("come-and-see","Come and See",1985,"2021/07/07/come-and-see"),
    ("a-clockwork-orange","A Clockwork Orange",1971,"2010/07/07/a-clockwork-orange"),
    ("casablanca","Casablanca",1942,"2015/05/29/casablanca"),
    ("battleship-potemkin","Battleship Potemkin",1925,"2014/12/17/battleship-potemkin"),
    ("in-the-mood-for-love","In the Mood for Love",2000,"2013/03/09/in-the-mood-for-love"),
    ("apocalypse-now","Apocalypse Now",1979,"2012/11/10/apocalypse-now")
]
LOCAL = threading.local()


def fetch(url):
    if not hasattr(LOCAL,"http"):
        LOCAL.http = requests.Session()
        LOCAL.http.mount("https://",HTTPAdapter(max_retries=Retry(
            total=3,backoff_factor=.4,status_forcelist=(429,500,502,503,504))))
    result = LOCAL.http.get(url,timeout=(8,24))
    result.raise_for_status()
    return result.content


class Frames(HTMLParser):
    def __init__(self):
        super().__init__()
        self.seen = {}

    def handle_starttag(self, tag, attributes):
        attrs=dict(attributes)
        source=attrs.get("src","")
        if tag=="img" and "bwg-masonry-thumb" in attrs.get("class","") and "/photo-gallery/thumb/" in source:
            stem=Path(unquote(urlsplit(source).path)).stem
            self.seen.setdefault(stem,{"stem":stem,"preview":source,
                                      "original":source.replace("/photo-gallery/thumb/","/photo-gallery/",1)})


def read_json(path):
    return json.loads(path.read_text())


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def list_film(film):
    slug,title,year,endpoint=film
    source=f"https://film-grab.com/{endpoint}/"
    parser=Frames()
    parser.feed(fetch(source).decode("utf-8",errors="replace"))
    if not parser.seen:
        raise ValueError(f"No frame links on {source}")
    return slug,{"title":title,"year":year,"source_page":source,"frames":list(parser.seen.values())}


def thumbnail(task):
    slug,item=task
    p=ROOT/"previews"/slug/(item["stem"]+".jpg")
    if not p.exists():
        data=fetch(item["preview"])
        with Image.open(BytesIO(data)) as im:
            im.verify()
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
    return p


def sheets():
    with ThreadPoolExecutor(max_workers=6) as pool:
        roster=dict(pool.map(list_film,FILMS))
        write_json(ROOT/"source-index.json",roster)
        dest=ROOT/"review"
        dest.mkdir(exist_ok=True)
        for slug, item in roster.items():
            paths=list(pool.map(thumbnail,[(slug,frame) for frame in item["frames"]]))
            ncols=7
            w,h=170,100
            montage=Image.new("RGB",(ncols*w,36+((len(paths)+ncols-1)//ncols)*h),(21,22,25))
            draw=ImageDraw.Draw(montage)
            font=ImageFont.load_default(size=14)
            draw.text((10,8),f"{item['title']} ({item['year']})",fill="#fff",font=font)
            for pos,path in enumerate(paths):
                with Image.open(path) as thumb:
                    thumb.thumbnail((w-5,h-21),Image.Resampling.LANCZOS)
                    x,y=pos%ncols*w,36+pos//ncols*h
                    montage.paste(thumb,(x+(w-thumb.width)//2,y))
                    draw.text((x+6,y+h-21),f"{pos+1:02d}  {path.stem[-25:]}",fill="#eee",font=font)
            montage.save(dest/f"{slug}.jpg",quality=87)
            print(f"{item['title']}: {len(paths)} published frames",flush=True)


def collect():
    roster=read_json(ROOT/"source-index.json")
    choices=read_json(ROOT/"selection.json")
    manifest=ROOT/"manifest.json"
    previous=read_json(manifest) if manifest.exists() else {}
    result={}
    for slug,row in roster.items():
        packaged={}
        for role,selection in choices[slug].items():
            position=selection["position"]
            frame=row["frames"][position-1]
            img=ROOT/"frames"/slug/f"{role}.jpg"
            earlier=previous.get(slug,{}).get("stills",{}).get(role,{})
            cached=img.read_bytes() if img.is_file() and earlier.get("image_url")==frame["original"] else None
            data=cached if cached and sha256(cached).hexdigest()==earlier.get("sha256") else fetch(frame["original"])
            with Image.open(BytesIO(data)) as still:
                still.load()
                size=list(still.size)
                kind=still.format
            if kind!="JPEG":
                raise ValueError((slug,frame,kind))
            img.parent.mkdir(parents=True,exist_ok=True)
            if data is not cached:
                temp=img.with_suffix(".tmp")
                temp.write_bytes(data)
                temp.replace(img)
            packaged[role]={**selection,"path":str(img.relative_to(ROOT)),"width":size[0],"height":size[1],
                            "archive_frame":frame["stem"],"image_url":frame["original"],
                            "sha256":sha256(data).hexdigest(),"timecode":None,"transfer":None}
        result[slug]={"title":row["title"],"year":row["year"],"source_page":row["source_page"],"stills":packaged}
    write_json(ROOT/"manifest.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("sheets","collect"))
    globals()[cli.parse_args().stage]()
