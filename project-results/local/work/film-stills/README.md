# Reverse Cinematography film frame intake

The [local gallery](index.html) contains all twelve film titles from the project plan. Each title has a primary and backup JPEG at the published dimensions, native eye crops, a visual lighting reading recorded before model inference, and eye-detail notes.

The frames are direct files from the public FilmGrab galleries. The [manifest](manifest.json) records each gallery and frame URL, archive frame identifier, dimensions and SHA-256. The archive did not identify the transfer or frame timecodes for these files. Published widths range from 717 to 1920 pixels. The collected JPEGs are preserved byte for byte.

MediaPipe estimated at least one iris diameter of 14 px or more in all 24 frames. The size cue is a coarse screen. Shadow-side, occluded, or low-contrast eyes still need visible-limbus review. The eye review sheets show the region at enlarged pixel scale. No lighting predictions or corneal fits ran on the film frames.

[Eye review, films 1–6](eye-review-1.jpg) · [Eye review, films 7–12](eye-review-2.jpg)

## Reproduce

```bash
cd /home/ishayu/reverse-cinematography
film=work/film-stills
pilot=work/real-data-pilot
"$pilot/env/bin/python" "$film/source_stills.py" sheets
"$pilot/env/bin/python" "$film/source_stills.py" collect
PYTHONPATH="$PWD:$PWD/$pilot" "$pilot/env/bin/python" "$film/screen_stills.py"
```

The selection refers to the listed order in the archived [source index](source-index.json). If FilmGrab changes that order, check the chosen archive frame identifiers in the manifest before re-running the listing stage. Keep the frame assets and local gallery under the ignored work directory.
