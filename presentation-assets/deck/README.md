# Reverse Cinematography slide deck (source)

Source of the Claude slide-deck artifact (44 slides, 1920×1080).

The [project presentation PDF](../ishayu-slides.pdf) contains the project talk, film appendices, Questions, and closing slide. The full deck source also contains the separate photography competition slides.

- `project/deck.json` – slide order, sections, format
- `project/deck.css` – shared styles (beige #F5F3EE, navy #131C26, blue #2E6DB4; Source Serif 4 / Inter)
- `project/slides/<id>.html` – one slide per file, speaker notes in `<aside>`
- `blob-manifest.json` – maps every `/_blob/<id>` image reference to its file in
  `presentation-assets/reverse-cinematography-presentation-handoff.zip`
  (`handoff_path: null` = image that was already in the deck before the EyeNeRF edit)

Images are served from claude.ai artifact storage, so these HTML files do not render on their own.
