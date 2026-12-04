# Reverse Cinematography presentation handoff

Open the private handoff ZIP and start with `film-roster.csv`. Each row is one still. The raster files, credit, native sample counts, EyeNeRF render status and depth caption are keyed by `still_id`. The roster follows the existing film gallery and puts primary and backup shots together. `index.json` carries the same roster plus the run settings, eligibility counts, and diagnostic fits. `direction-checkpoints.csv` lists the camera azimuth and elevation for all 1,095 archived film checkpoint predictions. The included `asset-hashes.json` lists a SHA-256 digest for each asset.

## Assets to place

- **Film title and frame.** Use `annotated-still.jpg` for a completed EyeNeRF fit. `eye-region-detail.png` is an optional enlarged inset for a wide frame. The two boxes come from the native pixel masks. `still.jpg` is the exact credited frame for all 24 entries.
- **Corneal input panels.** The two `image-*-recovered.png` assets are equirectangular RGB panoramas reconstructed from original film eye pixels. Transparent areas lack observations. The labeled counts refer to native traced pixels in the input, prior to EyeNeRF's filtering and ray batching. The original frame helps locate the masks. EyeNeRF trains with reflected rays sampled from those masks and the original RGB values.
- **EyeNeRF.** Use `eyenerf/view-2-rgb.png` with `eyenerf/view-2-depth.png` for the center. Views 1 and 3 are included. Color is unchanged. Estimated depth is displayed for positive depths with accumulated opacity at least 0.5. Transparent pixels fall outside that support. All three views from a still share one relative display scale. Color scales vary between stills. The depth coverage percentages measure displayed area, and film depth lacks an independent reference.
- **Earlier film lighting and geometry.** `direction-overlay.png` includes every current checkpoint for the still, with its task encoded by marker shape. The backdrop, when present, is the frozen independent fusion relative HDR at EV 0 from the gallery. The HDR PNG and the project’s Full stereo model depth PNG are also supplied as individual files. The stereo model was trained on procedural scenes and uses its own support. `direction-overlay.svg` is available for crisp import.
- **Paper and benchmark figures.** `report/` contains the expanded report and findings. `figures/` includes the camera–cornea diagram, quantitative benchmark figures, and both EyeNeRF capture-6 figures. `diagnostics/` contains the matched film iris-texture and longer-training checks. The editable scientific report remains under `project-results/report/` in the repository.

## Evidence for speaker notes

- **Calibrated direction.** In the expanded frozen FaceOLAT experiment, the primary-camera median measured single-lamp error changed from 13.34° for portraits to 9.48° with the two independent recovered views. The mean of paired person-level median gains was 4.76° with a 95% identity-bootstrap interval of 3.09°–6.81°. Nineteen of 21 people improved. On alternate cameras the mean paired gain was 0.61°. On independent BecomingLit captures, the same expanded frozen comparison changed from 18.31° to 22.11° on 20 qualified exposures from five people. [Scientific findings](https://github.com/Zedonkay/reverse-cinematography/blob/main/project-results/FINDINGS.md)
- **What was ablated.** The main FaceOLAT input comparisons used separate fitted arms on the same split and architecture within each task and training regime. In the frozen regime, DINOv3 ViT-B/16 weights stayed fixed and each input arm trained its own task head. The frozen arms include a full portrait, two recovered eyes alone, and the portrait plus two recovered eyes across four eye representations. The standalone regime used random-init DeiT-Ti/16 end to end with the same task readout, with portrait-only and independent fusion arms. The standalone regime also changes backbone size and optimization. [Report architecture and optimization](https://github.com/Zedonkay/reverse-cinematography/blob/main/project-results/report/paper.tex)
- **Measured task versus film predictions.** Direct checkpoint markers predict dominant direction, mixed checkpoint markers predict an overall lighting centroid when shown a single film still, and matched HDR direction markers predict the brightest direction using labels restricted to the corneal field of view. Every marker is a prediction in camera coordinates. Some markers overlap because they share angles or are close together. [Film predictions archive](https://github.com/Zedonkay/reverse-cinematography/blob/main/project-results/demos/predictions.json)
- **EyeNeRF film results.** Each standard film fit uses two native masks from one exposure with approximate intrinsics, 800 training steps and 41–512 sampled rays per step. Eighteen fits span all 12 films. Thirteen center views have zero displayed depth. The largest center area is 8.2% for *Apocalypse Now*. Its 6,000-step follow-up has 3.4% displayed depth. The *In the Mood for Love* iris-texture check leaves zero displayed depth in both runs. The paper uses a sequence with head movement and the film fits are qualitative. [EyeNeRF results](https://github.com/Zedonkay/reverse-cinematography/tree/main/project-results/eyenerf) · [EyeNeRF paper](https://world-from-eyes.github.io/)

## Access

Use the film assets and any deck that embeds them in a private or class-only workspace. Carry over each original still's credited source. The archive contains class presentation stills, derived panels, and project evidence. The gated capture data and learned weights remain on the workstation.

## Rebuild from the private checkout

With NumPy, Pillow and Matplotlib installed, run from the repository root.

```bash
python3 -m scripts.export_film_presentation presentation-assets/reverse-cinematography-presentation-handoff.zip
```
