# Yale B, USC Light Stage and POLAR preview

Use Yale B for the controlled direction experiment, USC for a cross-release capture demonstration, and the native POLAR preview for a controlled resolution experiment. SPLiT measures whether the same optical cue helps with ordinary portraits. [SPLiT results](GLINT_FUSION.md)

## Matched direction comparison on cropped Yale B

The full cropped archive contains 2,414 direction-labeled frontal images from 38 people at 168 × 192 pixels. The lamp angles are encoded in the filenames. The four previously inspected pilot identities form the development group. The central flash image provides a fixed anchor for each eye and is excluded from scoring. The automatic mode estimates iris anchors with MediaPipe on the central flash and always reads the actual glint pixels at the released resolution. The reviewed mode recovers nine automatic locator failures using central-flash images alone. One subject had too little visible limbus to mark reliably. [Yale B documentation](https://www.cs.yale.edu/cvc/projects/yalefacesB/yalefacesB.html) · [Extended Yale B](https://vision.ucsd.edu/datasets/extended-yale-face-database-b-b) · [Teaching mirror](https://statomics.github.io/HDDA21/svd.pdf)

Both comparators use the same native glint centroids and iris radius. The physical model compares the separation of two reflected rays traced through the Nishino–Nayar cornea. The baseline multiplies normalized image-plane displacement by a single gain fitted on the four development identities. The test uses the six horizontal lamps at ±10°, ±25°, and ±50°. It scores lamp pair separations and reports each person's median error. The comparison therefore tests how much the nonlinear reflection model adds beyond calibrated pixel motion, with approximate intrinsics and a frontal corneal pose prior.

| Iris anchor procedure | Held-out people | Reused lamp pairs | Linear baseline | Catadioptric trace | Median paired change |
|---|---:|---:|---:|---:|---:|
| Automatic | 24 | 700 | 11.64° | 11.18° | −0.29° |
| Automatic + reference image review | 33 | 960 | 11.37° | 10.13° | −1.02° |

Table values for each method are medians across people. The change is the median of the within-person differences. A person-level paired bootstrap on the reviewed cohort gives a descriptive 95% interval of **−1.58° to +0.26°**. Tracing helped 20 of 33 held-out people in that cohort. The difference is small relative to person-to-person variation. The four-person pilot's 6.0° used manual glint review and reports a pooled pair median. The expanded comparison retains automatic glint detection and reports person-level statistics. [Automatic scores](../work/semester-project/yale-expanded/summary.json) · [Reviewed-anchor scores](../work/semester-project/yale-expanded-reviewed/summary.json) · [Anchor review](../work/semester-project/yale-expanded-reviewed/anchor-review.png)

Every available direction was inventoried and all usable eye frames were screened in the wide-angle pass. In the reviewed test cohort, the detector returned forward-traced candidates in 1,182/1,182 eye frames under 30° from the camera axis and 758/1,176 at 60° to under 90°. An automatic hit is a contrast candidate. The wide-angle pass provides detector behavior, while the matched six-lamp sweep provides the primary relative-angle comparison. The archive has missing and flagged strobe frames, and a blocked or blinked eye can still produce a false contrast peak. [Yale capture exceptions](https://www.cs.yale.edu/cvc/projects/yalefacesB/corrupt.html) · [Eye-level measurements](../work/semester-project/yale-expanded-reviewed/eye-observations.json)

## All public USC Light Stage 1 and 2 demo archives

Downloaded and audited all ten archives listed by USC. Nine contain people, including George Randall, whose capture appears in the artifact digitization paper. The headdress is a non-human specimen and appears in the release contact sheet. The instrument exports at 288 × 432 through 480 × 480 or 384 × 576 in these archives. Each archive has a 32 × 16 lighting grid. Both eye crops were decoded across all 512 grid positions for each human capture. The inverse DCT crop decoder was checked against an independently implemented forward dot-product decoder at eight grid positions for every eye.

Use these captures to show familiar changes in facial shading and highlights across indexed lighting conditions. The release uses lossy reflectance-field compression and the original camera intrinsics and camera-to-light transform are unverified. USC is a separate demonstration cohort and contributes no paired angular-error values to Yale's benchmark. [USC archive list](https://vgl.ict.usc.edu/Software/FaceDemo/) · [George Randall and headdress context](https://vgl.ict.usc.edu/Research/DCA/hawkins_debevec_VAST2001.pdf) · [Decoded grid and archive manifest](../work/semester-project/usc-olat/full-grid/summary.json) · [Release contact sheet](../work/semester-project/usc-olat/full-grid/release-inventory.png)

## POLAR preview

The 4K take shows a catchlight crossing about 79 native pixels in each eye as rig azimuth goes from −54° to +54°. The fixed detector found 14/14 glints at native and half linear resolution, 8/14 at quarter resolution, and 0/14 at one-eighth resolution. This is a controlled resolution intervention on one take. The separate 11-identity from-scratch preview measures whether eye crops contain usable information in addition to an eye-masked face. [POLAR project](https://rex0191.github.io/POLAR/) · [Resolution test](../work/semester-project/polar-resolution/summary.json) · [From-scratch comparison](POLAR_STUDY.md)

## Reproduce

```bash
py=work/real-data-pilot/env/bin/python
p=work/semester-project
curl -fL https://raw.githubusercontent.com/statOmics/HDA2020/data/yalefaces_cropped.zip \
  -o "$p/yale-olat/extended-cropped.zip"
"$py" -m scripts.yale_glint_expanded "$p/yale-olat/extended-cropped.zip" "$p/yale-expanded"
"$py" -m scripts.yale_glint_expanded "$p/yale-olat/extended-cropped.zip" "$p/yale-expanded-reviewed" --rescue
"$py" -m scripts.usc_light_stage_screen "$p/usc-olat" "$p/usc-olat/full-grid"
"$py" -m scripts.cornea_talk_assets work/polar-pilot/027/01/C11 work/polar-pilot/glint-check "$p/talk-assets"
```

The USC crop command uses the staged `level2.map` files and the original sample renders generated with the local decoder under `work/semester-project/usc-olat`. The decoder audit records its orientation and numeric checks. The archive and eye imagery stay local.

![Per-person held-out Yale comparison after reference-image review](../work/semester-project/yale-expanded-reviewed/matched-optics.png)
