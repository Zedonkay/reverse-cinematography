# SPLiT eye-label qualification and preparation

This procedure prepares visible iris masks and limbus observations from native SPLiT Faces and Light portraits. The unit of annotation is one eye. The release unit is a portrait paired by stem with its supplied face mask and HDR panorama. Keep the release archive, crops, checkpoints, contact sheets, and dossier in the private study workspace.

## Stage and inventory the release

1. Match `face/`, `mask/`, and `gt_lighting_rect/` by stem. Record the archive SHA-256, native portrait dimensions, mask dimensions, HDR dimensions, and any inventory exceptions. Preserve the native portrait PNGs. The supplied face mask belongs to the face-only estimator and is separate from the optics masks.
2. Use `python -m reverse_cinematography.split_inventory` against the staged release. A panorama failing the dimension check stays documented in the portrait roster. Its eye still qualifies for annotation if the portrait is usable.
3. Identify native eye crop boxes and record them as `[x0, y0, x1, y1]` with exclusive upper bounds in the released raster. All label points and mask pixels use crop coordinates. Leave raw and derived label assets outside Git.

## Generate and check candidate masks

- Use the released EyeNeRF EllSeg checkpoint to propose a complete ellipse. Use a prompted segmenter separately to estimate the actually visible iris. Include the pupil in the visible iris region and exclude eyelids, lashes and sclera.
- Run SAM 2.1 and SAM 3.1 with recorded revisions, checkpoint hashes and native coordinate transforms. For SAM 3.1, compare a box-only pass with the box-and-click pass. Interior positive clicks and supported scleral negative clicks come from image evidence. Use a visible-light semantic model as an independent iris/sclera cue.
- Generate observed limbus points only where the visible iris reaches the sclera. Preserve the complete ellipse as a proposal, including its extrapolation behind the lid. Keep masks and points from each candidate so the reviewer can compare alternatives.
- Compare model variants on fixed, image-only review traces in native pixels. Report how many traces returned an observable boundary, median per-eye point-to-boundary distance, and the fraction of points within the stated tolerance. A small trace audit checks the workflow and cannot establish full-release accuracy.
- Visually review every eye once. Record a selected candidate, a hand correction, or an unobservable decision with a reason. A closed or obscured eye remains in the roster.

## Freeze the second-review queue

Take the union of these rules, including missing or empty candidates. All thresholds below are review triggers. Model scores, soft mask margins, and agreement measures are kept separately.

| Trigger | Rule |
|---|---|
| SAM 2.1 uncertainty | Reported SAM mask score below 0.80, anatomical flag, ineligible candidate, or minimum anatomical overlap below 0.60 |
| SAM 3.1 anatomical uncertainty | Anatomical flag, ineligible candidate, or minimum anatomical overlap below 0.60 |
| SAM 3.1 logit stability | Binary-mask IoU below 0.80 when thresholding the box-and-click logits at −0.5 and +0.5 |
| SAM 3.1 prompt stability | Box-only versus box-and-click mask IoU below 0.80 at the zero-logit cutoff |
| Cross-version mask disagreement | SAM 2.1 versus SAM 3.1 visible-mask IoU below 0.75 |
| Cross-version limbus disagreement | Symmetric 90th-percentile nearest-point distance greater than 0.20 of the native landmark iris radius |
| Previous visual exception | Hand-corrected or marked unobservable on the first pass |
| Agreement controls | Six unflagged eyes per scene type, chosen by fixed hash order before second review |

Anatomical overlap is the minimum of the candidate's IoUs with the RGB iris mask and EllSeg visible-iris mask. The symmetric limbus distance pools nearest-point distances in both directions. Logit and prompt stability are sensitivity checks. Review labels and HDR measurements play no role in setting prompts or matching the masks.

## Review, adjudicate and export

1. Present the source crop, current label, and each alternative to an independent second visual reviewer. Record reviewer model/revision, assignment, action, confidence, and eye-specific evidence. Preserve all votes. The apparent iris–sclera boundary and visible aperture determine the decision.
2. Keep a defensible current label. Substitute an eligible candidate when it materially repairs the visible mask or boundary. Adjudicate unresolved or contested votes with the source crop. Use native points and a visible polygon for a manual correction. If blur or lid occlusion conceals the boundary, record it as unobservable without exporting an analysis mask.
3. Verify that every eye has a terminal disposition, every accepted label maps inside its native crop, and each qualified mask has the crop dimensions. Export a release roster, a per-eye label manifest, a repository-compatible annotations file, the selected native masks, and a traceable review log. Preserve the preceding version and hash the candidate manifest, frozen queue, reviewer votes, and final adjudications.
4. Keep the annotation qualification separate from lighting analysis. Visible arcs can qualify for these labels even when they provide insufficient geometry for a corneal fit. Camera intrinsics, gaze sign, panorama registration, and room labels require independent verification before a measured comparison. The qualification dossier must record any inventory exceptions and the reason an eye was excluded.

## Freeze the optics inputs

Build the optics input roster from the final qualified annotation export. Include only eyes with an accepted or hand-corrected label and a native mask. Omit a portrait when neither eye qualifies. A portrait with one qualified eye enters with that eye alone. Keep original crops and exclusion reasons in the private qualification record.

Record the hashes of the label and annotation inputs. Use the same portrait inclusion decisions across paired conditions after applying the corneal-fit and calibration checks. The optics input roster is the starting pool for those checks.

The local pilot records staged data, prompt runs, editable labels, review evidence, and rerun commands under `work/real-data-pilot/`.
