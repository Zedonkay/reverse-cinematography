# POLAR benchmark and from-scratch models

## Research question

Does modeling the cornea as a mirror recover the known LED direction, and does the physical mapping improve transfer across people, views, and lights? The main test fits a cornea from the limbus and traces glint rays from native pixels in the camera frame. Register those rays to the rig before angular scoring. [Primary catadioptric protocol](SEMESTER_PROJECT.md)

The completed preview controls use three randomly initialized CNNs with the same architecture, initial parameters per seed, training batches, optimizer, and validation checkpoint rule. Face-only sees a portrait with eye regions blacked out before resizing. Eyes-only receives two fixed eye crops. Face + eyes receives both. A crop locator can provide boxes from an all-light reference or a fixed manual review. The lighting network consumes pixels and uses no pretrained features, weights or SPLiT estimates.

Use held-out identities with the same lamp positions to test transfer across people. Cross independent identity splits with disjoint lamp sets to test interpolation to unseen lamp positions. In the approved release, hold whole directional neighborhoods together for a more difficult directional extrapolation test. Use the exact unit direction in the declared reference frame as the target and select learned checkpoints on mean validation angular error. Average seeds within a portrait and report each person's mean error in addition to the overall result. Match raw-eye and reprojected-eye inputs by their native pixel support, experiment cohort and learning budget. Report coverage for the entire cohort and angular errors on the shared fit-eligible subset.

## Release scope and access

The POLAR paper reports 220 subjects, 32 cameras, 16 expressions, and 28.8 million captures. The authors' current download guide says its two research download links contain complete data for over 50 identities and further uploads are on hold. Its Hugging Face preview has 10 partial subjects and one complete subject. Treat the author-approved release as the scope of the full available cohort and report exact coverage by identity, camera, expression, and indexed lamp. [POLAR project](https://rex0191.github.io/POLAR/) · [Download guide](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/README.md#polar-dataset-download) · [Research access form](https://docs.google.com/forms/d/e/1FAIpQLSeYgTIs89mpS1IGkKON4bp_nsq-BqZioAyCerJTt40Wh2MzcQ/viewform)

The authors provided approved Baidu Netdisk shares for research and non-commercial use. They confirmed on Nov. 30, 2026 that they could not offer another mirror while further uploads were on hold. The approved archives are still awaiting a local copy. A native archive or camera Parquet and its calibration metadata are sufficient to begin staging.

Inventory all approved archives before staging. Use every usable released identity in the main frontal-neutral benchmark, with every verified one-light direction in the known-lamp setting. Partition people before training and keep all captures of each test person out of development. Define the additional pose and expression strata from the inventory, then evaluate across them using cameras with verified geometry and visible eyes. Report the number of captured, staged, eligible and scored takes in each stratum. Full ingestion across the paper's stated view and expression product requires additional storage and batch processing. One measured 4K preview expression ZIP is 3.88 GB by itself. Stage selected takes and retain the compact training inputs and source manifests.

For native data, use the released JPEGs or the original JPEG columns exported from the native POLAR Parquet files. Verify the camera-dependent rotation, native dimensions and the match between frame filenames and the author's lamp table. Create one scratch take manifest with the source paths and exact unit vectors in the chosen frame. Use a common documented rig coordinate system for per-camera pilots. Verify the camera-to-rig transform and native intrinsics before scoring an explicit corneal projection or claiming accuracy in the camera coordinate frame. Relative lamp strength, composites and source extent require verified radiometry in addition to geometry. [Published processing pipeline](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/README.md)

The local inventory lists compressed sizes, native Parquet members and possible calibration metadata without extracting ZIP contents. The exporter preserves the indexed and unindexed JPEG columns from one native Parquet.

```bash
py=work/real-data-pilot/env/bin/python
"$py" -m scripts.polar_native inventory /path/to/approved/archives work/polar-native-inventory.json
"$py" -m scripts.polar_native export /path/to/native/camera.parquet /path/to/light_157.txt work/polar-native-take
```

## Public preview results

The public C11/01 study uses 11 identities and 149 indexed lamps per identity. The fixed train, validation and test splits contain 6, 2 and 3 people. The same-lamp study uses all 149 known lamp positions. The held-out-lamp study independently assigns 105 lamps to train, 22 to validation and 22 to test. Both use nominal published rig directions. The partial archives contain 1024 × 750 JPEGs. Subject 027 uses the original 4096 × 3000 preview. [Public archive inventory](https://huggingface.co/datasets/Rex0191/POLAR/tree/77ec5422bc9003c202116575ca7f17a25dd85157) · [Locked identity roster](../work/semester-project/polar-audited/inputs/study.json) · [Held-out lamps](../work/semester-project/polar-audited/inputs/study-held-out-lights.json)

| Mean angular error ↓ | Held-out people · 447 portraits | Held-out people and lamps · 66 portraits |
|---|---:|---:|
| Face only | 9.67° | 10.88° |
| Eyes only | 19.62° | 19.34° |
| Face + eyes | 9.27° | 10.17° |

The combined model improved the average by 0.40° for familiar lamps and 0.71° for held-out lamps. The combined model improved on two of three people in each setting. It improved in two of three seeds with familiar lamps and all three seeds with held-out lamps. The three held-out people provide limited evidence for population-level generalization. This comparison concerns the entire eye patch, including eyelids and local shading. [Per-identity and per-seed scores](../work/semester-project/polar-audited/report/summary.json)

An initial run used frame 000001 for crop placement. Two subjects' unindexed first JPEGs had a different raster orientation from their indexed OLAT frames, which misplaced both eye and face crops. The reported run uses frame 000022 for all takes and the same clockwise rotation for references and scored frames. The correction used visual inspection of source images and kept the original splits, model and training settings. [Indexed-frame crop audit](../work/semester-project/polar-audited/crop-indexed-review.png)

## Reproduce the preview

```bash
semester=work/semester-project
audited="$semester/polar-audited"
native=work/polar-pilot/027/01/C11
py=work/real-data-pilot/env/bin/python

"$py" -m scripts.polar_preview "$semester/polar-preview"
"$py" -m scripts.polar_preview_inputs \
  "$semester/polar-preview" "$native" "$native/light_157.txt" "$audited/inputs"
for take in "$audited"/inputs/[0-9][0-9][0-9].json; do
  "$py" -m reverse_cinematography scratch-stage "$audited/staged" "$take" || exit
done
for setting in study study-held-out-lights; do
  study="$audited/inputs/$setting.json"
  run="$audited/runs/$setting"
  "$py" -m reverse_cinematography scratch-train "$audited/staged" "$study" "$run" --device cuda || exit
  "$py" -m reverse_cinematography scratch-evaluate "$audited/staged" "$study" "$run" --device cuda || exit
done
"$py" -m scripts.polar_scratch_report "$audited/runs" "$audited/report"
```

The stage command takes fixed boxes in the oriented native raster. A take manifest has the following structure. Box entries are exclusive on their upper bounds, eye entries are ordered from image left to right, and a completely occluded eye may occupy a null slot. Paths can be absolute or relative to the manifest.

```json
{
  "take": "027-c11-01",
  "identity": "027",
  "camera": "C11",
  "rotation_ccw": -1,
  "coordinates": "POLAR published rig azimuth/elevation",
  "face": [880, 1280, 2170, 2830],
  "eyes": [[1115, 1845, 1355, 1975], [1790, 1865, 2030, 1995]],
  "frames": [
    {"light": "81", "image": "000086.jpg", "direction": [0, 0, 1]}
  ]
}
```

![From-scratch direction error across the two POLAR preview settings](../work/semester-project/polar-audited/report/preview-benchmark.png)
