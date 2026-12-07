# Experiment workflow

## Coordinates and calibration

Directions point from the subject to the light. Positive x is image right, positive y is up, and positive z faces the camera. A rectified OpenCV camera vector converts by multiplying its components by `[1, -1, -1]`. A rig position requires subtraction of the subject position before rotation to camera axes. Preserve any known image rotation as part of calibration. Rectify distortion upstream if material, then supply intrinsics and eye boxes in the oriented native image. Keep frames unmirrored. Calibrate once on left, right, and high development captures with known lights.

The [native-resolution calibration audit](CORNEAL_CALIBRATION.md) records which releases supply usable matrices, the shared and per-person calibration comparisons, and how to export original RGB samples as reflected rays before building a learning input.

All scores use one 32 × 64 grid. Rows run from +90° to −90° elevation and columns from −90° to +90° azimuth. Integrated RGB incident energy is divided by the receiving cell's solid angle to produce reference radiance. The same calibrated weights scale dark-corrected, color-corrected basis images. Apply the scene exposure and tone curve to the finished composite. Avoid rotations of registered HDR maps using labels or expected peaks from individual test images.

## Select one take

Save private manifests under the study drive or `data/`. Keep one frontal, neutral, aligned view for each canonical person. Use one workspace root per cohort. ZIP staging previews actual selected member sizes before extraction and respects both free disk space and the default decimal 1 TB budget. Completed products are immutable for the same inputs. Interrupted private temporary products are reclaimed when the CLI resumes. Source files and completed products stay in place.

A ZIP stage manifest has this form. `archive` is relative to the manifest, and `members` are full ZIP member names for just the selected take. An approved direct ZIP URL can instead be supplied via the named `url_env` environment variable with an exact integer `archive_bytes`. URL values stay out of the manifest and log.

```json
{
  "take": "capture-001-front",
  "archive": "capture-001.zip",
  "members": ["capture-001/C06/olat.parquet", "capture-001/C06/calibration.json"]
}
```

```bash
python -m reverse_cinematography stage work/study data/select.json
```

The output contains `disk.json` with compressed size, extracted size, and workspace use. Keep third-party extraction scratch on the same study volume and budget its peak separately before invoking external software such as REDline. After validating retained portraits and documenting reproducible commands, reclaim disposable vendor intermediates and staged archives as needed. Keep source exports reproducible because changing source paths, timestamps, or the study spec invalidates a replay in the same output workspace.

| Source | Selective acquisition and preparation |
|---|---|
| POLAR | Use the approved Baidu release for full subjects. The Hugging Face release is a preview. Select the neutral frontal camera parquet for one identity. Match the exact `parquet_info` release string such as `OLAT_xxx/Photos/C03`, and use JPEG column names for frame IDs. The reader decodes only selected columns and preserves native eye sampling. Apply the release's 90° camera orientation where applicable. Use the release calibration to set transfer and light correspondence. The upstream CLAHE and quarter-resolution path is intended for its relighting pipeline and should be excluded from the native-eye export. [POLAR release](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/README.md) |
| FaceOLAT | Obtain one subject or frontal take from the licensed release. Use the vendor REDline extraction and linear AVIF path, or equivalent high-depth native EXRs with the release calibration. Run RAFT alignment on just the frontal camera and take at `--output-scale-factor 1.0`. Retain the camera orientation and native calibration. `faceolat-manifest` maps the official per-frame table to one camera and the capture filenames in the provided template. Its `light_calibration` keys are the release's one-based active IDs and should include only selected OLAT lights. Use the vendor camera XML, position calibration, per-take re-exposure, black level and color matrix when deriving the calibrated manifest. [FaceOLAT release](https://github.com/prraoo/FaceOLAT) |
| BecomingLit | Use the official `bl-data download PATH --participant ID --sequence SEQUENCE --camera CAMERA` size preview and approved secret. Select the most static usable sequence, and align on development evidence if needed. `becominglit-manifest` uses selected integer/string frame IDs, the sequence's `light_pattern_per_frame.json` and the release's light metadata. Supply `pattern_key` if the pulse array field is named differently. Camera rotation, metric subject center, color calibration, and light energies are explicit. Use a matching duration calibration for the selected pulse frames. Treat this sparse rig as direction-only where width is unresolved. [BecomingLit release](https://github.com/jonathsch/becominglit-dataset) |
| SPLiT Faces and Light | Use approved portrait and registered HDR exports. Import one measured portrait at a time using the manifest below and use `transfer` for held-out rooms. [SPLiT Faces and Light access](https://github.com/costrice/split#split-faces-and-light-dataset) |
| USC FaceDemo | The downloadable release is a DCT-compressed relighting demo. Use the USC software/source to export selected native-size, linear one-light basis images along with the indexed direction vectors. The common `usc` take reader accepts those exports. Replacing that decoder and recovering authoritative intrinsics from its public assets are outside this implementation. Verify catchlight movement and orientation with `optics-pilot`. If original camera intrinsics are unavailable, label the chosen focal estimate and keep results optics-only. [USC archives and source](https://vgl.ict.usc.edu/Software/FaceDemo/) |

The FaceOLAT converter takes the common take fields plus `frame_patterns`, `frame_template` (for example `Cam06/{take}/{take}.{frame:06d}.avif`), and a dictionary `light_calibration` mapping the release IDs to `direction`, `incident_rgb`, `capture_gain` and optional common `id`. BecomingLit additionally takes `light_metadata`, `frames`, and `calibration` with `world_to_cam`, `subject_center_world`, and `color_matrix`. It resolves direction from the rig position and divides the supplied gain by the selected pulse duration.

```bash
python -m reverse_cinematography faceolat-manifest data/take/vendor.json data/take/take.json
python -m reverse_cinematography becominglit-manifest data/take/vendor.json data/take/take.json
```

These are alternative converters. Use the one appropriate to the selected take. Their outputs share this schema. Include the `parquet` and `parquet_info` fields only for POLAR. Use `rotation_ccw` zero by default, with units of quarter-turns. Boxes use exclusive high coordinates and annotations inside them are in native crop pixels.

```json
{
  "dataset": "faceolat",
  "identity": "person001",
  "take": "capture-001",
  "camera": {"id": "Cam06", "K": [[1800, 0, 1050], [0, 1800, 750], [0, 0, 1]]},
  "transfer": "linear",
  "eyes": {
    "image-left": {"box": [650, 510, 760, 590], "prompt_box": [20, 8, 87, 70], "gaze_xy": [-1, 0]},
    "image-right": {"box": [1250, 510, 1360, 590], "gaze_xy": [1, 0]}
  },
  "lights": [
    {"id": "rig01", "frame": "Cam06/001/000013.avif", "direction": [-0.4, 0.2, 0.85],
     "incident_rgb": [1, 1, 1], "capture_gain": 1},
    {"id": "rig02", "frame": "Cam06/001/000014.avif", "direction": [0.4, 0.2, 0.85],
     "incident_rgb": [1, 1, 1], "capture_gain": 1}
  ]
}
```

`capture_gain` scales the capture to the stated baseline `incident_rgb`. Use vendor-derived gains including any exposure/duration correction rather than brightness estimated from the portrait. Optional `black_frame` or `black_level_rgb` changes dark subtraction. Optional `capture_exposure_scale` and `color_matrix` apply in linear camera space before obtaining calibrated RGB. The loader accepts NPY RGB arrays, EXR, HDR, TIFF, ordinary RGB images, and 16-bit RGB PNG. For native sources exceeding 8 bits, use EXR, 16-bit PNG, or NPY. AVIF decoding here follows the release's standard 8-bit RGB export.

## Define and freeze the benchmark

```json
{
  "identities": {"train": ["person001"], "val": ["person002"], "test": ["person003"]},
  "families": {"train": ["window-a"], "val": ["window-b"], "test": ["key-fill-c"]},
  "setups": [
    {"id": "train-left", "family": "window-a", "groups": [{"rig01": [1, 1, 1]}]},
    {"id": "val-right", "family": "window-b", "groups": [{"rig02": [1, 1, 1]}]},
    {"id": "test-key-fill", "family": "key-fill-c", "groups": [
      {"rig01": [1, 1, 1]}, {"rig02": [0.23, 0.23, 0.23]}
    ]}
  ],
  "appearance": {"exposure": 0.8, "tone": "reinhard"},
  "face_max_side": 1024
}
```

This example illustrates the schema. Fill the actual roster and setup list from the plan. The compositor crosses each person with every setup in that person's split. Keep nearby variants, rotated panoramas, and related exposure variants in one family, or set the same `origin` on related families. Use canonical IDs for people and calibrated rig lights. Exact arrangements scaled by a common exposure also trigger a split conflict. Put multiple contiguous rig lights in one group when studying extent. List multiple groups for multi-source scenes. With a small cohort, produce a separate manifest and output root for each fold. The renderer stamps the full study signature so training rejects stale renders under edited specs.

The per-condition face input is shared. Native eye arrays are sliced before reducing the full portrait to the configured long edge. SPLiT runs its official 512 px crop, segmentation, and intrinsic modules on that portrait. Retained products include the processed face, selected native eye, iris mask, valid directions, and maps. The study uses the same appearance curve for all conditions.

## Develop the optical path and freeze fitting

Use a development-only subset with known left, right, and high lights. Run manual and automatic eye workflows with disjoint disposable outputs and compare the resulting fits to manually checked development images. A same-shot gaze hint resolves the twofold weak-perspective limbus ambiguity. The sign must come from eye appearance or capture direction before inspecting lighting outputs. Ambiguous off-axis fits without a reliable hint are excluded. Select the larger valid iris if both eyes fit. Visibility records only cells with a contributing native corneal pixel. Areas outside that support remain zero.

Example fit configurations include `{"backend":"manual"}`, `{"backend":"sam3","device":"cuda","checkpoint":"checkpoints/sam3.pt","revision":"<installed revision>"}`, and `{"backend":"sam2.1","device":"cuda","checkpoint":"checkpoints/sam2.1_hiera_large.pt","revision":"<installed revision>"}`. Use the checkpoint and dependencies from each upstream installation. Use tight crop regions or a box prompt in crop coordinates. For the selected label-blind manual fallback, supply `limbus` with at least eight visible boundary points distributed across the arc and `visible` with a polygon of unobstructed iris. To annotate an already rendered sample, pass `--annotations data/eyes.json` to `prepare`. The outer keys are sample IDs and the next keys are eye names. Annotations can refine prompts, visibility and gaze while retaining the original box. Freeze the fit settings before preparing test images.

```bash
python -m reverse_cinematography optics-pilot work/study data/fit.json --ids person001--train-left
```

Use the optics-only report to record glint direction error and exclusions even if pretrained weights are unavailable. Keep camera assumptions and throughput in the pilot notes. A single usable identity supports this optics pilot.

## Frozen SPLiT and scoring

Use an unmodified upstream checkout and its released checkpoint archive. The code revision used to inspect the API was `b2b559831bb65e54b820fd1d6dd7c0b3a99e8b65`. Place the extracted weight files under `vendor/split/model_files/`. Install the upstream packages in a CUDA environment, using the release's tested versions when needed, including PyTorch 2.1.2, torchvision 0.16.2, OpenCV, antialiased-cnns, tqdm, yacs, MediaPipe with `mp.solutions`, and python-dateutil. Use `--split-python /path/to/split-env/bin/python` if it is a separate environment. The wrapper isolates each batch, hashes the four used weights, uses official preprocessing functions and intrinsic decomposition, then runs just the indoor lighting estimator under inference mode. A missed face is recorded as a shared exclusion. The converted mirror ball is sampled with the same subject-to-light axes used by the calibrated data.

Supply `{}` as `data/metrics.json` for defaults and choose any changes on validation only. At test evaluation, the run locks the metric settings, prepared test provenance and validation-selected checkpoint hashes. Start a distinct documented run for a changed protocol. The report lists each shared exclusion, source detections, paired deltas, per-person and per-family summaries, and results by seed. Direction and width error deltas are treatment minus control, so negative is improvement. Width requires multiple measured reference cells inside the connected half-maximum component. Weighted recall uses all annotated source energy as its denominator. The peak rules, matching tolerance, and fixed region apply across conditions. Geometry-only reports directional measures with its recorded partial support and omits full-field map loss.

The study defaults to 40 epochs, batch size 32, and paired seeds 0, 1 and 2. To restart interrupted training, rerun the identical command. An atomic checkpoint includes the previous completed epoch, optimizer and scheduler state, and the best validation weights. Small fixtures can use one seed and fewer epochs.

## Measured rooms and gallery

Use the [SPLiT eye-label qualification procedure](SPLIT_DATA_QUALIFICATION.md) to stage the release, prepare native eye labels, and record visual verification before selecting a measured cohort.

Measured manifests accept the keys in this example. `pano_to_camera` rotates the panorama convention into study camera axes. Latitude-longitude panoramas run north to south, with azimuth −180° to +180° centered at the forward direction. Annotate `sources` only from independent reference HDR analysis. Omit them to report directional map metrics and dominant-direction error without source-group recovery metrics.

```json
{
  "id": "measured-01",
  "room": "studio-a",
  "identity": "person005",
  "split": "val",
  "image": "portrait.png",
  "panorama": "reference.hdr",
  "pano_to_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "K": [[1700, 0, 960], [0, 1700, 540], [0, 0, 1]],
  "eyes": {"image-left":{"box":[740,420,830,480]}}
}
```

```bash
python -m reverse_cinematography import-portrait work/measured data/measured-01.json
python -m reverse_cinematography prepare work/measured data/fit.json --split-repo vendor/split
python -m reverse_cinematography transfer work/measured runs/transfer data/metrics.json --run runs/study --device cuda
```

If a measured dataset is the only usable cohort and has enough rooms for adaptation, label the imported portraits as `train`, `val`, or `test` by room. Save a roster such as `{"rooms":{"train":["room-a"],"val":["room-b"],"test":["room-c"]}}` and use `train ... --measured` with that roster in place of the OLAT study manifest. Use the same roster with `evaluate`. The report records any identities shared across development and test rooms. This pilot tests room generalization.

If the measured cohort has too few development rooms for adaptation, omit `--run` to choose a fixed blend of .25, .5 or .75 on usable development rooms by solid-angle-weighted log map loss. There must be a disjoint set of test rooms. The report includes room-level results and overlapping people. This is the exploratory transfer fallback.

For a film, use a separate root and a portrait manifest with `id`, `image`, `K`, `eyes`, `prior_reading`, and optional `version` and `timecode`. Include a camera approximation in the notes if needed. Write the prior reading before computing predictions. Make the gallery roster with the command below. Each of the twelve keys accepts `primary` and `backup` sample IDs and `primary_interpretation` and `backup_interpretation` notes. Missing frames and failed fits remain visible. Pass a trained run or use `--transfer-protocol runs/transfer/transfer-protocol.json` to display a frozen SPLiT estimate and its validation-selected fusion.

```bash
python -m reverse_cinematography gallery-template data/films.json
python -m reverse_cinematography import-portrait work/films film_assets/frame.json
python -m reverse_cinematography prepare work/films data/fit.json --split-repo vendor/split
python -m reverse_cinematography gallery work/films data/films.json work/gallery --run runs/study --seed 0
```

Open `work/gallery/index.html` locally. Keep supplied stills and the generated gallery out of Git.
