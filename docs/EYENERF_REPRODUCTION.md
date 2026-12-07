# Seeing the World through Your Eyes reproduction

EyeNeRF reconstructs one scene from a sequence of portraits captured by a stationary camera while the subject moves. It reflects camera rays off the cornea, fits a neural radiance field, and jointly refines corneal poses and a separate iris texture field. A radial loss discourages the iris field from absorbing reflected scene structure. This is a multi-frame reconstruction baseline for the project’s reflected-ray and stereo experiments. [Paper](https://arxiv.org/html/2306.09348v2) · [Author implementation and captures](https://github.com/HadiZayer/eyenerf/tree/9005f9a462a4ca5bcaeb1e101008a2e12798c915)

## Replay a released capture

Use an isolated environment with Nerfstudio 1.0.2, a CUDA-enabled PyTorch runtime, and the tiny-cuda-nn revision specified by the authors. Install EyeNeRF from the pinned author checkout. The supplied iris masks, focal lengths and ellipse fits allow these runs to skip the author pipeline for processing new photographs. The staging and cropping commands use the project’s Python environment, with `tifffile` for cropping. Training uses the isolated EyeNeRF environment.

The legacy environment uses Python 3.10, PyTorch 2.2.1, TorchVision 0.17.1, GSplat 0.1.6, and Viser 0.1.21. Build tiny-cuda-nn at `a77dc53ed770dd8ea6f78951d5febe175d0045e9` for the installed GPU. On the workstation, compile its Torch binding as C++17 by updating the two C++14 compiler flags in its local `bindings/torch/setup.py`. This resolves the PyTorch headers’ language requirement. The compatibility environment recorded in the pilot uses PyTorch 2.7.1 with the same Nerfstudio and EyeNeRF revisions.

Run these commands from the project checkout. The paths below match the workstation.

```bash
station=/home/ishayu/reverse-cinematography
work="$station/work/eyenerf-reproduction"
vendor="$station/work/real-data-pilot/vendor/eyenerf"
stage_py="$station/work/real-data-pilot/env/bin/python"
train_py="$work/env/bin/python"

"$stage_py" -m scripts.eyenerf_reproduction stage capture_6 "$work/data/capture_6" \
  --existing-sample "$station/work/semester-project/native-cornea/eyenerf-full"
"$stage_py" -m scripts.eyenerf_reproduction crop \
  "$work/data/capture_6" "$work/data/capture_6-native-centered"

for arm in full fixed-pose no-texture no-radial; do
  "$train_py" -m scripts.eyenerf_reproduction train "$work/data/capture_6-native-centered" \
    "$vendor" "$work/ablation/$arm" --ablation "$arm" || exit
  "$train_py" -m scripts.eyenerf_reproduction render "$work/data/capture_6-native-centered" \
    "$work/ablation/$arm" "$work/renders/$arm" || exit
done
```

The release contains ten photos and 20 masked eye observations in `capture_6`. The release’s train and test manifests for this capture are identical. The optional centered crop retains both principal-point coordinates relative to the sensor center, focal length in pixels, the original mask support, and 16-bit RGB values without resampling. Use the uncropped directory as the training input for a replay at the full released raster size.

The default training budget is the author configuration of 30,000 steps and 4,096 sampled rays per step. `full` uses pose optimization, the learned iris field, and radial weight 0.1. `fixed-pose` freezes the corneal pose parameters. `no-texture` disables the iris field and its radial loss. `no-radial` retains the iris field with radial weight zero. Run all arms with the same staged data, ray budget, and seed. Each output directory records the invocation, data signature and author revision.

## Verified results on the workstation

- `capture-6-author-budget` contains the 30,000-step full run in the PyTorch 2.2.1 runtime. The zero-indexed final checkpoint is step 29,999. Three virtual cameras produced RGB and finite depth files, summarized in `full-novel-views.png`.
- `capture-6-pilot` contains four matched runs at 1,200 steps and 1,024 rays per step. `matched-novel-view-comparison.png` uses the same virtual camera for each run. The raw renders cover all three camera poses.
- The full-budget renders show coarse scene structure with substantial blur and streaking. Their depth maps are qualitative predictions. The released real capture supports a pipeline replay, while matching the paper's reported synthetic SSIM and LPIPS requires a scene with independent reference views.

## Apply the model to a film still

The film adapter creates an independent fit for each still. It uses the two native corneal masks and fitted ellipse centers from the same exposure. The author trainer receives the original RGB at the sampled pixels. Two eye positions provide a small binocular baseline, with the focal length estimated from the film frame. The source frames, masks, and learned checkpoints are workstation inputs.

The film run uses 800 steps with up to 512 rays per step. The author sampler draws without replacement. If geometric filtering and the 13-pixel erosion leave fewer rays, the runner caps the batch at the available pool and records the realized count. Each fit requires usable rays from both eyes. The train and test manifests point to the same exposure so the author data manager can initialize.

Run the following from the project checkout with the variables defined above.

```bash
film="$work/film-stills"
"$stage_py" -m scripts.eyenerf_film "$station" "$film/data"

keys=$("$stage_py" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(k for k,v in d["stills"].items() if v["status"] == "staged"))' "$film/data/index.json")
while IFS= read -r key; do
  "$train_py" -m scripts.eyenerf_reproduction train "$film/data/$key" \
    "$vendor" "$film/runs/$key" --steps 800 --rays 512 --cap-to-observed || exit
  "$train_py" -m scripts.eyenerf_reproduction render "$film/data/$key" \
    "$film/runs/$key" "$film/previews/$key" || exit
done <<< "$keys"
"$stage_py" -m scripts.export_eyenerf_film "$film" "$film/export"
```

The film results are exploratory. A real sequence with head motion adds the viewpoint variation used by the paper. The roster also uses a smaller optimization budget than the released-capture replay. The three virtual cameras are fixed relative to the approximate binocular geometry. Estimated depth is displayed only where the learned field reaches 0.5 accumulated opacity. Opacity measures the model's own prediction and has no independent geometric validation. [Film results and coverage](../project-results/eyenerf/README.md)

The supplemental checks keep the same inputs and virtual viewpoints. One changes the iris-texture field on *In the Mood for Love*. The other raises the training budget for *Apocalypse Now*.

```bash
"$train_py" -m scripts.eyenerf_reproduction train "$film/data/in-the-mood-for-love--primary" \
  "$vendor" "$film/no-texture-check/run" --ablation no-texture --steps 800 --rays 512 --cap-to-observed
"$train_py" -m scripts.eyenerf_reproduction render "$film/data/in-the-mood-for-love--primary" \
  "$film/no-texture-check/run" "$film/no-texture-check/previews"

"$train_py" -m scripts.eyenerf_reproduction train "$film/data/apocalypse-now--primary" \
  "$vendor" "$film/longer-fit-check/run" --steps 6000 --rays 512 --cap-to-observed
"$train_py" -m scripts.eyenerf_reproduction render "$film/data/apocalypse-now--primary" \
  "$film/longer-fit-check/run" "$film/longer-fit-check/previews"

"$stage_py" -m scripts.export_eyenerf_film "$film" "$film/export-with-diagnostics" \
  --diagnostic in-the-mood-for-love--primary no-texture-check \
  --diagnostic apocalypse-now--primary longer-fit-check
```

## Compare a continuous shot with one frame

Choose a close-up from a single shot with a stationary camera, a stable reflected scene, and movement of the subject's head. Extract numbered PNG frames at their native raster size. The sequence adapter keeps frames with two usable eye masks and stages a single-frame control from the middle of the accepted frames. Both arms use the same centered crop and approximate intrinsics. Use a shared camera reference to render identical virtual views. The matched ray budget can be checked in each run's `sampling.json`.

The archived pilot uses the 1440 × 1080 scan of *The Seashell and the Clergyman*. Set `scan` to the source file and run from the project root. The `source` entry of the pilot index records the source URL and SHA-256 digest. [Portable pilot index](../project-results/eyenerf/film-sequence/index.json) · [Credited source scan](https://commons.wikimedia.org/wiki/File:The_Seashell_and_the_Clergyman_(1928).webm)

```bash
pilot="$work/shot-test"
mkdir -p "$pilot/frames"
ffmpeg -ss 2278.0 -i "$scan" -an -t 3 -vf 'fps=5:start_time=0' "$pilot/frames/frame-%03d.png"
"$stage_py" -m scripts.eyenerf_film_sequence "$pilot/frames" "$station" "$pilot/staged"
for steps in 800 2400; do
  for arm in single-frame sequence; do
    run="$pilot/comparison-$steps/$arm"
    "$train_py" -m scripts.eyenerf_reproduction train "$pilot/staged/$arm" \
      "$vendor" "$run" --steps "$steps" --rays 512 --cap-to-observed || exit
    "$train_py" -m scripts.eyenerf_reproduction render "$pilot/staged/$arm" \
      "$run" "$run-views" --camera-reference "$pilot/staged/sequence" || exit
  done
done
"$stage_py" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["source"]))' \
  project-results/eyenerf/film-sequence/index.json > "$pilot/source.json"
MPLBACKEND=Agg "$stage_py" -m scripts.export_eyenerf_film_sequence "$pilot" "$pilot/staged" \
  "$pilot/source.json" "$pilot/export"
```

Use the same depth display threshold for both arms. Coverage reflects the fitted model's opacity. Comparing one frame against a continuous shot varies the diversity and number of observed rays together. A film shot with no measured reference scene supports a qualitative comparison of the predicted output.

## Evaluate separately from the lighting study

For a qualitative replay on the released real capture, compare scene RGB and depth from the same virtual camera poses across ablations. The release has no aligned direct-scene RGB or reference depth for `capture_6`, and its duplicate manifests supply no independent test observations. A short optimization smoke verifies training, while a full comparison needs the long runs and novel-view renders.

For a quantitative comparison, use a procedural scene with known cornea pose, direct-view RGB and metric depth. Reserve identical virtual cameras across all ablations. Separately, continue to use calibrated lamp and HDR benchmarks for direction and radiance. Film stills can illustrate the single-frame reconstructions from this project, while a per-scene EyeNeRF fit needs a sequence with usable head motion.
