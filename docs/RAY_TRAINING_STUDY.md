# Does a corneal ray map help a learned lighting estimator?

The test predicts the direction of a single lamp from a face. We compare pixels at their original iris coordinates with the same samples put into angular coordinates by tracing the camera ray to an ellipsoidal cornea and reflecting it about the surface normal. The learned model combines an eye-masked face estimate with a gated two-eye correction. Both eyes supply intensity, positive local contrast and a validity mask. The shuffled control retains the mask and the distribution of eye intensities and contrasts while destroying their locations within the ray map. [Catadioptric optics](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf) · [Model and projection](../reverse_cinematography/ray_learning.py)

Alzayer et al. also trace rays from portraits off the cornea, refining eye pose and separating iris texture using multiple views. Their pose perturbation studies motivate testing calibration sensitivity and iris appearance explicitly. Our single-portrait benchmark maps eye samples to direction before it trains a predictor. [Seeing the World through Your Eyes](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf)

## What to train

| Comparison | Implementation and precedent |
|---|---|
| **Frozen encoder, trained lighting head** | Train the face projection, unit-direction head and eye correction on held-in people. Use frozen ImageNet ResNet-18 for the matched comparison. Use frozen DINOv2-S spatial tokens for a second pretrained benchmark. For real HDR environments, SPLiT is the closest task-specific released checkpoint. Its diffuse shading and specular features are useful inputs to a head, and our previous SPLiT experiments already fit such corrections. [DINOv2](https://arxiv.org/abs/2304.07193) · [SPLiT](https://costrice.github.io/pdfs/split.pdf) · [Real-scene pilot](GLINT_FUSION.md) |
| **Same architecture, random initialization** | Train the entire ResNet-18 and the same light head with the same examples, labels and eye input conditions. For a larger direction model, SPLiT motivates keeping diffuse face evidence and localized mirror reflections on distinct paths. Learning Illumination from Diverse Portraits motivates predicting source direction alongside low-frequency illumination when paired HDR becomes available. [SPLiT](https://costrice.github.io/pdfs/split.pdf) · [Learning Illumination from Diverse Portraits](https://arxiv.org/abs/2008.02396) |
| **Same pretrained initialization, full fine-tuning** | Update all ResNet-18 layers, keeping the data and head matched. This helps separate initialization from the cost of freezing. SwitchLight pretrains on multimodal appearance and geometry, then fine-tunes a physically structured relighting model on OLAT. [SwitchLight](https://openaccess.thecvf.com/content/CVPR2024/papers/Kim_SwitchLight_Co-design_of_Physics-driven_Architecture_and_Pre-training_Framework_for_Human_CVPR_2024_paper.pdf) |

DINOv3 is a newer dense-feature candidate. The official small checkpoint requires approval. SPLiT releases its trained checkpoint and inference code. Its authors describe about 253,000 training groups rendered with FaceScape heads and Laval HDR environments. Reproducing their full training would require access to FaceScape and regenerating the renders. Recent SynthLight also uses rendered head assets to scale synthetic supervision. [DINOv3](https://arxiv.org/abs/2508.10104) · [Checkpoint access](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) · [SPLiT release](https://github.com/costrice/split#training-not-yet-released) · [SynthLight](https://openaccess.thecvf.com/content/CVPR2025/html/Chaturvedi_SynthLight_Portrait_Relighting_with_Diffusion_Model_by_Learning_to_Re-render_CVPR_2025_paper.html)

## Where larger portrait training sets come from

The established recipe is to combine a measured facial reflectance field under one light at a time with many known environments. Sun et al. captured 22 people under a 304-light rig and rendered their faces under Laval indoor and outdoor HDRIs. LeGendre et al. captured 70 people in multiple expressions and composited OLAT relighting using an HDR environment collection for source-illumination prediction. SwitchLight reports capturing 287 subjects with 137 lights and projecting real and synthetic HDRIs onto those measured samples. With linear, exposure-normalized OLAT and verified labels, the same recipe can support a controlled single-key, key-plus-fill, and multiple-source progression. Each person, capture and environment must stay within its assigned split. [Single Image Portrait Relighting](https://cseweb.ucsd.edu/~ravir/portrait_relighting.pdf) · [Learning Illumination from Diverse Portraits](https://arxiv.org/abs/2008.02396) · [SwitchLight](https://openaccess.thecvf.com/content/CVPR2024/papers/Kim_SwitchLight_Co-design_of_Physics-driven_Architecture_and_Pre-training_Framework_for_Human_CVPR_2024_paper.pdf)

| Dataset | Scale and supervision | Use and access |
|---|---|---|
| **Extended Yale B, cropped** | 2,310 qualified frames across 37 people. Published lamp azimuth and elevation. | Trained and evaluated locally. Use to check subject and lamp generalization at low eye resolution. Crop-camera intrinsics and corneal axes are approximations. The original extended release describes 16,128 images from 28 people across nine poses. [Yale B](https://cvc.cs.yale.edu/cvc/projects/yalefacesB/yalefacesB.html) · [UCSD extended release](https://vision.ucsd.edu/datasets/extended-yale-face-database-b-b) |
| **POLAR public preview** | 6,109 qualified C11 frames from 41 expression takes, 11 people and 149 indexed positions. | Trained locally. Use for expression and broader rig-light coverage. JPEGs supply nominal lamp labels and approximate eye geometry. The partial archives also index another 600 camera-expression takes across the same ten people. [Public archive](https://huggingface.co/datasets/Rex0191/POLAR/tree/77ec5422bc9003c202116575ca7f17a25dd85157) · [Local take screen](../work/semester-project/polar-ray-training/take-screen.json) |
| **POLAR approved release** | Authors' guide cites complete data for over 50 people. Paper reports a 220-person capture effort. | Use one native frontal take per available person first, then add expressions and registered cameras. The authors sent Baidu shares. The browser security gate prevented local acquisition. The native camera-to-rig transform remains unverified. [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_POLAR_A_Portrait_OLAT_Dataset_and_Generative_Framework_for_Illumination-Aware_CVPR_2026_paper.pdf) · [Author release guide](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/README.md#polar-dataset-download) |
| **FaceOLAT** | 139 people, 40 views and 331 light positions in the 3DPR release. | Best independent-subject expansion identified for measured portrait OLAT. Research approval required. Request a frontal subset and calibration first, given the 9 TB full release. [3DPR](https://arxiv.org/abs/2510.15846) · [FaceOLAT access](https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/) · [Processing](https://github.com/prraoo/FaceOLAT) |
| **BecomingLit** | 40 LED positions and explicitly documented metric camera calibration and lighting patterns. | Good independent calibration check. The author tooling supports partial downloads after research access. [Release and format](https://github.com/jonathsch/becominglit-dataset) |
| **USC Light Stage 1–2** | Nine human reflectance fields locally staged. We decoded 512 directional positions per eye pair. | Use for a separate robustness demonstration. Directions are compressed-grid reconstructions with unverified camera registration. [USC gallery](https://vgl.ict.usc.edu/Data/LightStage/) · [Local inventory](PUBLIC_LIGHT_STAGE.md) |
| **LightYourFace-160K** | 165,419 synthetic facial fill-light components on FFHQ source portraits. Each sample has disk offset, distance and size labels. | The pinned train archive is directly downloadable at 25.34 GB. The local edited-validation archive includes 3,006 components and 1,002 edited portraits. Use the isolated render for auxiliary face-only supervision and transfer back to untouched OLAT. Disk parameters describe the added source, and ray-traced corneal glints are unverified for these renders. [ICML 2026 paper](https://arxiv.org/abs/2602.04300) · [Author release](https://huggingface.co/datasets/GOBUNU/LightYourFace-160K/tree/d85d2441758b69c26ae29ef2d2a0e6493ebbe438) |
| **DPR** | 138,135 1024×1024 relit examples with known low-order spherical harmonics. Used for diffuse lighting by Hou et al. | Good face-only supervision if a working copy becomes available. The author-linked Google Drive folder currently returns HTTP 404. [DPR paper and access](https://zhhoper.github.io/version_0/dpr.html) · [Hou et al.](https://openaccess.thecvf.com/content/CVPR2021/papers/Hou_Towards_High_Fidelity_Face_Relighting_With_Realistic_Shadows_CVPR_2021_paper.pdf) |
| **LITORA** | Authors report 140,000 synthesized pairs using 70,000 FFHQ sources and 2,698 HDRIs. | Potential HDR face supervision. At inspection the referenced dataset returned HTTP 401 to anonymous requests. Check the HDR orientation and relighting fidelity if access opens. [Author release](https://github.com/LITORA-bases/LITORA-dataset) |

HumanOLAT is another measured candidate. It offers 21 people with 331 lamps and a 5K full-body acquisition. Check eye sampling on a frontal frame before allocating time to it. Multi-PIE has 337 people and controlled flash conditions. Absolute source-direction scoring requires verifying the flash geometry and acquisition access. [HumanOLAT](https://openaccess.thecvf.com/content/ICCV2025/html/Teufel_HumanOLAT_A_Large-Scale_Dataset_for_Full-Body_Human_Relighting_and_Novel-View_ICCV_2025_paper.html) · [Multi-PIE](https://pmc.ncbi.nlm.nih.gov/articles/PMC2873597/)

The USC Light Stage 6 gallery documents calibration for costumes, helmets and a plant. The subject set for the corneal study comes from USC's earlier face archives. CRED pairs macro eye observations with environment images and iris annotations and requires an access request. It is a candidate for validating iris and reflection separation. [USC gallery](https://vgl.ict.usc.edu/Data/LightStage/) · [CRED](https://github.com/5488287/CRED)

## Protocol and first results

Train on native inputs, select checkpoints by mean validation angular error, then score the same held-out portraits at native and half eye sampling. The face never changes between those resolution conditions. Report the error averaged first within each person and seed, then across people and seeds. Intervals for paired differences resample people and describe this fixed test cohort. The model comparison uses an uncalibrated frontal axis and approximate focal length to test the utility of the ray representation. The independent Yale glint-pair study measures relative angles directly from highlights. [Direct optical check](PUBLIC_LIGHT_STAGE.md)

Yale uses 23 train, six validation and eight test people. The shared-lamp setting has 1,440 / 375 / 495 frames. Its lamp holdout uses test azimuth magnitudes 35° to 60°, validation magnitudes 25° to 30°, and all others for training. That leaves 1,031 / 12 / 125 frames, so the 12-frame model-selection set makes that setting exploratory. The sign of the published Yale azimuth was flipped to align it with image-right. Models ran up to 18 epochs with three paired seeds for ResNet and two for DINOv2. [Yale summary](../work/semester-project/yale-ray-report/summary.json)

| Yale model and eye input | New people | New people and lamps |
|---|---:|---:|
| Scratch, face only | 7.80° | 11.30° |
| Scratch, raw eye | 7.74° | **11.20°** |
| Scratch, traced rays | 7.67° | 13.43° |
| Scratch, shuffled rays | 8.11° | 11.34° |
| Frozen ImageNet, face only | 14.48° | 22.23° |
| Frozen ImageNet, raw eye | 13.31° | 19.10° |
| Frozen ImageNet, traced rays | 13.50° | 19.98° |
| Frozen ImageNet, shuffled rays | 14.58° | 21.25° |
| Fine-tuned ImageNet, face only | 5.29° | 11.99° |
| Fine-tuned ImageNet, raw eye | 5.27° | 11.27° |
| Fine-tuned ImageNet, traced rays | **5.08°** | 12.85° |
| Fine-tuned ImageNet, shuffled rays | 5.41° | 12.13° |
| Frozen DINOv2, face only | 7.95° | 11.34° |
| Frozen DINOv2, raw eye | 7.86° | 11.21° |
| Frozen DINOv2, traced rays | 7.77° | 11.70° |
| Frozen DINOv2, shuffled rays | 7.75° | 11.50° |

The scratch traced-ray model beat the scratch raw-eye model by 0.07° on familiar lamps. The paired person bootstrap interval for tracing minus raw was −0.53° to +0.40°. Under lamp holdout, tracing was worse by 2.23° and had higher error on all eight test people. The frozen DINOv2 head was nearly tied with scratch, and its shuffled control edged out ordered rays on familiar lamps. Full fine-tuning brought the best scores on familiar lamps, and raw eyes still beat traced rays across all four training strategies on held-out lamps.

POLAR keeps the same six train, two validation and three test identities as the earlier, smaller preview. The new exposures add expressions 03, 05 and 07 for the ten partial subjects alongside expression 01. The lamp test holds out both +15° and +30° elevation bands and validates at −15°. The expression test trains on 01/03, validates on 05 and tests on 07, with independent people in all three groups. The three POLAR test people and approximate rig registration limit how broadly these results generalize. The model target is a nominal rig direction and eye coordinates are approximate camera-ray bins. Fit each model for up to 12 epochs with two paired seeds. [POLAR summary and paired differences](../work/semester-project/polar-ray-report/summary.json)

| POLAR model and eye input | New people | New people and lamps | New people and expression |
|---|---:|---:|---:|
| Train / validation / test frames | 3,129 / 1,192 / 1,788 | 1,911 / 144 / 480 | 1,639 / 298 / 447 |
| Scratch, face only | 11.71° | 16.24° | 18.66° |
| Scratch, raw eye | 17.32° | 20.79° | 16.13° |
| Scratch, traced rays | 13.84° | 18.99° | 15.68° |
| Scratch, shuffled rays | 17.66° | 19.12° | 16.78° |
| Frozen ImageNet, face only | 19.70° | 23.94° | 23.87° |
| Frozen ImageNet, raw eye | 18.21° | 23.08° | 23.13° |
| Frozen ImageNet, traced rays | 18.21° | 22.82° | 22.35° |
| Frozen ImageNet, shuffled rays | 19.51° | 23.28° | 22.43° |
| Fine-tuned ImageNet, face only | 8.74° | 13.51° | 11.18° |
| Fine-tuned ImageNet, raw eye | 9.21° | 13.73° | 11.95° |
| Fine-tuned ImageNet, traced rays | **8.69°** | **12.81°** | 12.53° |
| Fine-tuned ImageNet, shuffled rays | 9.32° | 14.93° | **11.16°** |

For the POLAR scratch models, tracing improved on raw eyes on all three settings, with the clearest difference on familiar lamps. There, the traced model still had higher error than the face-only model. Across lamp bands, the fine-tuned ray model beat fine-tuned raw eyes by 0.92° on average, with improvement on one of three people. On the unseen expression, it had higher error than raw eyes for every test person and the shuffled control was numerically best. These results motivate measuring through which parts of the cornea the source is actually observed. The half-resolution intervention on these learned heads changed their errors little overall. In the separate native POLAR optical trial reducing eye resolution to one-quarter or one-eighth degraded glint detection. [Native glint intervention](PUBLIC_LIGHT_STAGE.md)

## Does training on more expressions help?

The three arms use the same six training people, 1,192 validation frames and 1,788 test frames. The single-expression arm has 894 training frames. The full frontal-expression arm has 3,129. A third run gives the single-expression arm a similar maximum update budget to the full dataset, 400 versus 396 optimizer updates. Validation still selects each checkpoint. [All models and budgets](../work/semester-project/polar-ray-report/training-volume.json)

| POLAR model with traced rays | 894 frames, 120 updates | 894 frames, 400 updates | 3,129 frames, 396 updates |
|---|---:|---:|---:|
| Scratch | 19.45° | **10.91°** | 13.84° |
| Frozen ImageNet | 25.05° | 21.66° | **18.21°** |
| Fine-tuned ImageNet | 10.33° | 10.74° | **8.69°** |

More captures improved the traced-ray frozen and fine-tuned models at a similar update budget. For scratch training, the smaller static set with more optimization performed better. The intervention changes expression diversity and image count together, with no change in the number of training people. The result argues for varying training identities independently of expressions in the next cohort.

## Synthetic supervision pilot

I verified the LightYourFace edited-validation archive against the published SHA-256, staged all 3,006 isolated rendered light components and split by source photograph. A randomly initialized ResNet-18 predicted the direction toward the disk center in renderer coordinates. It averaged **6.49°** on 369 components from 123 held-out source photographs, versus **16.85°** for the mean training direction. This uses a separate internal split of the publisher's edited-validation archive. [Synthetic pilot results](../work/semester-project/light-your-face/pilot-run/test.json)

I then initialized only the face backbone from that run, trained a new lighting head and fine-tuned on measured portraits in 48 matched fits. On new Yale people and lamps, the face-only model scored **10.88°**, versus **11.30°** for scratch and **11.99°** for ImageNet fine-tuning. On new POLAR people and lamps it scored **15.08°**, versus **16.24°** for scratch and **13.51°** for ImageNet fine-tuning. Transferring the small synthetic initialization helped face-only prediction in some settings, and ImageNet fine-tuning remained stronger across the POLAR comparisons. The full 165,419-component training release supports the next controlled transfer and training-volume experiments. Corneal-glint fidelity remains unverified in the synthetic images. [Yale transfer scores](../work/semester-project/yale-synthetic-report/summary.json) · [POLAR transfer scores](../work/semester-project/polar-synthetic-report/summary.json)

## One-week scale-up

1. Freeze the identity, lamp and expression partitions and reproduce the comparison with camera matrices, rig transforms and a prespecified minimum usable iris diameter. Keep every take of an identity in the same partition.
2. Fit the face-only model on three nested synthetic-data budgets to estimate a scaling curve. Use calibrated HDR illumination when available or isolated LightYourFace components. Evaluate with untouched measured OLAT and keep the eye branch supervised by measured captures. Fit all three initialization strategies before deciding which architecture to scale.
3. On an approved measured cohort, select paired native and half-resolution inputs and test matched raw eye, traced rays, shuffled rays and face only. Compare against the analytic glint and a learned lamp-frequency baseline, then stratify by mirror coverage, gaze and iris pixels. Use the same test people across arms and publish errors per person, per direction band and per dataset as well as the mean.
4. For the capture-to-real test, preserve a separate SPLiT evaluation with the measured HDR reference. Quantify source recall within the reflected field before interpreting the angular error. Show the catadioptric schematic, the resolution sweep, the held-out model factorial and the real-scene coverage failure in the talk. [Talk outline](TALK_20_MIN.md)

## Reproduce

The run environment used PyTorch 2.7.1 with CUDA 12.8, torchvision 0.22.1, Transformers 5.13.0 and MediaPipe 0.10.21. Stage Yale using the local reviewed reference anchors and the cropped archive. Start new output paths when changing a locked input or source file. Use the POLAR initial identity roster described in the [POLAR runbook](POLAR_STUDY.md).

```bash
py=work/real-data-pilot/env/bin/python
study=work/semester-project
native=work/polar-pilot/027/01/C11

"$py" -m scripts.ray_training_probe stage "$study/yale-olat/extended-cropped.zip" \
  "$study/yale-expanded-reviewed/anchors.json" "$study/yale-ray-training-repro"
"$py" -m scripts.ray_training_probe run "$study/yale-ray-training-repro" "$study/yale-ray-runs-repro"
"$py" -m scripts.dino_ray_probe "$study/yale-ray-training-repro" "$study/yale-dino-runs-repro" --seed-count 2

for expression in 01 03 05 07; do
  "$py" -m scripts.polar_preview "$study/polar-preview" --expression "$expression" --camera C11 || exit
done
"$py" -m scripts.polar_ray_inputs "$study/polar-preview" "$native" "$native/light_157.txt" "$study/polar-ray-training-repro"
"$py" -m scripts.ray_training_probe run "$study/polar-ray-training-repro" "$study/polar-ray-runs-repro" \
  --epochs 12 --batch-size 96 --seeds 0 1 \
  --settings held-out-people held-out-people-and-lamps held-out-people-and-expression
"$py" -m scripts.ray_training_report "$study/polar-ray-report-repro" 'POLAR preview corneal lighting probe' "$study/polar-ray-runs-repro"
"$py" -m scripts.polar_training_size "$study/polar-ray-training-repro" "$study/polar-expression01-repro"
for epochs in 12 40; do
  "$py" -m scripts.ray_training_probe run "$study/polar-expression01-repro" "$study/polar-expr01-$epochs-repro" \
    --epochs "$epochs" --batch-size 96 --seeds 0 1 --settings held-out-people || exit
done

# `train.tar.gz` can use the same staging command once the pinned download completes.
"$py" -m scripts.fill_light_auxiliary stage "$study/light-your-face/LYF-EditVal.tar.gz" "$study/light-your-face/pilot-data"
"$py" -m scripts.fill_light_auxiliary run "$study/light-your-face/pilot-data" "$study/light-your-face/pilot-run"
"$py" -m scripts.ray_training_probe run "$study/yale-ray-training-repro" "$study/yale-synthetic-transfer-repro" \
  --regimes finetuned-synthetic --auxiliary-checkpoint "$study/light-your-face/pilot-run/scratch-face.pt"
```

![Yale direction error by input and evaluation setting](../work/semester-project/yale-ray-report/comparison.png)

![POLAR direction error by input and evaluation setting](../work/semester-project/polar-ray-report/comparison.png)
