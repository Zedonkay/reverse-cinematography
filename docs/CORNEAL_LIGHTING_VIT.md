# Lighting from portraits and two independently recovered corneal images

The [high-resolution ViT study](CORNEAL_HIGH_RESOLUTION.md) is the current protocol. The 32 × 32 results below document the earlier pilot.

The study compares a trainable lighting head on the frozen representation of a completed LightMatch-style lighting model with a compact ViT trained end to end from pixels. The frozen representation is extracted from the prior lighting-trained ViT-B checkpoint. The same type of readout is initialized independently of the old checkpoint and receives the same initial tensors in both approaches. The direct ViT uses a learned linear patch projection, three attention blocks, and the lighting readout. The comparison covers architecture and training strategy jointly. [Model code](../scripts/corneal_lighting_vit.py) · [Frozen checkpoint](</data/ishayu/datasets/reverse-cinematography-paper-scale/runs/fold-1/scratch/combined/best-adaptation.pt>)

The frozen weights are our local ViT-B/16 trained from random initialization to regress spherical-harmonic lighting from portrait and corneal representations of lamp-off/lamp-on pairs. The checkpoint completed 20 base epochs on 9,155 pairs per epoch and four adaptation epochs on 3,500 pairs per epoch. This experiment freezes the recovered backbone weights and trains a new readout. The published LightMatch readout uses a frozen self-supervised DINOv3 ViT-B, eight queries, two blocks, and nine SH outputs. The local readout uses three queries, one cross-attention layer, and rig-field and source outputs. Frozen patch features with learned-query cross-attention follow the published pattern. The head dimensions, feature pooling, labels, and base training are specific to this experiment. [Local prior training](../scripts/paper_scale_lightmatch_train.py) · [LightMatch §4 and §6.1](https://arxiv.org/html/2611.22005v1)

The eye inputs in this completed benchmark are **32 × 32 rasterized recovered images**. This is the low-resolution comparison. The 16-bit native EyeNeRF extraction stores original accepted camera RGB samples with their reflected directions and 1,024 × 512 measured-support panoramas. Its captured scenes lack paired lighting targets for this benchmark. [Native export](../scripts/corneal_native_rgb.py) · [Capture manifest](../work/corneal-native-rgb/captures/manifest.json)

| Arm | RGB input | Architecture | Trainable parameters |
|---|---|---|---:|
| Frozen head, portrait | One 128 × 128 portrait with eyes visible | Frozen lighting ViT-B, 16 pooled tokens, trainable projection and attention head | 171,382 |
| Frozen head, eyes | Separate 32 × 32 recovered left and right corneal RGB images | Same frozen ViT-B applied separately to the eyes, 32 pooled tokens, trainable projection and attention head | 171,382 |
| Frozen head, portrait and eyes | All three RGB images | Same frozen ViT-B applied separately to the views, 48 pooled tokens, trainable projection and attention head | 171,382 |
| Standalone ViT, portrait | One 128 × 128 portrait with eyes visible | 32 × 32 patches, 16 tokens, three trainable Transformer blocks and attention head | 672,694 |
| Standalone ViT, eyes | Separate 32 × 32 recovered left and right corneal RGB images | Shared 8 × 8 patch projection across eyes, 32 tokens, three trainable Transformer blocks and attention head | 396,214 |
| Standalone ViT, portrait and eyes | All three RGB images | 32 × 32 portrait patches and 8 × 8 eye patches, 48 tokens, three trainable Transformer blocks and attention head | 691,222 |

The two corneal views use each eye's native-pixel reflection trace and fixed spherical raster. The only shared coordinate convention is the camera frame. They are passed separately, with zero RGB outside each measured aperture. There is no stereo rectification, correspondence, or depth input. The frozen representation processes each image separately before concatenating tokens. [Image staging and split checks](../scripts/corneal_lighting_vit_data.py)

The frozen arm upsamples each eye image to 128 × 128 for the ViT-B, pools its patch tokens to a 4 × 4 grid, and learns a 768-to-96 projection, position and view embeddings, and the lighting head. The standalone arm learns 96-dimensional patch embeddings and uses four attention heads per Transformer block. It processes all supplied tokens jointly. Both architectures use the same three-query attention readout for key direction, fill direction, and global lighting properties.

## Shared predictions and training loss

Each arm predicts an RGB light field with 149 × 3 values, separate 149-bin logits for key and fill direction, one fill-presence logit, and one key angular width. The labels come from the programmed light-stage illumination used to render the inputs. Key and fill direction targets are normalized angular Gaussians with a 9° standard deviation on the rig grid.

The training objective sums soft-label cross-entropy for key direction, soft-label cross-entropy for fill direction on fill-present examples, a weighted per-direction fill heatmap binary cross-entropy, and a fill-presence binary cross-entropy. It also adds 2 × Smooth L1 on key width divided by 10 on the dedicated single-key trials and 3 × Smooth L1 on the RGB light field after applying `log(1 + 40 × radiance)`. [Source and width losses](../scripts/corneal_source_scale_train.py#L116) · [Joint RGB loss](../scripts/corneal_lighting_joint.py#L65)

## Data and evaluation

The single matched split contains 12,288 training renders, 1,860 development renders, and 1,782 test renders. Training preserves complete sets of six related lighting trials. People, panorama groups, and programmed key families are disjoint across the downstream splits. The frozen base's training people and all panoramas used to train or select that base are absent from its new test split. The prior base selected checkpoints using the downstream development panorama IDs on different people. Two people are held out for test. [Staged provenance](../work/corneal-lighting-vit/dataset/provenance.json)

All six fits share the same lighting labels, batches, and 24-epoch schedule. The physical batch is 256 and the budget is 1,152 optimizer updates per fit. Targets include linear RGB radiance over the 149 rig directions, key and fill localization, and key width. Development selects each checkpoint and sets the fill-detection threshold. Paired test analyses report panorama-grouped intervals and results for each of the two held-out people. [Training log](../work/corneal-lighting-vit/train.log) · [Test report](../work/corneal-lighting-vit/runs/seed-0/test-report.json)

## Held-out result

Adding the two eye views to the frozen representation reduced key direction error from 26.85° to 23.87°. The paired gain was 2.00° to 3.92° at the 95% panorama-bootstrap interval and had the same sign for both test people. Relative RGB light-field error rose from 0.824 to 0.887. In the standalone ViT, adding eyes reduced relative RGB error from 0.896 to 0.831 and increased key direction error from 18.97° to 29.71°. The eyes-only conditions had higher key-direction error than portrait alone in both approaches. At a descriptive matched 10% test false-alarm rate, strict two-source recovery reached at most 2.95% across the six models. [Paired results](../work/corneal-lighting-vit/runs/seed-0/paired-report.json)
