# Does the recovered RGB help with and without pretraining?

The ImageNet comparison below was stopped. The current [lighting ablation](CORNEAL_LIGHTING_VIT.md) compares a head trained on a frozen, task-trained lighting model with a compact standalone ViT.

Each input setting has a random initialization and an ImageNet-1K ResNet-18 initialization. Matching the architecture includes the RGB adapter and the heads, which receive identical initial tensors within each pair. Both arms fine-tune all layers on the same examples in the same order, with the same objective, optimizer, learning rates, and budget. The RGB eye path uses the first two ResNet stages and a learned path for the original RGB, masks, and geometry channels. These paired runs use this shared architecture. The previous models continue as their own comparisons. [ResNet-18 checkpoint](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Model code](../scripts/corneal_transfer_models.py)

| Task | Input settings | Settings per seed | Full training per arm |
|---|---|---:|---|
| Key and fill recovery | Portrait; portrait with independent RGB, fixed-depth stereo, epipolar RGB, or epipolar RGB with matches | 5 | 48 epochs, effective batch 256, 12,336 updates per fold |
| Joint lighting | Portrait; all recovered views alone; portrait with all recovered views; the same joint input with displaced correspondence channels | 4 | 48 epochs, effective batch 256, 12,336 updates per fold |
| Geometry and novel views | Left eye; independent eyes; simple stereo; epipolar RGB; all views and noncentral stereo; all views trained with row-shift augmentation | 6 | 48 epochs, effective batch 256, 12,288 updates |

Lighting uses five subject- and scene-disjoint folds and two seeds. The geometry study repeats two seeds with the frozen train, development, and test rig splits. Each lighting step accumulates eight microbatches of 32. Each geometry step accumulates sixteen microbatches of 16. During training, ResNet batch-normalization statistics use the microbatch. Both the selected and final-budget checkpoints are scored. [Runner](../scripts/corneal_transfer_train.py) · [Run order](../scripts/run_corneal_transfer_study.sh)

## Finding and checking gains

A positive gain means the first arm improves the stated metric. The report pairs both models on the same trial IDs. It examines source separation, fill strength, key width, indoor or outdoor scenes, binocular match coverage, geometry distance, and calibration noise. Within each fold, the report picks one positive development condition per metric and then checks that same condition on held-out data. Coverage quartiles come from development. All prespecified test strata are also retained in the report. The development screen remains exploratory, especially when a lighting fold contains just two development people. [Scoring code](../scripts/corneal_transfer_report.py) · [Run and contrast report](../work/corneal-transfer-study/report.json)

On the earlier lighting experiment's first development fold, epipolar RGB improved joint recovery by 5.2 percentage points on 480 trials nominally separated by 49°. It improved joint recovery by 3.2 points on the 310 trials with fill power at 6% of the key. Those are development observations from the older batch-64 run. The new batch-256 runs test whether the effects transfer across initializations and people. [Earlier validation checkpoints](../work/corneal-stereo-study/runs/fold-1/seed-0/history.json)

## Depth ambiguities that require a second view

A separate experiment places textured planes near 450 and 1,350 mm. Each pair gives the left cornea the same measured RGB and support before and after reconstruction. The other eye sees the changed parallax. This is verified by equality of both reconstructed left-eye rasters. It gives texture-only left-eye prediction an exact 50% paired-order ceiling under tie scoring. Both one-eye and full-stereo models get the same 48-epoch, 256-effective-batch, two-initialization comparison. The staged split has 32,768 training pairs, 2,048 development pairs, and 4,096 test pairs across disjoint rig groups. [Ambiguity renderer and estimator](../scripts/corneal_depth_ambiguity.py)

On all 4,096 held-out simulated pairs, a fixed two-eye matcher given the true noncentral rays and both candidate depths ordered 100% correctly. A central warp given estimated eye calibration ordered 31.1% correctly. The comparison changes both the calibration and the ray model, so it demonstrates sensitivity to their combination. It supplies an idealized reference for the learned runs. [Physics baselines](../work/corneal-depth-ambiguity/physics-depth-order.json) · [Example matched pair](../work/corneal-depth-ambiguity/paired-depth-example.png)
