# Measured results

Two runs are recorded here. They are not interchangeable.

The **22 November 2026 run** is the current default: 128×128 input, ImageNet weights, `layer2` and `layer3`, seed 42, a 20% holdout of good training images, and the validation-max threshold. Image AUROC does not use that threshold. Precision, recall, F1, and the confusion counts do. PRO is the normalised area under the per-region overlap curve up to FPR 0.3. The machine and the data source are below. Full floats are in `reports/results/`. Tables below are those floats rounded to 4 decimal places. The mean is the unweighted mean of the category scores.

The **21 November 2026 run** is kept at the end. It put every good training image into the bank and fit F1 on the test split. Its bottle and hazelnut image AUROC values, 0.9929 and 0.9907, are from that older protocol.

These numbers are not PatchCore paper numbers. Roth et al., CVPR 2022, report a WideResNet-50 setup at 224×224. Their mean image AUROC for PatchCore-10% is 99.0%, and the strongest setting they print is 99.6%. Those are different experiments.

## Data and machine

MVTec AD was read from the category folders at <https://huggingface.co/datasets/foersben/mvtec-ad>. That archive keeps the original `train/good`, `test`, and `ground_truth` layout. Its `license.txt` is the CC BY-NC-SA 4.0 licence and names MVTec Software GmbH, 2019. Commercial use is not allowed. The images are not in git. The 15 category counts matched the official splits, including bottle 209/20/63 and hazelnut 391/40/70. The test set across categories is 1725 images.

VisA candle and pcb1 were extracted from <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar> together with `split_csv/1cls.csv`. The archive's `LICENSE-DATASET` is CC BY 4.0. The other ten VisA categories were not run.

The host was Linux 6.12.113+, Intel Xeon, 4 CPUs, `MemTotal` 16387328 kB. Python 3.12.3, `torch 2.15.0+cpu`, torchvision `0.29.2+cpu`. CUDA was not available, so every run used CPU. No image size, batch size, or coreset cap was changed from `configs/default.yaml` and `configs/wide_resnet50.yaml`.

Peak resident set size, from `VmHWM`:

| Process | Peak RSS |
| --- | ---: |
| WideResNet-50-2, all 15 categories, one process | 782048 kB |
| ResNet-18 ablation (bottle and carpet, two coreset ratios), one process | 524500 kB |

The 15-category ResNet-18 process was not sampled. The ablation process used the same ResNet-18, the same 128×128 input, and the same reservoir cap.

Wall clock of each `compare.py` process:

| Run | Wall clock |
| --- | ---: |
| ResNet-18, 15 MVTec categories, coreset ratio 0.1 | 207.654 s |
| WideResNet-50-2, 15 MVTec categories, coreset ratio 0.1 | 337.562 s |
| ResNet-18 coreset ablation, bottle and carpet, ratios 0.01 and 0.25 | 58 s |
| ResNet-18 VisA, candle and pcb1 | 37 s |

Per-category build and eval seconds below are the timers inside the training and evaluation functions. Their sums are smaller than the process wall clock.

## Protocol

- Frozen ImageNet backbone, `layer2` and `layer3`, neighbourhood 3.
- 64 random patches per good training image, then a reservoir of at most 8192, then a greedy coreset.
- At ratio 0.1 the bank has 819 patches, except toothbrush. The holdout leaves 48 training images, the patch pool is smaller than the reservoir cap, and both backbones keep 307 patches.
- Validation holdout: `round(0.2 × train good)` images, at least one, seed 42. They are not in the bank.
- The decision threshold is the next floating-point value above the maximum score on that holdout. Image scores and pixel scores are calibrated separately.
- Predict anomaly when `score >= threshold`.
- PRO uses every pixel. Pixel AUROC is subsampled, and the JSON says so, when the map exceeds 2,000,000 pixels. Subsampled categories for both backbones: cable, capsule, leather, pill, screw, zipper.

## ResNet-18, validation threshold

| Category | Image AUROC | Pixel AUROC | PRO | Precision | Recall | F1 | TN | FP | FN | TP | Build s | Eval s | Pixel subsample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| bottle | 0.9952 | 0.9717 | 0.8570 | 1.0000 | 0.9524 | 0.9756 | 20 | 0 | 3 | 60 | 5.17 | 4.28 | no |
| cable | 0.9841 | 0.9754 | 0.8894 | 0.9655 | 0.9130 | 0.9385 | 55 | 3 | 8 | 84 | 8.41 | 9.84 | yes |
| capsule | 0.7866 | 0.9610 | 0.7278 | 0.9535 | 0.3761 | 0.5395 | 21 | 2 | 68 | 41 | 8.19 | 9.06 | yes |
| carpet | 0.9185 | 0.9658 | 0.7615 | 1.0000 | 0.7528 | 0.8590 | 28 | 0 | 22 | 67 | 9.92 | 8.48 | no |
| grid | 0.6115 | 0.7812 | 0.4805 | 0.8889 | 0.1404 | 0.2424 | 20 | 1 | 49 | 8 | 5.32 | 3.80 | no |
| hazelnut | 0.9839 | 0.9797 | 0.8522 | 0.9844 | 0.9000 | 0.9403 | 39 | 1 | 7 | 63 | 13.13 | 8.76 | no |
| leather | 1.0000 | 0.9857 | 0.9473 | 1.0000 | 1.0000 | 1.0000 | 32 | 0 | 0 | 92 | 7.55 | 7.81 | yes |
| metal_nut | 0.9619 | 0.9736 | 0.8334 | 0.9756 | 0.8602 | 0.9143 | 20 | 2 | 13 | 80 | 4.59 | 4.91 | no |
| pill | 0.8216 | 0.9545 | 0.8307 | 0.9750 | 0.2766 | 0.4309 | 25 | 1 | 102 | 39 | 6.62 | 7.53 | yes |
| screw | 0.6003 | 0.8770 | 0.6268 | 1.0000 | 0.0756 | 0.1406 | 41 | 0 | 110 | 9 | 6.14 | 6.24 | yes |
| tile | 0.9953 | 0.9282 | 0.6968 | 1.0000 | 0.8929 | 0.9434 | 33 | 0 | 9 | 75 | 6.47 | 6.39 | no |
| toothbrush | 0.9111 | 0.9778 | 0.7246 | 1.0000 | 0.6667 | 0.8000 | 12 | 0 | 10 | 20 | 2.00 | 2.63 | no |
| transistor | 0.9738 | 0.9815 | 0.8900 | 1.0000 | 0.6000 | 0.7500 | 60 | 0 | 16 | 24 | 7.96 | 7.20 | no |
| wood | 0.9684 | 0.8998 | 0.6675 | 0.9804 | 0.8333 | 0.9009 | 18 | 1 | 10 | 50 | 8.76 | 6.11 | no |
| zipper | 0.9186 | 0.9557 | 0.8475 | 0.9684 | 0.7731 | 0.8598 | 29 | 3 | 27 | 92 | 4.84 | 7.37 | yes |
| Mean of 15 | 0.8954 | 0.9446 | 0.7755 | 0.9794 | 0.6675 | 0.7490 |  |  |  |  |  |  |  |

Summed confusion counts: TN 453, FP 14, FN 454, TP 804. Sum of the internal timers: build 105.06 s, eval 100.42 s.

| Group | Categories | Image AUROC | Pixel AUROC | PRO | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Textures | 5 | 0.8988 | 0.9121 | 0.7107 | 0.7891 |
| Objects | 10 | 0.8937 | 0.9608 | 0.8079 | 0.7290 |

Textures are carpet, grid, leather, tile, and wood. The texture mean is pulled down by grid. The object mean is pulled down by screw, capsule, and pill.

## WideResNet-50-2, validation threshold

Same protocol. The backbone is the only change. `runtime.device` was `auto`, which resolved to CPU.

| Category | Image AUROC | Pixel AUROC | PRO | Precision | Recall | F1 | TN | FP | FN | TP | Build s | Eval s | Pixel subsample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| bottle | 0.9984 | 0.9742 | 0.8664 | 1.0000 | 0.9841 | 0.9920 | 20 | 0 | 1 | 62 | 13.36 | 6.19 | no |
| cable | 0.9940 | 0.9781 | 0.8835 | 0.9884 | 0.9239 | 0.9551 | 57 | 1 | 7 | 85 | 14.51 | 12.25 | yes |
| capsule | 0.8097 | 0.9550 | 0.6912 | 0.9714 | 0.3119 | 0.4722 | 22 | 1 | 75 | 34 | 14.14 | 11.20 | yes |
| carpet | 0.9615 | 0.9685 | 0.7959 | 1.0000 | 0.7191 | 0.8366 | 28 | 0 | 25 | 64 | 16.17 | 10.61 | no |
| grid | 0.7260 | 0.8126 | 0.5074 | 0.8696 | 0.3509 | 0.5000 | 18 | 3 | 37 | 20 | 11.99 | 5.69 | no |
| hazelnut | 0.9939 | 0.9815 | 0.8493 | 0.9846 | 0.9143 | 0.9481 | 39 | 1 | 6 | 64 | 20.88 | 11.36 | no |
| leather | 1.0000 | 0.9852 | 0.9326 | 1.0000 | 1.0000 | 1.0000 | 32 | 0 | 0 | 92 | 13.89 | 10.19 | yes |
| metal_nut | 0.9775 | 0.9801 | 0.8427 | 1.0000 | 0.8710 | 0.9310 | 22 | 0 | 12 | 81 | 11.06 | 7.32 | no |
| pill | 0.8693 | 0.9707 | 0.8467 | 0.9818 | 0.3830 | 0.5510 | 25 | 1 | 87 | 54 | 13.04 | 10.70 | yes |
| screw | 0.5809 | 0.8313 | 0.5592 | 1.0000 | 0.1176 | 0.2105 | 41 | 0 | 105 | 14 | 13.59 | 9.44 | yes |
| tile | 0.9989 | 0.9371 | 0.7076 | 0.9765 | 0.9881 | 0.9822 | 31 | 2 | 1 | 83 | 12.99 | 8.92 | no |
| toothbrush | 0.8861 | 0.9739 | 0.6695 | 0.9091 | 0.6667 | 0.7692 | 10 | 2 | 10 | 20 | 3.38 | 3.75 | no |
| transistor | 0.9950 | 0.9847 | 0.9189 | 0.9714 | 0.8500 | 0.9067 | 59 | 1 | 6 | 34 | 14.73 | 9.29 | no |
| wood | 0.9763 | 0.9052 | 0.6235 | 0.9800 | 0.8167 | 0.8909 | 18 | 1 | 11 | 49 | 16.24 | 8.24 | no |
| zipper | 0.9569 | 0.9593 | 0.8509 | 0.9550 | 0.8908 | 0.9217 | 27 | 5 | 13 | 106 | 11.63 | 8.65 | yes |
| Mean of 15 | 0.9150 | 0.9465 | 0.7697 | 0.9725 | 0.7192 | 0.7912 |  |  |  |  |  |  |  |

Summed confusion counts: TN 449, FP 18, FN 396, TP 862. Sum of the internal timers: build 201.60 s, eval 133.81 s.

| Group | Categories | Image AUROC | Pixel AUROC | PRO | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Textures | 5 | 0.9325 | 0.9217 | 0.7134 | 0.8420 |
| Objects | 10 | 0.9062 | 0.9589 | 0.7978 | 0.7658 |

WideResNet-50-2 raises the mean image AUROC by 0.0196 and the mean F1 by 0.0422 relative to ResNet-18 on this same split and threshold rule. Mean PRO is slightly lower, 0.7697 against 0.7755. The process took 337.562 s instead of 207.654 s, and the sampled peak RSS was 782048 kB instead of 524500 kB on the ResNet-18 ablation process.

Screw is worse with WideResNet-50-2 (image AUROC 0.5809 against 0.6003). Grid, capsule, pill, carpet, tile, and most other categories are better. Leather is 1.0000 for both.

## Validation threshold against the oracle F1 rule

Same memory bank. Only the cutoff changes. Image AUROC is identical because it does not use a threshold. The oracle cutoff maximises F1 on the test labels. It is not a deployable threshold.

| Backbone | Category | Val. F1 | Oracle F1 | Val. threshold | Oracle threshold | Val. TN/FP/FN/TP | Oracle TN/FP/FN/TP |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| ResNet-18 | bottle | 0.9756 | 0.9841 | 1.7446 | 1.4617 | 20/0/3/60 | 19/1/1/62 |
| ResNet-18 | hazelnut | 0.9403 | 0.9650 | 2.5997 | 2.4310 | 39/1/7/63 | 36/4/1/69 |
| ResNet-18 | screw | 0.1406 | 0.8655 | 2.0308 | 1.6289 | 41/0/110/9 | 4/37/0/119 |
| ResNet-18 | grid | 0.2424 | 0.8636 | 1.8257 | 1.4759 | 20/1/49/8 | 3/18/0/57 |
| WideResNet-50-2 | bottle | 0.9920 | 0.9920 | 1.5169 | 1.5511 | 20/0/1/62 | 20/0/1/62 |
| WideResNet-50-2 | hazelnut | 0.9481 | 0.9710 | 2.5633 | 2.4892 | 39/1/6/64 | 39/1/3/67 |

On bottle and hazelnut the validation rule is close to the oracle and keeps a higher precision. On screw and grid the oracle F1 looks much higher only because the cutoff drops until every defect is accepted. That leaves 37 false positives out of 41 good screws, and 18 false positives out of 21 good grid images. The image AUROC stays 0.6003 and 0.6115. The threshold did not cause the weak ranking.

WideResNet-50-2 bottle has the same confusion counts under both rules. The numeric thresholds differ, and no test image sits between them.

## Coreset ratio, ResNet-18

Bottle and carpet only. Ratio 0.1 is the main run above. Ratios 0.01 and 0.25 were separate builds with the same seed and the same holdout rule. The ratio is applied after the 8192-patch reservoir. 0.25 of 8192 is 2048, which is also `max_bank_size`, so that bank is exactly at the cap.

| Category | Ratio | Patches | Image AUROC | Pixel AUROC | PRO | F1 | Build s | Eval s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bottle | 0.01 | 82 | 0.9905 | 0.9677 | 0.8494 | 0.9756 | 3.93 | 4.14 |
| bottle | 0.10 | 819 | 0.9952 | 0.9717 | 0.8570 | 0.9756 | 5.17 | 4.28 |
| bottle | 0.25 | 2048 | 0.9921 | 0.9719 | 0.8572 | 0.9756 | 7.12 | 4.27 |
| carpet | 0.01 | 82 | 0.9141 | 0.9671 | 0.7588 | 0.8834 | 8.32 | 8.13 |
| carpet | 0.10 | 819 | 0.9185 | 0.9658 | 0.7615 | 0.8590 | 9.92 | 8.48 |
| carpet | 0.25 | 2048 | 0.9310 | 0.9692 | 0.7719 | 0.9024 | 11.50 | 8.29 |

On these two categories, moving from 82 to 2048 patches changes image AUROC by less than 0.02. Carpet improves as the bank grows. Bottle peaks at 819. Build time rises with the bank. Eval time barely moves at this image size because the search is already chunked and the maps are 16×16.

No other category was ablated. No ratio outside this set was run.

## VisA, ResNet-18 only

WideResNet-50-2 was not run on VisA. Categories not run: capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb2, pcb3, pcb4, pipe_fryum.

| Category | Image AUROC | Pixel AUROC | PRO | Precision | Recall | F1 | TN | FP | FN | TP | Build s | Eval s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| candle | 0.8447 | 0.9438 | 0.8014 | 1.0000 | 0.0400 | 0.0769 | 100 | 0 | 96 | 4 | 10.30 | 7.05 |
| pcb1 | 0.8591 | 0.9760 | 0.6791 | 0.9091 | 0.3000 | 0.4511 | 97 | 3 | 70 | 30 | 10.69 | 7.43 |

Pixel AUROC was subsampled for both. There were 720 and 723 fit images and 180 and 181 held-out good images. The validation threshold again keeps precision high and recall low. Image AUROC is in the mid-0.8s, below the easier MVTec objects and above screw and grid.

## Where the detector fails

Screw and grid are the weak image-level categories for both backbones. Under the ResNet-18 validation threshold, 110 of 119 screw defects and 49 of 57 grid defects score as normal. The lowest screw miss is `manipulated_front/001.png`, image score 1.6289, threshold 2.0308. The lowest grid miss is `broken/004.png`, image score 1.4759, threshold 1.8257. The red overlay is the anomaly map min-max scaled for that image. A hot colour is only the hottest patch in that image, and that peak was still below the cutoff. These are 128×128 maps.

![Screw manipulated_front/001 overlay](figures/screw_manipulated_front_001_miss_overlay.png)

![Screw manipulated_front/001 heatmap](figures/screw_manipulated_front_001_miss_heatmap.png)

![Grid broken/004 overlay](figures/grid_broken_004_miss_overlay.png)

![Grid broken/004 heatmap](figures/grid_broken_004_miss_heatmap.png)

On the same ResNet-18 banks, the oracle cutoff marks every screw defect and every grid defect, and also most of the good test images. That is a threshold artefact on top of a weak ranking, not evidence that the defects are easy.

Capsule and pill keep a higher pixel AUROC than their image F1. The image score is the maximum patch distance. A small defect can be visible in the map and still lose to the validation cutoff, which is the maximum score among held-out good images. One unusually high good validation score sets the bar for the whole category.

## Earlier run, 21 November 2026

Full `train/good` split, no holdout, F1 fit on the test split, ResNet-18, same 128×128 CPU defaults otherwise. Only bottle and hazelnut were measured. The other 13 categories were not run. PRO was not implemented yet.

| Category | Image AUROC | Image F1 | Pixel AUROC | Train wall | Eval wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| bottle | 0.9929 | 0.9841 | 0.9721 | 8.57 s | 11.30 s |
| hazelnut | 0.9907 | 0.9781 | 0.9798 | 17.89 s | 15.33 s |

Image confusion counts were TN/FP/FN/TP 19/1/1/62 for bottle at threshold 1.4625, and 40/0/3/67 for hazelnut at threshold 2.4953. The host for those timings had the same `MemTotal`, 16387328 kB, and is described in the previous revision of this note. Do not treat those F1 values as the validation-threshold result above.
