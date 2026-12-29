# VisionGuard research report

## Abstract

VisionGuard builds a memory of mid-level patches from defect-free images and scores a new image by its nearest-neighbour distance in that memory. The implementation follows the PatchCore idea and is sized for a CPU. The default backbone is a frozen ImageNet ResNet-18. WideResNet-50-2 is available as a second frozen backbone. Images are resized to 128×128. A seeded 20% holdout of good training images sets the decision threshold. The test split is not used to choose that threshold.

On the 15 MVTec AD categories, under CC BY-NC-SA 4.0, the unweighted mean image AUROC is 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2. Mean PRO, the normalised area under the per-region overlap curve up to a false-positive rate of 0.3, is 0.7755 and 0.7697. Mean image F1 at the validation threshold is 0.7490 and 0.7912. These are not the figures reported by Roth et al. for PatchCore. Their PatchCore-10% mean image AUROC is 99.0% with WideResNet-50 at 224×224, and the strongest setting they print is 99.6%.

Two VisA categories, candle and pcb1, were run with ResNet-18 only. Image AUROC is 0.8447 and 0.8591. The other ten VisA categories were not run.

## Introduction

Industrial inspection often has many photographs of acceptable parts and few labelled examples of the next defect. A detector that is fit only on defect-free images can still flag a part whose local appearance is far from that record. Bergmann et al. built MVTec AD around this setting: each category has a defect-free training set and a test set that mixes good images with several defect types, plus pixel masks (Bergmann et al., CVPR 2019; Bergmann et al., IJCV 2021).

PatchCore keeps a memory of neighbourhood-aware mid-level patches from a frozen ImageNet network and scores a test patch by its distance to the nearest memory entry (Roth et al., CVPR 2022). The published setup uses WideResNet-50, a resize to 256 with a centre crop to 224, and a coreset of the full patch memory. That setup is a poor fit for an 8 GB CPU laptop. VisionGuard keeps the memory-bank idea and changes the implementation: a smaller input, a patch reservoir before the coreset, exact search, and a threshold taken from held-out good images.

The question this report answers is empirical. With those constraints, what image AUROC, pixel AUROC, PRO, and validation-threshold F1 does the system reach on MVTec AD, and what does swapping in WideResNet-50-2 cost in time and memory?

## Related work

Roth et al. (CVPR 2022) propose PatchCore. On MVTec AD they print, for PatchCore with a 25%, 10%, and 1% coreset, mean image AUROC 99.1%, 99.0%, and 99.0% (Table 1), pixel AUROC 98.1%, 98.1%, and 98.0% (Table 2), and PRO 93.4, 93.5, and 93.1 on a 0–100 scale (Table 3). Table 4 prints 99.6% image AUROC for an ensemble of DenseNet-201, ResNeXt-101, and WideResNet-101 at image size 320. Their default images are resized to 256 and centre-cropped to 224. Table 5 prints PatchCore-10% as the triple (99.0, 98.1, 93.5) at 0.22 s per image on a WideResNet-50. Those numbers are theirs. They are not measurements of this repository.

The same tables quote earlier methods. SPADE (Cohen and Hoshen, arXiv:2005.02357, 2020) is listed at 85.5% image AUROC, 96.0% pixel AUROC, and PRO 91.7. PaDiM (Defard et al., ICPR 2021) is listed at 95.8% image AUROC, with a backbone-selected variant at 97.9%, pixel AUROC 97.5, and PRO 92.1. Bergmann et al. are quoted for an autoencoder SSIM baseline at pixel AUROC 87 and PRO 69.4. This report does not reimplement those methods. The citations above are the numbers printed by Roth et al.

Zou et al. (ECCV 2022) release VisA, a 12-category anomaly set with image and pixel labels. The AWS registry describes it as 10,821 images, 9,621 normal and 1,200 anomalous, under CC BY 4.0. Their Spot-the-Difference pretraining is not implemented here. Only the 1-class split reader is used.

The per-region overlap used below is the region-averaged overlap of Bergmann et al., integrated to a false-positive rate of 0.3 and divided by 0.3, which is the quantity Roth et al. report as PRO. Regions here are 8-connected. The integral is computed in float64. It is not claimed to be bit-identical to the MVTec evaluation script's float32 accumulation.

## Method

For each category:

1. Resize every image to 128×128 and apply ImageNet normalisation. There is no 256-to-224 crop.
2. Run a frozen network. ResNet-18 is the default. WideResNet-50-2 is the alternative. Keep `layer2` and `layer3`.
3. Average each map with a 3×3 kernel and bilinearly align the coarser map. ResNet-18 patches are 384-dimensional. WideResNet-50-2 patches are 1536-dimensional. There is no neighbourhood unfold and no channel projection.
4. Keep 64 random patches from each good training image, then a reservoir of at most 8192. Draw a greedy minimax coreset. At ratio 0.1 this is 819 patches when the reservoir is full.
5. Hold out `round(0.2 × N)` good training images, at least one when `N ≥ 2`, with seed 42. They never enter the reservoir.
6. Score each test patch by its minimum L2 distance to the bank. The image score is the maximum patch distance. The anomaly map is the patch-distance grid, bilinearly upsampled to 128×128. Gaussian smoothing is off.
7. The image threshold is the next floating-point value above the maximum image score on the holdout. The pixel threshold is the same rule on holdout pixels. A score at or above the threshold is called anomalous.

`oracle_f1_on_test` replaces step 7 with the cutoff that maximises F1 on the test labels. That cutoff is reported only as an optimistic comparison. It is not the default.

## Experimental setup

MVTec AD categories, all 15: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper. Files came from <https://huggingface.co/datasets/foersben/mvtec-ad>, which stores the original folder layout. The enclosed licence is CC BY-NC-SA 4.0, MVTec Software GmbH, 2019. Counts matched the official splits. The test set has 1725 images.

VisA candle and pcb1 came from <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar>, with `split_csv/1cls.csv` from the same archive. Licence CC BY 4.0. The other ten VisA categories were not run. WideResNet-50-2 was not run on VisA.

Hardware: Linux 6.12.113+, Intel Xeon, 4 CPUs, 16387328 kB `MemTotal`, Python 3.12.3, `torch 2.15.0+cpu`. CUDA was not available. Nothing in the default config was enlarged to chase a higher score.

Seed 42. Batch size 1. `num_workers` 0. PRO integration limit 0.3. Pixel AUROC uses at most 2,000,000 pixels and records when it subsamples. PRO does not subsample.

The ResNet-18 grid of 15 categories took 207.654 s of wall clock. The WideResNet-50-2 grid took 337.562 s. Peak RSS was 782048 kB for the WideResNet-50-2 process. A separate ResNet-18 process that rebuilt bottle and carpet at two coreset ratios peaked at 524500 kB. The 15-category ResNet-18 process itself was not sampled.

## Results

Per-category tables, confusion counts, and timings are in `docs/results.md` and `reports/results/`. The means below are unweighted across categories.

| Backbone | Image AUROC | Pixel AUROC | PRO | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 0.8954 | 0.9446 | 0.7755 | 0.9794 | 0.6675 | 0.7490 |
| WideResNet-50-2 | 0.9150 | 0.9465 | 0.7697 | 0.9725 | 0.7192 | 0.7912 |

ResNet-18 textures (carpet, grid, leather, tile, wood): image AUROC 0.8988, PRO 0.7107, F1 0.7891. Objects: image AUROC 0.8937, PRO 0.8079, F1 0.7290. WideResNet-50-2 textures: image AUROC 0.9325, PRO 0.7134, F1 0.8420. Objects: image AUROC 0.9062, PRO 0.7978, F1 0.7658. The texture gap is mostly grid. Leather is an image AUROC of 1.0000 for both backbones. Tile is 0.9953 and 0.9989.

The highest image AUROC values are leather, tile, bottle, cable, transistor, and hazelnut. The lowest are screw (0.6003 and 0.5809) and grid (0.6115 and 0.7260). Capsule and pill sit in between on image AUROC (0.7866–0.8693) while their pixel AUROC stays above 0.95. The image score is a single maximum. A small defect can show up in the map and still fall under a threshold set by the most anomalous held-out good image.

Summed over 1725 MVTec test images, ResNet-18 at the validation threshold makes 14 false positives and 454 false negatives. WideResNet-50-2 makes 18 false positives and 396 false negatives. Precision stays high. Recall is the weak side of this threshold.

On the same banks, the oracle F1 cutoff changes the operating point and not the AUROC. ResNet-18 bottle moves from F1 0.9756 to 0.9841. Hazelnut moves from 0.9403 to 0.9650. Screw moves from 0.1406 to 0.8655 only by accepting 37 of 41 good test images as defective. Grid moves from 0.2424 to 0.8636 by accepting 18 of 21 good test images. WideResNet-50-2 bottle has identical confusion counts under both rules. Hazelnut moves from F1 0.9481 to 0.9710.

The coreset ablation on bottle and carpet, ResNet-18, uses 82, 819, and 2048 patches. Bottle image AUROC is 0.9905, 0.9952, and 0.9921. Carpet is 0.9141, 0.9185, and 0.9310. Eval time is almost flat. The ratio is applied after an 8192-patch reservoir, so it is not PatchCore's 1%, 10%, or 25% of every extracted patch.

VisA ResNet-18 image AUROC is 0.8447 for candle and 0.8591 for pcb1. F1 is 0.0769 and 0.4511 because the validation threshold again accepts only 4 of 100 and 30 of 100 anomalies. Pixel AUROC is 0.9438 and 0.9760, both subsampled.

The lowest-scoring ResNet-18 misses are `screw/test/manipulated_front/001.png` (score 1.6289, threshold 2.0308) and `grid/test/broken/004.png` (score 1.4759, threshold 1.8257). Figures are in `docs/results.md`. The red overlay is a per-image min-max of the anomaly map. The peak in each of those maps is still below the cutoff. 110 of 119 screw defects and 49 of 57 grid defects are below it.

## Discussion

Image AUROC is the cleanest comparison across categories because it does not depend on the threshold. On that metric the reduced CPU system separates leather, tile, bottle, cable, and hazelnut reliably, and it does not separate screw or grid. WideResNet-50-2 helps the mean and helps grid, carpet, pill, and capsule. It does not help screw. The extra accuracy costs about 130 s of wall clock on this host for the full 15-category run and about 250 MB of additional peak RSS in the processes that were sampled.

Texture versus object is not a single effect. Leather and tile behave like the easy objects. Grid behaves like the hard objects. Mean PRO is lower for textures than for objects with both backbones, which fits a defect that is a thin break in a repeated pattern: many small regions, and a 16×16 patch grid after a 128×128 resize.

The validation threshold is conservative. Mean precision is about 0.98 and mean recall is about 0.67 to 0.72. That is what a max-of-good-holdout rule does when one held-out good image is as strange as a mild defect. The oracle shows the headroom in F1, and on screw and grid it also shows that the headroom is bought with a large false-positive count. A deployment threshold would need a stated false-positive budget. This report does not pick one beyond the published validation rule.

The coreset result on two categories says the reservoir, not the last coreset cut, is the main compression. Eighty-two patches already carry most of the bottle score. That should not be read as a general claim about coreset size. Only bottle and carpet were ablated.

Comparison with Roth et al. is a comparison of setups. Their 99.0% and 99.6% use a larger input, a wider or ensembled backbone, and a coreset of a much larger memory. Our image AUROC is the right family of metric, and the gap of about ten points at the mean is the gap those choices leave. It is not a claim that their table was reproduced or refuted.

## Limitations

- CPU only on this host. `auto` would use CUDA if a CUDA build could see a GPU. None was present. The 8 GB laptop described in `docs/hardware_limitations.md` was not the machine that produced these tables.
- Input resolution is 128×128 with a direct resize, not 224×224 after a 256 resize. Aspect ratio is not preserved.
- The memory is a 64-patch sample, then at most 8192 vectors, then a coreset. It is not the full nominal patch set used by PatchCore.
- The validation threshold is the maximum of the holdout, not a tuned false-positive rate. F1 is sensitive to that choice. Screw and grid show how large the sensitivity is.
- PRO is computed on the raw upsampled distance map. There is no smoothing, no morphology, and no threshold sweep chosen to maximise PRO.
- Pixel AUROC is subsampled for six categories. The mean mixes those rows with full-resolution rows. PRO is full resolution for every category.
- WideResNet-50-2 was not run at a higher resolution, and it was not run on VisA.
- Ten VisA categories were not run. No claim is made about VisA as a whole.
- One coreset ablation does not cover the other 13 MVTec categories.
- The ResNet-18 peak RSS was measured on the ablation process, not on the 15-category process.
- Dataset licences restrict use. MVTec AD is CC BY-NC-SA 4.0. VisA, as shipped in the AWS archive used here, is CC BY 4.0. The images are not in the git tree.
- Scores are distances. They are not probabilities and they are not a certification of a production line.

## Future work

Repeat the coreset sweep on screw and grid, where the ranking is weak, before changing the backbone again. Replace the max-of-holdout rule with a stated false-positive quantile and publish both. Run the remaining VisA categories with the same ResNet-18 protocol before any WideResNet-50-2 VisA number. A 224×224 setting belongs on a machine that can hold it, and it should be reported as its own table, not folded into the 128×128 mean.
