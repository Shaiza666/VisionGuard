# Research background

VisionGuard is a one-class industrial inspection project. It learns the appearance of defect-free products and then scores unseen images by how far their local patches are from that nominal appearance. Defect labels are not used to fit the detector. Pixel masks, when they exist, are used only to measure localization after the memory bank has been built.

The project title uses the phrase "self-supervised" in the same loose sense as much of the industrial anomaly-detection literature: the detector is not trained on labeled defects. The implemented method is more precise than that phrase. It is a PatchCore-inspired memory-bank detector on a frozen ImageNet ResNet-18. ImageNet pretraining is supervised classification, not a self-supervised objective, and this project does not update backbone weights. A genuine self-supervised pretraining method, SPot-the-Difference, is cited as related work and is not implemented. The VisA reader only loads that dataset's 1-class split.

## Cold-start inspection

Manufacturers can usually photograph acceptable parts. They often cannot list every future defect. Bergmann et al. designed MVTec AD around that setting: each category has defect-free training images and a test set that mixes defect-free images with several defect types, plus pixel masks (Bergmann et al., CVPR 2019; Bergmann et al., IJCV 2021).

Roth et al. call this the cold-start problem and argue for keeping a memory of nominal patch features rather than training a defect classifier (Roth et al., CVPR 2022). VisionGuard follows that problem statement for two MVTec categories, `bottle` and `hazelnut`.

## What this repository is not

The PatchCore paper reports image-level AUROC up to 99.6% on MVTec AD for its strongest published setting (Roth et al., CVPR 2022). That number belongs to their WideResNet-50 / higher-resolution experiments. It is not a VisionGuard result.

This repository's own measurement is the CPU run in `docs/results.md`. Over 15 MVTec categories the mean image AUROC is 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2. An earlier two-category run, bottle 0.9929 and hazelnut 0.9907, used every good training image and a test-split F1 cutoff. That earlier F1 is not the current validation threshold.
