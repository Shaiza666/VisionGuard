# Abstract

Defect-free photographs are easier to collect than a labeled set of every future defect. VisionGuard keeps a memory of local features from acceptable images and scores a new image by nearest-neighbour distance in that memory. The method is PatchCore-inspired. The default backbone is a frozen ImageNet ResNet-18. WideResNet-50-2 is a second frozen backbone. Images are resized to 128×128. A 20% holdout of good training images sets the decision threshold. The test split is not used for that choice.

On all 15 MVTec AD categories, CC BY-NC-SA 4.0, the unweighted mean image AUROC is 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2. Mean PRO is 0.7755 and 0.7697. Mean F1 at the validation threshold is 0.7490 and 0.7912. The run was CPU-only. VisA candle and pcb1, ResNet-18 only, have image AUROC 0.8447 and 0.8591. The other ten VisA categories were not run. Tables are in `docs/results.md`.

These means are not the PatchCore paper. Roth et al., CVPR 2022, print 99.0% mean image AUROC for PatchCore-10% at 224×224 and 99.6% for a larger ensemble. An earlier VisionGuard run, full training split and test-split F1, recorded bottle 0.9929 and hazelnut 0.9907. That protocol is labelled separately. Scores are distances, not probabilities.
