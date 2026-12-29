# Research gap

PatchCore already provides a strong cold-start detector on MVTec AD when a WideResNet-50, a 224×224 input, and a GPU nearest-neighbour index are available (Roth et al., CVPR 2022). That is not a gap in the published method. The gap this project addresses is practical and narrower.

The target machine has 8 GB of RAM, an Intel HD Graphics 520, and no NVIDIA GPU. CUDA is not available. The published PatchCore setup is a poor fit for that machine: the backbone is wide, the working resolution is 224×224 after a resize to 256, and the reference implementation uses Faiss. A researcher on this laptop needs a smaller, explicit, CPU-only pipeline whose deviations from the paper are written down beside the accuracy number.

VisionGuard therefore studies one question:

> How much of the PatchCore procedure can be run, without downloading data automatically and without claiming the paper's accuracy, when the backbone is ResNet-18, the image is 128×128, the memory bank is capped, and every distance is an exact CPU search?

The project does not claim a new architecture or a better AUROC than published PatchCore. The measured answer is the 22 November 2026 CPU run in `docs/results.md`. Mean image AUROC is 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2, over all 15 MVTec categories, at 128×128, with a validation threshold. Roth et al. print 99.0% and, in a larger setting, 99.6%. Those are different setups.

## Conclusion and future work

The 15-category tables, the WideResNet-50-2 comparison, PRO, the bottle/carpet coreset ablation, and VisA candle and pcb1 are in `docs/results.md`. An earlier full-training run, bottle 0.9929 and hazelnut 0.9907 with test-split F1, is labelled there and is not the current protocol.

Not measured here:

- Ten VisA categories: capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb2, pcb3, pcb4, pipe_fryum.
- WideResNet-50-2 on VisA.
- A 224×224 input.
- Reservoir size, `score_neighbors`, and Gaussian smoothing.
- A coreset sweep beyond bottle and carpet.

No number for those items is invented here.
