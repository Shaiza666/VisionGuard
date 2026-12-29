# Dataset instructions

VisionGuard does not download datasets. Place files on disk yourself and keep them out of git. The default location is `datasets/mvtec`, relative to this repository.

## MVTec AD

Official page: https://www.mvtec.com/research-teaching/datasets/mvtec-ad

License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

https://creativecommons.org/licenses/by-nc-sa/4.0/

Commercial use is not allowed. If a use might be commercial, ask MVTec before using the data. Do not commit the images, and do not redistribute them from this repository.

Cite, when the data is used:

- Bergmann, Fauser, Sattlegger, and Steger, CVPR 2019.
- Bergmann, Batzner, Fauser, Sattlegger, and Steger, IJCV 2021. https://doi.org/10.1007/s11263-020-01400-4

The full archive is several gigabytes. The official downloads page also lists one archive per category, including `bottle.tar.xz` and `hazelnut.tar.xz`:

https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads

The reader accepts every official category: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, and zipper. The 22 November 2026 measurement used all 15. The files for that run came from the original folder layout mirrored at <https://huggingface.co/datasets/foersben/mvtec-ad>. The licence in that archive is CC BY-NC-SA 4.0. Counts and scores are in `docs/results.md`. The code does not download any archive. `python train.py --category cable` is valid even when `configs/default.yaml` lists only bottle and hazelnut.

### Expected layout

```text
datasets/mvtec/
  bottle/
    train/good/
    test/good/
    test/<defect type>/
    ground_truth/<defect type>/*_mask.png
  hazelnut/
    train/good/
    test/good/
    test/<defect type>/
    ground_truth/<defect type>/*_mask.png
```

Masks for anomalous test images must be named `<image stem>_mask.png`. Good images have no mask. The loader treats every test folder other than `good` as anomalous.

Check the folders without loading the network:

```text
python train.py --config configs/default.yaml --check
```

A missing folder raises an error that points back to the official page. It does not start a download.

## VisA

Supported as a separate reader. It is not converted into MVTec folders. Candle and pcb1 were measured from <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar>. The other ten categories were not run.

Official description and download pointers:

- Paper: Zou, Jeong, Pemula, Zhang, and Dabeer, ECCV 2022. arXiv:2207.14315.
- Code and data notes: https://github.com/amazon-science/spot-diff
- AWS Open Data registry: https://registry.opendata.aws/visa/

The dataset description there states that VisA is released under CC BY 4.0. Confirm the license text at the registry before downloading. Candle and pcb1 have ResNet-18 scores in `docs/results.md`. The other ten categories were not run.

Expected archive, with the 1-class split file that ships beside the images:

```text
datasets/visa/
  split_csv/1cls.csv
  candle/Data/Images/Normal/
  candle/Data/Images/Anomaly/
  candle/Data/Masks/Anomaly/
  capsules/...
```

`split_csv/1cls.csv` has the header `object,split,label,image,mask`. Paths are relative to `datasets/visa`. Normal rows leave the mask cell empty. Anomaly rows point at a mask file. The loader binarizes that mask: any nonzero value is a defect pixel, which matches the 1-class preparation used by Zou et al. A train row labeled anomaly is counted and then left out of the memory bank. The 1-class split is not expected to contain those rows.

Categories: candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4, pipe_fryum.

Optional `candle/image_anno.csv`, with columns `image,label,mask`, supplies a defect name. Without it, every anomalous test image is reported as defect type `anomaly`.

```text
python train.py --config configs/visa.yaml --check
```

A missing CSV or a missing image raises an error that points at the registry. It does not start a download.

## Weights are not the dataset

`model.weights: imagenet` makes torchvision download the selected backbone's ImageNet weights the first time `train.py` builds a bank. ResNet-18 is the default. WideResNet-50-2 uses `Wide_ResNet50_2_Weights.IMAGENET1K_V1`. That is a model-weight download, not an MVTec or VisA download. `model.weights: none` skips it and produces features that must not be reported as detection results.
