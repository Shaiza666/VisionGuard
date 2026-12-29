# VisionGuard

## Abstract

Defect-free photographs are easier to collect than a labeled set of every future defect. VisionGuard keeps a memory of local features from acceptable images and scores a new image by nearest-neighbour distance in that memory. The method is PatchCore-inspired. The default backbone is a frozen ImageNet ResNet-18, the default device is CPU, and every image is resized to 128×128. WideResNet-50-2 and `runtime.device: auto` are optional. `auto` uses CUDA only when the installed PyTorch build can see a GPU.

On all 15 MVTec AD categories, CC BY-NC-SA 4.0, at 128×128 with a 20% holdout of good training images, the unweighted mean image AUROC is 0.8954 for ResNet-18 and 0.9150 for WideResNet-50-2. Mean PRO is 0.7755 and 0.7697. Mean F1 at the validation threshold is 0.7490 and 0.7912. VisA candle and pcb1, ResNet-18 only, have image AUROC 0.8447 and 0.8591. The other ten VisA categories were not run. Counts, timings, and the per-category tables are in `docs/results.md`. The same abstract is in `docs/abstract.md`.

Those means are not the PatchCore paper's WideResNet-50 results. Roth et al., CVPR 2022, print 99.0% mean image AUROC for PatchCore-10% at 224×224, and 99.6% for a larger ensemble. An earlier VisionGuard run, with every good training image in the bank and F1 fit on the test split, recorded bottle 0.9929 and hazelnut 0.9907. That run is labelled separately in `docs/results.md`. Scores are distances, not probabilities.

Repository: https://github.com/Shaiza666/VisionGuard

## Status

| Item | State |
| --- | --- |
| Feature extraction, memory bank, scoring, and save/load | Implemented |
| ResNet-18 and WideResNet-50-2, layer2 and layer3 | Implemented. ResNet-18 stays the default. |
| Image AUROC, pixel AUROC, PRO, F1, and confusion counts | Implemented. PRO is the normalised area under the per-region overlap curve up to FPR 0.3. |
| Threshold from held-out good training images | Implemented. The test-split F1 cutoff remains only as `oracle_f1_on_test`. |
| CSV and JSON evaluation export | Implemented |
| Backbone, coreset ratio, and category comparison script | Implemented (`compare.py`) |
| Streamlit inspection dashboard | Implemented and wired to the saved bank |
| Unit tests on synthetic fixtures | 57 passed. Tests do not download MVTec, VisA, or ImageNet weights. |
| MVTec AD images | All 15 categories measured on 22 November 2026. Not committed. CC BY-NC-SA 4.0. |
| VisA 1-class CSV reader | Implemented. Candle and pcb1 measured with ResNet-18. The other ten categories were not run. CC BY 4.0. |
| Published tables | `reports/results/` and `docs/results.md`. Memory banks stay gitignored. |

Published PatchCore image-level AUROC figures, including 99.6% on MVTec AD, belong to Roth et al., CVPR 2022. They are not measurements from VisionGuard.

## Measured results

The current protocol is the 22 November 2026 CPU run: 128×128, seed 42, 20% good-image holdout, validation-max threshold, coreset ratio 0.1. Image AUROC does not use the threshold. The mean is unweighted over the 15 MVTec categories. Per-category rows, PRO, confusion counts, the coreset ablation, VisA, and the oracle comparison are in `docs/results.md`.

| Backbone | Image AUROC | Pixel AUROC | PRO | F1 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 0.8954 | 0.9446 | 0.7755 | 0.7490 |
| WideResNet-50-2 | 0.9150 | 0.9465 | 0.7697 | 0.7912 |

The 15-category processes took 207.654 s for ResNet-18 and 337.562 s for WideResNet-50-2. CUDA was not available. Peak RSS was 782048 kB for the WideResNet-50-2 process and 524500 kB for a separate ResNet-18 ablation process.

Screw and grid are the weak categories. The figures below are the lowest-scoring ResNet-18 misses under the validation threshold. `screw/test/manipulated_front/001.png` scores 1.6289 against a threshold of 2.0308. `grid/test/broken/004.png` scores 1.4759 against 1.8257. Red is a per-image min-max of the anomaly map.

![Screw miss overlay](docs/figures/screw_manipulated_front_001_miss_overlay.png)

![Grid miss overlay](docs/figures/grid_broken_004_miss_overlay.png)

The bottle and hazelnut overlays further down this page, and the dashboard screenshots, are from the 21 November 2026 full-training run. That run's image AUROC is 0.9929 and 0.9907. The Inspect distance 3.256503 belongs to that bank, not to the table above.

![Bottle broken_large overlay](docs/figures/bottle_broken_large_000_overlay.png)

![Hazelnut crack overlay](docs/figures/hazelnut_crack_000_overlay.png)

![Dashboard overview for bottle](assets/dashboard_overview_bottle.png)

![Dashboard inspection of a broken bottle](assets/dashboard_inspect_bottle.png)

## System architecture

```mermaid
flowchart TD
    trainImg[Defect-free training image] --> prep[Resize to 128 and ImageNet-normalize]
    prep --> backbone[Frozen ResNet-18 by default]
    backbone --> maps[layer2 16x16x128 and layer3 8x8x256]
    maps --> local[3x3 average pool, align, concatenate to 384-d]
    local --> reservoir[Per-image sample, then capped reservoir]
    reservoir --> coreset[Greedy minimax coreset]
    coreset --> bank[Saved normal memory bank]
    testImg[Unseen image] --> prep2[Same preprocessing]
    prep2 --> backbone
    backbone --> query[Query patches]
    query --> nn[Chunked exact L2 nearest neighbour]
    bank --> nn
    nn --> imageScore[Image score]
    nn --> heatmap[128x128 anomaly map, overlay, and heatmap]
```

The backbone stays frozen. Test images and defect masks are not used while the bank is built. With the current default, 20% of the good training images are also held out and used only to set the decision threshold. Module roles are listed in `docs/architecture.md`. WideResNet-50-2 uses the same layer2 and layer3 read. Its layer2 map has 512 channels and its layer3 map has 1024, so the concatenated patch is 1536-dimensional rather than 384.

## Installation

The checked commands below were run with Python 3.12 on Linux. The requirements file installs CPU wheels from the PyTorch CPU index, which matches a machine with no NVIDIA GPU. A CUDA wheel is a separate install. `runtime.device: auto` still falls back to CPU when CUDA is not importable.

```text
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

Pinned packages used on the development machine: `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, NumPy 2.5.5, Pillow 13.0.0, PyYAML 6.0.3, Streamlit 1.67.0, and pytest 9.2.0.

## Dataset

Download MVTec AD from https://www.mvtec.com/research-teaching/datasets/mvtec-ad. The license is CC BY-NC-SA 4.0. Commercial use is not allowed. The full archive is several gigabytes. VisionGuard does not download it. The official download asks for an account.

The reader accepts all 15 categories: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, and zipper. The measured run used `bottle` and `hazelnut` only. The images were not committed. `configs/default.yaml` still lists those two as the categories trained when `--category` is omitted. Any of the 15 can be named with `--category`. Extract a category so this path exists:

```text
datasets/mvtec/bottle/train/good
datasets/mvtec/hazelnut/train/good
```

Keep test images and ground-truth masks in the official test folders. The same folder rules apply to every category. They are in `docs/dataset_instructions.md`. `datasets/mvtec/` is gitignored.

VisA is read from its own archive, not by pretending it is MVTec. Put the official tree at `datasets/visa`, including `split_csv/1cls.csv`. The columns are `object,split,label,image,mask`. Normal rows leave the mask empty. Anomaly masks are opened from the CSV path and binarized: any nonzero pixel is a defect. The 12 categories are candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4, and pipe_fryum. Confirm the license at https://registry.opendata.aws/visa/ before downloading. The registry text has described VisA as CC BY 4.0. Candle and pcb1 have ResNet-18 scores in `docs/results.md`. The other ten categories were not run.

```text
python train.py --config configs/visa.yaml --check
python train.py --config configs/default.yaml --dataset visa --category candle --check
```

Check the local layout without loading weights:

```text
python train.py --config configs/default.yaml --check
```

Until the folders exist, that command exits with code 2 and prints the official download page. It does not invent image counts.

## Training

Training here means building a normal memory bank. It does not update backbone weights.

```text
python train.py --config configs/default.yaml --category bottle
python train.py --config configs/default.yaml --category hazelnut
```

Each command uses defect-free training images for that category, one image at a time. The default config holds out 20% of those images (`evaluation.validation_ratio: 0.2`). The holdout is seeded, sorted by path, and saved in `metadata.json`. It is not used to build the bank. Progress is printed and written under `reports/logs/`. The run saves:

- `reports/memory/<category>/memory_bank.npz`
- `reports/memory/<category>/metadata.json`
- `reports/memory/<category>/config.json`

The first ImageNet run downloads torchvision weights for the selected backbone if they are not already cached. That is separate from the dataset. `model.weights: none` is for code checks with random features, not for inspection. `configs/wide_resnet50.yaml` selects WideResNet-50-2 and `device: auto`. It is not the 8 GB default.

On the Linux CPU in `docs/results.md`, the timed bottle and hazelnut builds finished in under 20 seconds each. The 8 GB laptop in `docs/hardware_limitations.md` can be slower. Do not start a build unless the dataset is present. Defaults that keep memory bounded are in `configs/default.yaml`: 128×128 images, batch size 1, `num_workers: 0`, a reservoir of 8192 patches, and a coreset cap of 2048.

## Evaluation

```text
python evaluate.py --config configs/default.yaml --category bottle
```

The command scores the local test split with the saved bank and ground-truth masks. It writes `reports/evaluation/bottle.json`, `reports/evaluation/bottle.csv`, a log, and a few localization images under `reports/figures/bottle/`.

| Metric | When it is reported |
| --- | --- |
| Image-level AUROC | Both normal and anomalous test images are present. No threshold. |
| Pixel-level AUROC | Masks exist. Large maps may be subsampled; the JSON says so. |
| PRO | At least one ground-truth region and one normal pixel. 8-connected regions, integrated up to FPR 0.3 and divided by 0.3. Not subsampled. |
| Precision, recall, F1, confusion matrix | A distance cutoff is required. The default cutoff comes from the held-out good images. |
| Per-defect metrics | Each defect folder is compared with the normal test images, using that same image cutoff. A defect folder alone has one class. |

`evaluation.image_threshold`, when set to a number, overrides the policy and is applied to both image and pixel scores. Otherwise `evaluation.threshold_policy` decides:

| Policy | Meaning |
| --- | --- |
| `validation_max` | Default. The cutoff is the next floating-point value above the 100th percentile of scores on the good images held out of the bank. Image scores and pixel scores each have their own cutoff. |
| `oracle_f1_on_test` | The cutoff maximises F1 on the same split the report scores. The JSON labels it `f1_max_on_this_split`. That cutoff saw the evaluation labels. It is an optimistic summary, not a threshold to deploy. The bottle and hazelnut F1 numbers in `docs/results.md` used this rule. |

If the bank was built with `validation_ratio: 0`, or it is an older bank with no holdout list, `validation_max` leaves F1 and the confusion matrix empty and says why. It does not silently fit the cutoff on the test split. AUROC is still reported when both classes exist. If a class or mask is missing, the field is null and `unavailable_reason` explains why.

```text
python compare.py --config configs/default.yaml --category bottle --backbone resnet18 --coreset-ratio 0.1 --coreset-ratio 0.25
```

`compare.py` resets the seed before every backbone, coreset ratio, and category, then writes `reports/comparisons/results.csv` and `results.json`. A cell that cannot run is stored with `status` `error` and empty scores.

## Launch the dashboard

```text
streamlit run app.py
```

Open the local URL Streamlit prints. The sidebar has Overview, Dataset, Model, Build memory, Inspect, and Evaluation, plus a dataset switch between MVTec AD and VisA. The category selector lists all 15 MVTec categories, or all 12 VisA categories.

- Dataset reads the local folder and shows the real layout error when it is missing.
- Build memory calls the same routine as `train.py` and does nothing until the button is pressed.
- Inspect loads the saved bank. Without a bank it refuses to show a score.
- A scored image shows the preprocessed original, a min-max heatmap, an overlay, and the distance score.
- Batch inspection scores files one at a time and offers JSON and Markdown downloads. Uploads have no masks, so those reports leave metrics null.
- Evaluation displays `reports/evaluation/<category>.json` only after `evaluate.py` has written it.

## Hardware and limitations

| Constraint | Choice on this machine |
| --- | --- |
| RAM | 8 GB |
| Graphics | Intel HD Graphics 520. The default config stays on CPU. `auto` uses CUDA only when a CUDA build of PyTorch can see a GPU. |
| Image size | 128×128 direct resize, not the paper's 256 resize and 224 crop |
| Batch size | 1, or at most 2 |
| Workers | 0, because extra workers duplicate memory on Windows |
| Backbone | ResNet-18 in the default file. WideResNet-50-2 is `configs/wide_resnet50.yaml`. |
| Search | Exact chunked L2. No Faiss index. |
| Memory bank | Reservoir cap, then greedy coreset. The full patch matrix is not kept. |

More limits are in `docs/hardware_limitations.md`.

## Research methodology and limitations

The method follows the PatchCore idea from Roth et al., CVPR 2022: represent normality by mid-level patch features and score an image by its distance to that memory. VisionGuard changes the implementation to fit an 8 GB CPU laptop.

1. Fit one bank per category on defect-free training images only. The default holdout removes 20% of those images before the bank is built.
2. Extract frozen `layer2` and `layer3` maps. The default network is ImageNet ResNet-18. WideResNet-50-2 is the other choice.
3. Average each map with a 3×3 kernel, upsample the coarser map, and concatenate. ResNet-18 yields 384 dimensions. WideResNet-50-2 yields 1536.
4. Keep a bounded random subset, then a greedy minimax coreset of the original vectors.
5. Score every query patch by its minimum L2 distance. The default image score is the maximum of those distances.
6. Upsample the patch distances to a 128×128 anomaly map. Heatmap colors are min-max scaled per image for display.

Deviations from the paper and the official code: 128×128 instead of 224, no neighbourhood unfold plus channel projection, a reservoir cap before the coreset, no Faiss, and Gaussian smoothing off by default (`heatmap_smooth_sigma: 0`). The paper used sigma 4 at a higher resolution. Both ResNet-18 and WideResNet-50-2 were scored at 128×128. The paper's 99.0% and 99.6% settings were not.

These limits follow from that design:

- The 15-category means are in `docs/results.md`. They are this CPU setup, not Roth et al.
- The validation threshold keeps precision high and recall lower. The oracle F1 comparison shows the size of that gap, including on screw and grid, where the higher F1 accepts most good test images.
- PRO is reported for every measured category. It is not a number tuned by post-processing.
- Pixel AUROC is subsampled for cable, capsule, leather, pill, screw, and zipper.
- Uploaded dashboard images are not an evaluation set.
- Synthetic tests check components. They are not the industrial numbers.
- Ten VisA categories were not run. WideResNet-50-2 was not run on VisA.
- A higher input resolution is still not a measured setting.

The full method write-up is `docs/methodology.md`. Background, related work, and the research gap are in `docs/research_background.md`, `docs/literature_review.md`, and `docs/research_gap.md`.

## Conclusion and future work

Across 15 MVTec categories the validation-threshold CPU run reaches mean image AUROC 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2. Screw and grid stay near 0.60 for ResNet-18. That is the 128×128 setup in `docs/results.md`, not Roth et al. The earlier bottle 0.9929 and hazelnut 0.9907 figures used every good training image and a test-split F1 cutoff.

Later work, with no number invented in advance:

- The other ten VisA categories, with the same ResNet-18 protocol, before any WideResNet-50-2 VisA number.
- A coreset sweep on screw and grid.
- A validation threshold with a stated false-positive quantile, published next to the current max-of-holdout rule.
- A 224×224 setting on a machine that can hold it, in its own table.
- Reservoir size, neighbour reweighting, and Gaussian smoothing, compared only with other VisionGuard runs at 128×128.

## Project layout

| Path | Role |
| --- | --- |
| `models/` | Frozen ResNet-18 or WideResNet-50-2, patch embedding, coreset, nearest-neighbour scoring |
| `data/visa.py` | VisA `1cls.csv` reader |
| `training/memory_bank.py` | Incremental normal-bank construction and the good-image holdout |
| `inference/predict.py` | Load a bank and reject a config mismatch |
| `evaluation/` | AUROC, PRO, precision, recall, F1, confusion matrix, CSV and JSON |
| `compare.py` | Backbone, coreset ratio, and category grid |
| `visualization/heatmap.py` | Overlay and heatmap images |
| `app.py` | Streamlit dashboard |
| `train.py`, `evaluate.py` | Command-line entry points |
| `configs/default.yaml` | CPU ResNet-18 defaults, with a 20% good-image holdout |
| `configs/visa.yaml` | VisA root and the candle category |
| `configs/wide_resnet50.yaml` | WideResNet-50-2 and `device: auto` |
| `docs/abstract.md` | Problem, method, data, and measured scores |
| `docs/results.md` | Full bottle and hazelnut measurement |
| `tests/` | Synthetic component tests |

## Tests

```text
python -m pytest
```

The suite covers dataset layout for all 15 MVTec names, the VisA CSV reader, preprocessing, both backbones, memory-bank construction, the validation holdout, anomaly scoring, PRO on synthetic masks, visualization, CSV export, and a one-cell comparison. Fixtures are small synthetic images and tensors. `weights: none` is used where a network is required, so the tests do not download ImageNet weights, MVTec, or VisA.

## Contributors

Shaiza Asghar (Shaiza666)

GitHub profile:
https://github.com/Shaiza666
