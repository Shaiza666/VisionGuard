# Assets

The screenshots are from the 21 November 2026 bottle session, before the 20% validation holdout. They are not a picture of the 22 November 2026 tables.

- `dashboard_overview_bottle.png` shows the local bottle split: 209 defect-free training images, 20 normal test images, 63 defective test images, and 0 missing masks.
- `dashboard_inspect_bottle.png` scores `broken_large/000.png` with that earlier bank. The distance on the page is 3.256503.

The current published means are in `docs/results.md`: ResNet-18 image AUROC 0.8954 and WideResNet-50-2 image AUROC 0.9150, unweighted over 15 MVTec categories, validation threshold, 128×128, CPU. The Overview page reads `reports/results/summary.json` when that file is present. The screenshots above do not show those means.

Localization images kept in git are under `docs/figures/`. The November 21 overlays are `bottle_broken_large_000` and `hazelnut_crack_000`. The November 22 failure cases are `screw_manipulated_front_001_miss` and `grid_broken_004_miss`. Dataset images and memory banks stay gitignored.
