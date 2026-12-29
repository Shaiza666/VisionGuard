# Project plan

## Phase 1 — structure and a CPU implementation

Status: done. This phase is the CPU implementation. The MVTec measurement is a later section of this plan.

- Package layout, CPU configuration, and hardware limits.
- PatchCore-inspired memory bank for `bottle` and `hazelnut` only.
- Documentation that separates this code from published PatchCore numbers.
- Synthetic tests for layout, coreset size, distances, AUROC, and a two-image random-weight bank.

Exit condition: `pytest` passes, and `train.py --check` fails with a clear message until MVTec is present. Accuracy is reported only from `evaluate.py`, in `docs/results.md`.

## Phase 2 — dashboard, metrics, and logs

Status: done. The code is in the repository, and the bottle and hazelnut measurements are in `docs/results.md`.

Implemented:

- Image and pixel AUROC, precision, recall, F1, and a confusion matrix.
- The F1 cutoff is labeled `f1_max_on_this_split` unless you set `evaluation.image_threshold`.
- Per-defect metrics compare each defect folder with the normal test images. A defect folder alone cannot support AUROC.
- Memory-build and evaluation logs, plus a saved config snapshot beside the bank.
- Streamlit sections for overview, dataset, model, memory build, single-image and batch inspection, and evaluation.
- Inspection downloads that keep metrics null when the upload has no ground truth.
- Heatmap and overlay images.
- ImageNet ResNet-18 banks for bottle and hazelnut, scored with `evaluate.py` on the official test splits.

## Phase 3 — publication

Status: done for this measurement pass.

- README, architecture diagram, hardware notes, and methodology limitations describe the implemented system.
- `docs/results.md` records the measured scores, per-defect rows, runtime, and peak memory.
- A few localization PNGs are in `docs/figures/`. Overview and Inspect screenshots are in `assets/`.
- Datasets, virtual environments, credentials, and generated banks stay out of git.

## MVTec measurement

Status: done. MVTec AD was used under CC BY-NC-SA 4.0 and was not committed.

- `bottle` and `hazelnut` were placed under `datasets/mvtec` from the official category archives.
- One memory bank per category was built with ImageNet weights and `configs/default.yaml`.
- `evaluate.py` wrote `reports/evaluation/bottle.json` and `reports/evaluation/hazelnut.json`. Those files stay gitignored. The summary that quotes them is `docs/results.md`.
- Runtime and peak memory were recorded from `/usr/bin/time -v` on the CPU named in that note. Paper tables were not copied.

Exit condition met: each category has a sidecar, an evaluation JSON produced by the code, and a short note of what differs from Roth et al.

## Later — controlled ablations

Status: partly done. Bottle and carpet were compared at coreset ratios 0.01, 0.1, and 0.25. See `docs/results.md`. `score_neighbors` and Gaussian smoothing were not ablated. The paper's sigma of 4 stays off.

## Conclusion and future work

The 22 November 2026 measurement is in `docs/results.md` and `docs/research_report.md`. Mean image AUROC over 15 MVTec categories is 0.8954 with ResNet-18 and 0.9150 with WideResNet-50-2. The earlier bottle 0.9929 and hazelnut 0.9907 figures are a different protocol.

## Phase 4 — broader data

Status: measured for the items below. Remaining items have no number.

Done:

- All 15 MVTec categories, ResNet-18 and WideResNet-50-2, validation threshold, PRO, F1, and timings.
- VisA candle and pcb1 with ResNet-18. The archive licence used here is CC BY 4.0.
- PRO on every measured category.
- Oracle F1 on the same banks for bottle, hazelnut, and, for ResNet-18, screw and grid.
- Coreset ratios 0.01, 0.1, and 0.25 on bottle and carpet.

Not done:

- The other ten VisA categories.
- WideResNet-50-2 on VisA.
- A 224×224 input. `configs/default.yaml` stays at 128 and ResNet-18.
- Reservoir size, `score_neighbors`, and Gaussian smoothing.

## Out of scope

- CUDA, Intel GPU offload, and transformer backbones.
- Automatic dataset downloads.
- Defect classification by type.
- Treating display colors as probabilities.
- Adding anyone except the author to the contributors section.
